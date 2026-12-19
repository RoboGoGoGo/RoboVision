import assert from "node:assert/strict";
import test from "node:test";
import { postCamera } from "../src/server/camera.ts";
import { cameraStream, captureLoop, updates } from "../src/ui/capture.ts";

test("camera accepts only bounded local JPEG requests", async () => {
  const host = "localhost:3020";
  const request = (headers = {}, body = "invalid") =>
    postCamera(
      new Request("http://" + host + "/api/camera", {
        method: "POST",
        headers: { host, "content-type": "image/jpeg", ...headers },
        body,
      }),
    );
  for (const [headers, status] of [
    [{ host: "outside" }, 403],
    [{ "x-robovision-world": "invalid" }, 400],
    [{ "x-robovision-mode": "bad" }, 400],
    [
      {
        "x-robovision-mode": "photo",
        "x-robovision-world": crypto.randomUUID(),
      },
      400,
    ],
    [{ "x-robovision-mode": "photo", "content-length": "4194305" }, 413],
    [{ origin: "https://elsewhere.example" }, 403],
    [{ "sec-fetch-site": "cross-site" }, 403],
    [{ "content-type": "text/plain" }, 415],
    [{ "content-length": "1048577" }, 413],
    [{}, 400],
  ]) {
    const res = await request(headers);
    assert.equal(res.status, status);
    assert.match(res.headers.get("cache-control"), /no-store/);
  }
  assert.equal((await request({}, new Uint8Array(1048577))).status, 413);
});

function patch(t, target, key, value) {
  const old = Object.getOwnPropertyDescriptor(target, key);
  Object.defineProperty(target, key, { configurable: true, value });
  t.after(() =>
    old ? Object.defineProperty(target, key, old) : delete target[key],
  );
}

test("stop releases the camera even if permission is granted late", async (t) => {
  const stopped = [];
  const { promise, resolve } = Promise.withResolvers();
  const video = { srcObject: null, async play() {} };
  const stream = { getTracks: () => [{ stop: () => stopped.push(true) }] };
  patch(t, navigator, "mediaDevices", {
    getUserMedia(opts) {
      assert.equal(opts.audio, false);
      return promise;
    },
  });
  const first = new AbortController();
  const start = cameraStream(video, first.signal);
  first.abort();
  resolve(stream);
  await assert.rejects(start, { name: "AbortError" });
  assert.equal(video.srcObject, null);
  const next = new AbortController();
  await cameraStream(video, next.signal);
  assert.equal(video.srcObject, stream);
  next.abort();
  assert.equal(video.srcObject, null);
  assert.equal(stopped.length, 2);
});

function fakeVideo(t) {
  class Video {
    currentTime = 0;
    readyState = 2;
    videoWidth = 1280;
    videoHeight = 720;
  }
  patch(t, globalThis, "HTMLVideoElement", Video);
  patch(t, globalThis, "MediaStream", class {});
  const captured = [];
  const canvas = {
    getContext: () => ({
      drawImage(v) {
        captured.push(v.currentTime);
      },
    }),
    toBlob(callback) {
      callback(new Blob(["jpeg"], { type: "image/jpeg" }));
    },
    toDataURL() {
      return "frame-" + captured.at(-1);
    },
  };
  patch(t, globalThis, "document", { createElement: () => canvas });
  return { video: new Video(), captured };
}

test("live conversion skips stale frames and recovers from missed placements", async (t) => {
  const frames = [],
    messages = [];
  const { video, captured } = fakeVideo(t);
  const session = new AbortController();
  let count = 0;
  patch(t, globalThis, "fetch", async (url, options) => {
    assert.equal(url, "/api/camera");
    assert.equal(options.body.type, "image/jpeg");
    video.currentTime += 2;
    if (++count === 2)
      return Response.json({ error: "No placement" }, { status: 422 });
    return Response.json({
      objects: [],
      models: {},
      detections: [],
      issues: [],
      seconds: 1,
    });
  });
  await captureLoop(
    video,
    session.signal,
    async () => {
      await Promise.resolve();
      video.currentTime += 1;
    },
    (f) => {
      frames.push(f);
      if (frames.length === 2) session.abort();
    },
    (m) => messages.push(m),
  );
  assert.deepEqual(captured, [0, 3, 5]);
  assert.deepEqual(messages, ["No placement"]);
  assert.deepEqual(
    frames.map((f) => [f.sequence, f.source, f.width, f.height]),
    [
      [1, "frame-0", 640, 360],
      [2, "frame-5", 640, 360],
    ],
  );
});

test("a stopped camera never presents a late response", async (t) => {
  const { video } = fakeVideo(t);
  const session = new AbortController();
  patch(t, globalThis, "fetch", async () => {
    session.abort();
    return Response.json({});
  });
  await assert.rejects(
    captureLoop(video, session.signal, assert.fail, assert.fail, assert.fail),
    { name: "AbortError" },
  );
});

function stream(chunks) {
  return new Response(
    new ReadableStream({
      start(controller) {
        for (const s of chunks) controller.enqueue(new TextEncoder().encode(s));
        controller.close();
      },
    }),
    { headers: { "content-type": "application/x-ndjson" } },
  );
}

test("camera stream handles split and combined records, and requires a terminal result", async () => {
  const records = await Array.fromAsync(
    updates(stream(['{"stage":"co', 'arse"}\n{"stage":"refined"}\n'])),
  );
  assert.deepEqual(
    records.map((r) => r.stage),
    ["coarse", "refined"],
  );
  await assert.rejects(
    Array.fromAsync(updates(stream(['{"stage":"coarse"}\n']))),
    /Incomplete/,
  );
  await assert.rejects(
    Array.fromAsync(
      updates(stream(['{"stage":"coarse"}\n{"error":"bad scene"}\n'])),
    ),
    /bad scene/,
  );
});

test("each capture session pairs both stages with the same JPEG and isolates resets", async (t) => {
  const { video, captured } = fakeVideo(t);
  const ids = [],
    frames = [];
  patch(t, globalThis, "fetch", async (_, opts) => {
    ids.push(opts.headers["X-RoboVision-World"]);
    const sequence = ids.length;
    video.currentTime++;
    return stream(
      ["coarse", "refined"].map(
        (stage) =>
          JSON.stringify({
            stage,
            sequence,
            objects: [],
            detections: [],
            seconds: 1,
          }) + "\n",
      ),
    );
  });
  for (const count of [2, 3]) {
    const session = new AbortController();
    await captureLoop(
      video,
      session.signal,
      async () => true,
      (f) => {
        frames.push([f.sequence, f.source, f.stage]);
        if (f.sequence === count && f.stage === "refined") session.abort();
      },
      assert.fail,
    );
  }
  assert.deepEqual(captured, [0, 1, 2]);
  assert.equal(ids[0], ids[1]);
  assert.notEqual(ids[0], ids[2]);
  assert.deepEqual(frames.slice(0, 2), [
    [1, "frame-0", "coarse"],
    [1, "frame-0", "refined"],
  ]);
});

test("anchor and coarse layers use measured centers, extents and floor contacts", async () => {
  const { assemble } = await import("../src/viewer/live.ts");
  const { free } = await import("../src/viewer/renderer.ts");
  const frame = {
    stage: "coarse",
    objects: [
      {
        name: "parent",
        role: "support",
        center: [2, 3, 0.5],
        size: [2, 2, 1],
        yaw: 0,
        parent: "ground",
      },
      {
        name: "cup",
        role: "object",
        center: [2, 3, 1.1],
        size: [0.1, 0.1, 0.2],
        yaw: 0,
        parent: "parent",
      },
    ],
  };
  const { group, layers } = await assemble(frame, new AbortController().signal);
  try {
    assert.equal(layers.Coarse.children.length, 2);
    assert.equal(layers.Refined.children.length, 0);
    assert.equal(layers.Assets.children.length, 0);
    assert.deepEqual(
      layers.Coarse.getObjectByName("cup").position.toArray(),
      [2, 3, 1.1],
    );
    const lines = layers.Anchors.children.filter((c) => c.isLine);
    assert.equal(lines.length, 2);
    assert.deepEqual(
      Array.from(lines[0].geometry.attributes.position.array).slice(-3),
      [2, 3, 0],
    );
    assert.deepEqual(
      Array.from(lines[1].geometry.attributes.position.array).slice(-3),
      [2, 3, 0.5],
    );
  } finally {
    free(group);
  }
});

test("source camera preserves the optical axis and frames portrait and landscape images", async () => {
  const { PerspectiveCamera, Vector3 } = await import("three");
  const { sourcePose } = await import("../src/viewer/renderer.ts");
  for (const [width, heightPx] of [
    [640, 480],
    [480, 640],
  ]) {
    const camera = new PerspectiveCamera(36, 1, 0.01, 100);
    const target = new Vector3();
    sourcePose(
      camera,
      target,
      { width, heightPx, focal: 500, up: [0, -0.8, -0.6], height: 1.5 },
      new Vector3(0, 0, -3),
    );
    camera.lookAt(target);
    camera.updateMatrixWorld();
    const center = target.clone().project(camera);
    assert.ok(Math.hypot(center.x, center.y) < 1e-6);
    assert.ok(Math.abs(camera.position.y - 1.5) < 1e-6);
    const corner = new Vector3(width / 1000, heightPx / 1000, -1).applyMatrix4(
      camera.projectionMatrix,
    );
    assert.ok(Math.abs(Math.max(corner.x, corner.y) - 1) < 1e-6);
  }
});

test("photo mode freezes one high-resolution frame and does not join a world", async (t) => {
  const { video, captured } = fakeVideo(t);
  video.videoWidth = 3840;
  video.videoHeight = 2160;
  const events = [],
    frames = [];
  const photo = { depth: "Base", fits: 3, hybrid: true, clip: true };
  patch(t, globalThis, "fetch", async (_, opts) => {
    assert.deepEqual(opts.headers, { "X-RoboVision-Mode": "photo" });
    assert.equal(events[0], "frame-0");
    video.currentTime++;
    return stream(
      [
        { stage: "progress", message: "Fitting" },
        ...["coarse", "refined"].map((stage) => ({
          stage,
          objects: [],
          detections: [],
          photo,
        })),
      ].map((d) => JSON.stringify(d) + "\n"),
    );
  });
  await captureLoop(
    video,
    new AbortController().signal,
    async () => true,
    (f) => frames.push(f),
    assert.fail,
    { captured: (s) => events.push(s), progress: (s) => events.push(s) },
  );
  assert.deepEqual(events, ["frame-0", "Fitting"]);
  assert.deepEqual(captured, [0]);
  assert.deepEqual(
    frames.map((f) => [f.stage, f.width, f.height, f.source]),
    [
      ["coarse", 1920, 1080, "frame-0"],
      ["refined", 1920, 1080, "frame-0"],
    ],
  );
  assert.deepEqual(frames[1].photo, photo);
});

test("photo rejection does not silently take another picture", async (t) => {
  const { video, captured } = fakeVideo(t);
  patch(t, globalThis, "fetch", async () =>
    Response.json({ error: "Show the floor" }, { status: 422 }),
  );
  await assert.rejects(
    captureLoop(
      video,
      new AbortController().signal,
      assert.fail,
      assert.fail,
      assert.fail,
      { captured() {}, progress() {} },
    ),
    /Show the floor/,
  );
  assert.equal(captured.length, 1);
});

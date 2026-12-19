import assert from "node:assert/strict";
import test from "node:test";
import { postCamera } from "../src/server/camera.ts";
import { cameraStream, captureLoop } from "../src/ui/capture.ts";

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

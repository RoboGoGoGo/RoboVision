import test from "node:test";
import assert from "node:assert/strict";
import {
  mkdtempSync,
  mkdirSync,
  writeFileSync,
  symlinkSync,
  rmSync,
  readFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { crc32, gunzipSync, gzipSync } from "node:zlib";
import { buildSnapshot } from "../src/server/catalog.ts";
import {
  allowed,
  checked,
  byteRange,
  hash,
  register,
  stream,
} from "../src/server/files.ts";
import { median, quality, duration } from "../src/types.ts";

function temp(t) {
  const base = mkdtempSync(join(tmpdir(), "vision-test-"));
  t.after(() => rmSync(base, { recursive: true, force: true }));
  const root = join(base, "run");
  mkdirSync(root);
  return { root, base };
}
const local = "http://127.0.0.1:3020";
function request(headers = {}, method = "GET") {
  return new Request(local + "/api/catalog", {
    headers: { host: "127.0.0.1:3020", ...headers },
    method,
  });
}
const write = (file, data) => writeFileSync(file, JSON.stringify(data));
const config = { roots: [], videos: [] };

test("published examples are local, small and internally consistent", () => {
  const { catalog, media, details } = buildSnapshot(config);
  const { runs, scans, scenes, episodes, warnings } = catalog;
  assert.deepEqual(warnings, []);
  assert.deepEqual(
    runs.map((r) => r.mode),
    ["rgb", "refined"],
  );
  assert.equal(runs[0].example, true);
  assert.equal(runs[0].testScores.length, 208);
  assert.equal(runs[0].testScores.filter((n) => n >= 0.5).length, 193);
  assert.equal(catalog.benchmarks.length, 4);
  assert.equal(scans.length, 104);
  const improved = scans.filter((s) => s.run === runs[1].id);
  assert.equal(runs[1].testScores.filter((n) => n >= 0.75).length, 168);
  assert.equal(
    improved.filter((s) => details.get(s.id)().refinement.accepted).length,
    23,
  );
  assert.equal(improved.filter((s) => details.get(s.id)().recovered).length, 1);
  assert.equal(
    improved.filter((s) => details.get(s.id)().refinement.windows).length,
    1,
  );
  assert.ok(improved.every((s) => s.surface !== null && s.median >= 0.5));
  assert.equal(scans.filter((item) => item.median < 0.5).length, 4);
  assert.equal(new Set(scans.map((s) => s.id)).size, 104);
  for (const scan of scans) {
    assert.ok(scan.preview && scan.original && scan.thumb);
    assert.equal(scan.targets.length, 4);
    assert.ok(scan.targets.every((t, i) => t.overlay && t.tile === i));
    assert.ok(
      scan.targets.every(
        (t) => t.colors && t.pixels > 0 && t.error >= 0 && t.error <= 255,
      ),
    );
    const d = details.get(scan.id)();
    assert.ok(d.boxes.length > 0 && d.first && d.cameras.length === scan.views);
  }
  assert.equal(scenes.length, 2);
  assert.ok(scenes.some((s) => s.ok) && scenes.some((s) => !s.ok));
  for (const scene of scenes) {
    const v = details.get(scene.id)();
    assert.equal(v.frames.length, scene.frames);
    assert.ok(
      v.objects.every(
        (o) => o.model && o.boxes.length && o.name in v.frames[0].objects,
      ),
    );
  }
  const ep = episodes[0],
    commands = details.get(ep.id)();
  assert.equal(commands.states.length, ep.stepCount);
  assert.equal(
    commands.actions.length,
    (ep.stepCount - 1) * commands.commandsPerStep,
  );
  assert.equal(commands.streams.length, 1);
  for (const [key, ref] of media) {
    assert.match(key, /^[a-f0-9]{24}\.[a-z0-9]+$/);
    checked(ref.root, ref.file);
    if (ref.compressed)
      assert.equal(
        gunzipSync(readFileSync(ref.file)).toString("ascii", 0, 4),
        "glTF",
      );
  }
  assert.ok(!JSON.stringify(catalog).includes(process.cwd()));
  assert.equal(buildSnapshot(config).catalog.revision, catalog.revision);
});

test("run progress supersedes old scores, recovers, flags stale data and isolates bad scans", (t) => {
  const { root } = temp(t);
  const base = join(root, "masks");
  const dir = join(base, "tea");
  mkdirSync(dir, { recursive: true });
  write(join(base, "scores.json"), {
    mode: "rgb",
    rows: [{ category: "tea", targets: [{ iou: 0.8 }] }],
  });
  const file = join(base, "progress.json");
  const run = {
    schema: "robovision/run/1",
    mode: "masks",
    status: "running",
    total: 3,
    updated_ms: Date.now() + 1000,
    current: "apple",
    rows: [{ category: "tea", targets: [{ iou: 0.25 }] }],
  };
  write(file, run);
  const bad = join(root, "broken");
  mkdirSync(bad);
  writeFileSync(join(bad, "scan.json"), "{");
  write(join(dir, "scan.json"), {
    schema: "robovision/scan/1",
    views: 8,
    triangles: 35,
    sha256: { "model.glb": hash("different") },
  });
  for (const name of ["model.glb", "model.ggg", "preview.webp"])
    writeFileSync(join(dir, name), "fixture");
  const load = (now) =>
    buildSnapshot({ ...config, now, examples: false, roots: [root, base] });
  const { catalog, media, details } = load(run.updated_ms);
  assert.equal(catalog.runs.length, 1);
  assert.equal(catalog.runs[0].mode, "masks");
  assert.equal(catalog.runs[0].state, "running");
  assert.equal(catalog.runs[0].active, "apple");
  assert.equal(catalog.scans.length, 1);
  assert.equal(catalog.scans[0].median, 0.25);
  assert.ok(catalog.scans[0].thumb);
  assert.equal(catalog.warnings.length, 1);
  assert.throws(details.get(catalog.scans[0].id), /Invalid GGG/);
  assert.equal(
    stream(request(), media.get(catalog.scans[0].model.split("/").pop()))
      .status,
    409,
  );
  assert.equal(
    load(run.updated_ms + 121000).catalog.runs[0].state,
    "interrupted",
  );
  write(file, { ...run, status: "failed" });
  assert.equal(load().catalog.runs[0].state, "failed");
  write(join(base, "scores.json"), {
    mode: "masks",
    rows: [{ category: "tea", targets: [{ iou: 0.98 }] }],
  });
  write(file, { ...run, status: "complete", total: 1 });
  const completed = load().catalog;
  assert.equal(completed.runs[0].state, "complete");
  assert.equal(completed.scans[0].median, 0.98);
  assert.notEqual(completed.revision, catalog.revision);
});

test("LeRobot episode joins camera offsets and omits terminal actions", (t) => {
  const { root } = temp(t);
  const dir = join(root, ".robovision");
  mkdirSync(dir);
  const f = join(dir, "index.json");
  const meta = {
    schema: "robovision/studio-episodes/1",
    fps: 2,
    state_names: ["x"],
    action_names: ["x_velocity"],
    episodes: [
      {
        index: 3,
        steps: 3,
        instruction: "",
        streams: [
          {
            name: "front",
            file: "videos/front/chunk-000/file-000.mp4",
            start: 10,
            stop: 11.5,
          },
        ],
      },
    ],
  };
  write(f, meta);
  const signals = join(dir, "3.json.gz");
  const values = { states: [[0], [1], [1]], actions: [[1], [0]] };
  writeFileSync(signals, gzipSync(JSON.stringify(values)));
  const snapshot = buildSnapshot({ ...config, roots: [root], examples: false });
  const ep = snapshot.catalog.episodes[0];
  assert.equal(ep.instruction, "");
  assert.equal(ep.seconds, 1);
  const details = snapshot.details.get(ep.id);
  assert.deepEqual(details().actions, values.actions);
  assert.equal(details().streams[0].start, 10);
  writeFileSync(
    signals,
    gzipSync(JSON.stringify({ ...values, actions: values.states })),
  );
  assert.throws(details, /Command shape/);
  // RoboVision exports store a real successor outside the training video.
  meta.episodes[0].streams[0].sheet_sha256 = hash("final");
  meta.episodes[0].steps = 4;
  write(f, meta);
  const extra = {
    states: [...values.states, [2]],
    actions: [...values.actions, [1]],
  };
  writeFileSync(signals, gzipSync(JSON.stringify(extra)));
  const full = buildSnapshot({ ...config, roots: [root], examples: false });
  const item = full.catalog.episodes[0];
  assert.equal(item.seconds, 1.5);
  const view = full.details.get(item.id)();
  assert.equal(view.actions.length, 3);
  assert.equal(view.states.length, 4);
  assert.equal(
    full.media.get(view.streams[0].sheet.split("/").pop()).expected,
    hash("final"),
  );
  meta.episodes[0].streams[0].file = "../private.mp4";
  write(f, meta);
  const denied = buildSnapshot({ ...config, roots: [root], examples: false });
  assert.equal(denied.catalog.episodes.length, 0);
  assert.equal(denied.catalog.warnings.length, 1);
});

test("paths, hosts and origins stay inside the local catalog", (t) => {
  const { root, base } = temp(t);
  const outside = join(base, "elsewhere.mp4");
  writeFileSync(outside, "data");
  symlinkSync(outside, join(root, "link.mp4"));
  symlinkSync(base, join(root, "sub"));
  assert.throws(() => checked(root, outside));
  assert.throws(() => checked(root, join(root, "link.mp4")));
  assert.throws(() => checked(root, join(root, "sub", "elsewhere.mp4")));
  assert.throws(() => register(new Map(), root, outside));
  assert.throws(() => register(new Map(), root, join(root, ".env")));
  assert.ok(allowed(request({ origin: local })));
  assert.ok(allowed(request({ host: "localhost:4000" })));
  assert.ok(!allowed(request({ origin: "http://localhost:4000" })));
  assert.ok(!allowed(request({ "sec-fetch-site": "cross-site" })));
  assert.ok(!allowed(request({ host: "127.0.0.1.example.org" })));
});

test("byte ranges, validators, HEAD and gzip playback", async (t) => {
  const { root } = temp(t);
  const file = join(root, "video.mp4"),
    content = "abcdefghij";
  writeFileSync(file, content);
  const media = new Map();
  register(media, root, file);
  const ref = Array.from(media.values())[0];
  const full = stream(request(), ref);
  assert.equal(await full.text(), content);
  const etag = full.headers.get("ETag");
  assert.equal(stream(request({ "If-None-Match": etag }), ref).status, 304);
  const partial = stream(request({ Range: "bytes=1-4" }), ref);
  assert.equal(partial.status, 206);
  assert.equal(partial.headers.get("Content-Range"), "bytes 1-4/10");
  assert.equal(await partial.text(), "bcde");
  assert.equal(stream(request({}, "HEAD"), ref).body, null);
  assert.deepEqual(byteRange("bytes=4-", 10), [4, 9]);
  assert.deepEqual(byteRange("bytes=1-45", 10), [1, 9]);
  assert.deepEqual(byteRange("bytes=-3", 10), [7, 9]);
  for (const range of [
    "bytes=-",
    "bytes=-0",
    "bytes=1-2,5-9",
    "bytes=33-",
    "bytes=8-1",
    "bits=2-4",
  ]) {
    const response = stream(request({ Range: range }), ref);
    assert.equal(response.status, 416);
    assert.equal(response.headers.get("Content-Range"), "bytes */10");
  }
  const zip = join(root, "demo.glb.gz");
  writeFileSync(zip, gzipSync(content));
  const compressed = stream(request({ Range: "bytes=1-3" }), {
    ...ref,
    file: zip,
    compressed: true,
  });
  assert.equal(compressed.status, 200);
  assert.equal(compressed.headers.get("Content-Encoding"), null);
  assert.equal(await compressed.text(), content);
});

test("quality boundaries and formatting", () => {
  assert.equal(median([]), null);
  assert.equal(median([4, 2, 1, 9]), 3);
  assert.equal(quality(null), "Unscored");
  assert.equal(quality(0.75), "Strong");
  assert.equal(quality(0.5), "Fair");
  assert.equal(quality(0), "Needs review");
  assert.equal(duration(65.5), "1:05");
});

test("preview streaming never accepts arbitrary file names, media or times", async (t) => {
  const { playback } = await import("../src/server/playback.ts");
  const { root } = temp(t);
  const before = process.env.ROBOVISION_FFMPEG;
  t.after(() => {
    if (before === undefined) delete process.env.ROBOVISION_FFMPEG;
    else process.env.ROBOVISION_FFMPEG = before;
  });
  const ref = {
    root,
    file: join(root, "rgb_video.mp4"),
    type: "video/mp4",
    compressed: false,
  };
  delete process.env.ROBOVISION_FFMPEG;
  assert.equal(playback(request(), ref).status, 404);
  process.env.ROBOVISION_FFMPEG = join(root, "unavailable");
  assert.equal(
    playback(request(), { ...ref, file: join(root, "file-000.mp4") }).status,
    404,
  );
  assert.equal(
    playback(request(), { ...ref, type: "model/gltf-binary" }).status,
    404,
  );
  for (const time of ["Infinity", "-3", "123456", "1%20-frames"]) {
    assert.equal(
      playback(new Request(local + "/?start=" + time), ref).status,
      400,
    );
  }
});

test("native episodes preserve timing, multiple commands and terminal semantics", (t) => {
  const { root } = temp(t);
  const filename = "observations/" + hash("frame") + ".png";
  const steps = [
    {
      step: 0,
      time_s: 12,
      state: [0.25],
      actions: [[1], [2]],
      action_valid: true,
      rgb: filename,
    },
    {
      step: 1,
      time_s: 12.25,
      state: [0.5],
      actions: null,
      action_valid: false,
      rgb: filename,
    },
  ];
  const publish = () => {
    const payload = steps.map((s) => JSON.stringify(s)).join("\n") + "\n";
    writeFileSync(join(root, "steps.jsonl"), payload);
    write(join(root, "episode.json"), {
      schema: "robovision/episode/1",
      steps: steps.length,
      steps_sha256: hash(payload),
      duration_s: 0.25,
      controls: {
        source: "simulation",
        state_names: ["x"],
        action_names: ["force"],
        commands_per_step: 2,
      },
    });
    return buildSnapshot({ ...config, roots: [root], examples: false });
  };
  const { catalog, details } = publish();
  const meta = catalog.episodes[0];
  const d = details.get(meta.id)();
  assert.deepEqual(d.times, [0, 0.25]);
  assert.deepEqual(d.actions, [[1], [2]]);
  assert.equal(d.commandsPerStep, 2);
  assert.equal(meta.fps, 4);
  steps[1].action_valid = true;
  assert.equal(publish().catalog.episodes.length, 0);
  steps[1].action_valid = false;
  steps[0].actions = [[1]];
  assert.equal(publish().catalog.episodes.length, 0);
  steps[0].actions = [[1], [2]];
  steps[0].time_s = 15;
  assert.equal(publish().catalog.warnings.length, 1);
});

test("a shifted video offset cannot silently select the wrong observation", (t) => {
  const { root } = temp(t),
    dir = join(root, ".robovision");
  mkdirSync(dir);
  const clip = {
    file: "videos/wrist/chunk-000/file-000.mp4",
    name: "wrist",
    start: 5.03,
    stop: 6.03,
  };
  const data = {
    schema: "robovision/studio-episodes/1",
    fps: 10,
    state_names: ["x"],
    action_names: ["vx"],
    episodes: [{ index: 1, steps: 10, streams: [clip] }],
  };
  write(join(dir, "index.json"), data);
  const { catalog } = buildSnapshot({
    ...config,
    roots: [root],
    examples: false,
  });
  assert.equal(catalog.episodes.length, 0);
  assert.equal(catalog.warnings.length, 1);
});

test("compares a unique RGB baseline with the same source frames only", (t) => {
  const { root } = temp(t);
  const create = (name, mode, sequence, frame, iou) => {
    const run = join(root, name),
      dir = join(run, "item");
    mkdirSync(dir, { recursive: true });
    write(join(run, "scores.json"), {
      mode,
      rows: [{ sequence, category: "item", targets: [{ frame, iou }] }],
    });
    write(join(dir, "scan.json"), {
      schema: "robovision/scan/1",
      views: 4,
      triangles: 100,
    });
    writeFileSync(join(dir, "model.glb"), "example");
    writeFileSync(join(dir, "model.ggg"), "example");
  };
  const scan = () => {
    const { catalog } = buildSnapshot({
      ...config,
      examples: false,
      roots: [root],
    });
    return catalog.scans.find(
      (s) => s.run === catalog.runs.find((r) => r.mode === "refined").id,
    );
  };
  create("rgb", "rgb", "a", 1, 0.9);
  create("checked", "refined", "b", 1, 0.6);
  assert.equal(scan().change, undefined);
  create("checked", "refined", "a", 2, 0.6);
  assert.equal(scan().change, undefined);
  create("checked", "refined", "a", 1, 0.6);
  assert.equal(scan().change, -30);
  assert.ok(scan().rgbId);
  write(join(root, "checked", "scores.json"), {
    mode: "refined",
    flat_base: true,
    rows: [
      { category: "item", sequence: "a", targets: [{ frame: 1, iou: 0.75 }] },
    ],
  });
  assert.equal(scan().change, undefined);
  create("checked", "refined", "a", 1, 0.6);
  create("copy", "rgb", "a", 1, 0.8);
  assert.equal(scan().change, undefined);
});

test("a local appearance review only belongs to the GLB it scored", (t) => {
  const { root } = temp(t);
  const model = join(root, "kettle"),
    review = join(root, ".robovision", "kettle");
  mkdirSync(model);
  mkdirSync(review, { recursive: true });
  for (const name of ["model.glb", "model.ggg"])
    writeFileSync(join(model, name), "fixture");
  for (const name of ["checks.webp", "colors.webp"])
    writeFileSync(join(review, name), "fixture");
  write(join(model, "scan.json"), {
    schema: "robovision/scan/1",
    sha256: { "model.glb": hash("fixture") },
  });
  const targets = [10, 20, 30, 40].map((frame) => ({
    frame,
    iou: 0.8,
    overlap_pixels: 3060,
    rgb_mae: frame / 3,
  }));
  const load = (digest) => {
    write(join(root, "scores.json"), {
      mode: "refined",
      rows: [{ category: "kettle", review_sha256: digest, targets }],
    });
    return buildSnapshot({ ...config, roots: [root], examples: false }).catalog
      .scans[0].targets;
  };
  assert.ok(
    load(hash("fixture")).every(
      (t, i) =>
        t.tile === i &&
        t.colors &&
        t.overlay &&
        t.error === t.frame / 3 &&
        t.pixels === 3060,
    ),
  );
  assert.ok(
    load(hash("another")).every(
      (t) => !t.colors && !t.overlay && t.error === undefined,
    ),
  );
});

test("texture comparisons require matching cameras, proxy and test frames", (t) => {
  const { root } = temp(t);
  const camera = [
    [1, 0],
    [0, 1],
  ];
  const create = (variant, patches, pose = camera, proxy = "same") => {
    const run = join(root, variant);
    const dir = join(run, "kettle"),
      review = join(run, ".robovision", "kettle");
    mkdirSync(dir, { recursive: true });
    mkdirSync(review, { recursive: true });
    for (const name of ["checks.webp", "colors.webp"])
      writeFileSync(join(review, name), variant);
    writeFileSync(join(dir, "model.glb"), variant);
    writeFileSync(join(dir, "model.ggg"), proxy);
    write(join(dir, "scan.json"), {
      schema: "robovision/scan/1",
      sha256: { "model.glb": hash(variant), "model.ggg": hash(proxy) },
      fusion: { camera_from_first: [pose] },
      texture: { selection: patches ? "patches" : "local" },
    });
    write(join(run, "scores.json"), {
      mode: "refined",
      texture: patches ? "patches" : "local",
      rows: [
        {
          sequence: "s",
          category: "kettle",
          review_sha256: hash(variant),
          targets: [10, 20, 30, 40].map((frame) => ({
            frame,
            overlap_pixels: 12000,
            rgb_mae: patches ? 15 : 20,
            iou: 0.85,
          })),
        },
      ],
    });
  };
  const selected = () => {
    const { catalog } = buildSnapshot({
      ...config,
      examples: false,
      roots: [root],
    });
    const run = catalog.runs.find((r) => r.patches);
    assert.match(run.name, /patches/);
    return catalog.scans.find((s) => s.run === run.id).targets[0];
  };
  create("before", false);
  create("after", true);
  assert.equal(selected().baseline.error, 20);
  assert.notEqual(selected().colors, selected().baseline.colors);
  create("after", true, [
    [0, 1],
    [1, 0],
  ]);
  assert.equal(selected().baseline, undefined);
  create("after", true, camera, "different");
  assert.equal(selected().baseline, undefined);
  create("after", true);
  create("ambiguous", false);
  assert.equal(selected().baseline, undefined);
});

test("only an explicit pair can expose a masked scan input", (t) => {
  const { root } = temp(t);
  const dir = join(root, "light");
  mkdirSync(dir);
  const file = join(dir, "scan.json");
  const doc = { schema: "robovision/scan/1", views: 5, triangles: 100 };
  write(file, doc);
  for (const name of ["model.glb", "model.ggg", "preview.webp", "source.webp"])
    writeFileSync(join(dir, name), name);
  const load = () =>
    buildSnapshot({ ...config, roots: [root], examples: false });
  const unpaired = load();
  assert.equal(unpaired.catalog.scans[0].original, undefined);
  assert.ok(
    ![...unpaired.media.values()].some((ref) =>
      ref.file.endsWith("source.webp"),
    ),
  );
  const pair = {
    input: 2,
    frame: 0,
    input_iou: 0.57,
    source_sha256: hash("source.webp"),
    preview_sha256: hash("preview.webp"),
  };
  write(file, { ...doc, preview: { ...pair, preview_sha256: "" } });
  assert.equal(load().catalog.scans[0].original, undefined);
  write(file, { ...doc, preview: pair });
  const { media, catalog } = load();
  const [s] = catalog.scans;
  assert.deepEqual(s.input, { index: 2, frame: 0, iou: 0.57 });
  assert.equal(s.median, null);
  for (const [name, url] of [
    ["source", s.original],
    ["preview", s.thumb],
  ]) {
    const item = media.get(url.split("/").pop());
    assert.equal(stream(request({}, "HEAD"), item).status, 200);
    writeFileSync(join(dir, name + ".webp"), "changed content");
    assert.equal(stream(request(), item).status, 409);
  }
});

test("scan names preserve manual labels and distinguish guesses from unknowns", (t) => {
  const { root } = temp(t);
  const manifest = join(root, "scan.json");
  for (const name of ["model.glb", "model.ggg"])
    writeFileSync(join(root, name), "fixture");
  const scan = (source, label) => {
    write(manifest, {
      schema: "robovision/scan/1",
      views: 5,
      triangles: 100,
      fusion: {
        object_label: label,
        recognition: {
          source,
          decision: "ambiguous",
          candidates: [
            { label: "cup", cosine: 0.32 },
            { label: "jar", cosine: 0.31 },
            { label: "invalid", cosine: 2 },
          ],
        },
      },
    });
    return buildSnapshot({ ...config, roots: [root], examples: false }).catalog
      .scans[0];
  };
  assert.equal(scan("predicted", "flashlight").category, "Tools & hardware");
  assert.equal(scan("supplied", "light probe").name, "Light probe");
  const unresolved = scan("unknown", "");
  assert.equal(unresolved.labelSource, "unknown");
  assert.equal(unresolved.name, "Run");
  assert.deepEqual(unresolved.suggestions, ["cup", "jar"]);
  assert.equal(scan("invalid", "").suggestions, undefined);
});

test("kitchen scenes pair masks with native designs, preview GLBs and unplaced detections", (t) => {
  const { root } = temp(t);
  const assets = join(root, "assets");
  mkdirSync(assets);
  const ggg = Buffer.from([71, 71, 71, 1, 82, 1, 0, 0, 0, 0]),
    glb = Buffer.from("glTF");
  ggg.writeUInt32LE(crc32(ggg.subarray(0, 6)), 6);
  const asset = hash(ggg),
    preview = hash(glb);
  writeFileSync(join(assets, asset + ".ggg"), ggg);
  writeFileSync(join(assets, preview + ".glb"), glb);
  write(join(root, "studio-models.json"), { [asset]: preview });
  const info = {
    schema: "robovision/scene/1",
    evidence: {
      placement: "kitchen",
      detections: 2,
      skipped: [
        { name: "extra", label: "oven", reason: "duplicate", target: "hit" },
      ],
    },
    objects: [
      {
        name: "hit",
        label: "oven",
        asset,
        evidence: {
          geometry: "catalog",
          design: "oven",
          size_m: [0.6, 0.6, 0.9],
        },
      },
      { name: "wall", label: "wall", evidence: { geometry: "inferred" } },
    ],
  };
  write(join(root, "scene.json"), info);
  write(join(root, "validation.json"), {
    ok: true,
    simulation: { steps: 100 },
  });
  const mask = "frames/00000000_hit.png";
  write(join(root, "recording.json"), {
    sha256: { [mask]: hash(glb) },
    frames: [
      {
        rgb: "frames/00000000.png",
        objects: { hit: { mask }, extra: { mask: "frames/../../extra.png" } },
      },
    ],
  });
  const snapshot = () =>
    buildSnapshot({ ...config, roots: [root], examples: false });
  const { catalog, details, media } = snapshot();
  const scene = catalog.scenes[0];
  assert.deepEqual(scene.kitchen, {
    detections: 2,
    placed: 1,
    catalog: 1,
    steps: 100,
  });
  const d = details.get(scene.id)();
  assert.equal(d.skipped[0].target, "hit");
  assert.equal(d.objects[0].design, "oven");
  assert.deepEqual(d.objects[0].size, [0.6, 0.6, 0.9]);
  const get = (url) => media.get(url.split("/").pop()).expected;
  assert.equal(get(d.objects[0].model), preview);
  assert.equal(get(d.objects[0].native), asset);
  assert.equal(get(d.frames[0].objects.hit.mask), hash(glb));
  assert.equal(d.frames[0].objects.extra.mask, undefined);
  write(join(root, "studio-models.json"), { [asset]: "../escape" });
  assert.equal(snapshot().catalog.scenes.length, 0);
});

test("kitchen versions group by source frame and retain separate timings", (t) => {
  const { root } = temp(t);
  for (const name of ["fast", "full", "different"]) {
    const dir = join(root, name);
    mkdirSync(dir);
    write(join(dir, "scene.json"), {
      schema: "robovision/scene/1",
      evidence: { placement: "kitchen", pipeline: name },
      objects: [],
    });
    write(join(dir, "recording.json"), {
      frames: [{ rgb: "frames/0.png" }],
      sha256: {
        "frames/0.png": hash(
          Buffer.from(name === "different" ? "other" : "same"),
        ),
      },
    });
    if (name === "fast") write(join(dir, "timing.json"), { seconds: 1.65 });
  }
  const { catalog } = buildSnapshot({
    ...config,
    roots: [root],
    examples: false,
  });
  const fast = catalog.scenes.find((s) => s.name === "Fast");
  const full = catalog.scenes.find((s) => s.name === "Full");
  const other = catalog.scenes.find((s) => s.name === "Different");
  assert.equal(fast.mode, "Fast");
  assert.equal(fast.kitchen.seconds, 1.65);
  assert.equal(full.kitchen.seconds, undefined);
  assert.equal(fast.recording, full.recording);
  assert.notEqual(fast.recording, other.recording);
});

test("fitted kitchen exposes the camera, comparison image and box overlap", (t) => {
  const { root } = temp(t);
  write(join(root, "scene.json"), {
    schema: "robovision/scene/1",
    camera: {
      height_m: 1.5,
      up: [0, -1, 0],
      intrinsics: [530, 530, 319.5, 239.5],
    },
    evidence: {
      placement: "kitchen",
      pipeline: "fitted",
      image_size: [640, 480],
    },
    objects: [
      { name: "base", label: "cabinet", evidence: { projection_iou: 0.72 } },
    ],
  });
  writeFileSync(join(root, "projection.png"), Buffer.from("preview"));
  const { catalog, details } = buildSnapshot({
    ...config,
    roots: [root],
    examples: false,
  });
  const [scene] = catalog.scenes;
  assert.equal(scene.mode, "Fitted");
  assert.match(scene.kitchen.projection, /\.png$/);
  const d = details.get(scene.id)();
  assert.equal(d.objects[0].projectionIoU, 0.72);
  assert.equal(d.camera.height, 1.5);
  assert.equal(d.camera.width, 640);
});

test("kitchen review shows model, accepted overlap and declined proposals", (t) => {
  const { root } = temp(t);
  write(join(root, "scene.json"), {
    schema: "robovision/scene/1",
    evidence: {
      placement: "kitchen",
      pipeline: "fitted",
      kitchen_review: {
        model: "Qwen3-VL-2B-Instruct",
        counts: { no_fit: 2, moved: 1, declined: 1 },
        decisions: [
          {
            name: "a",
            label: "cup",
            reason: "poor_alignment",
            status: "moved",
            mask_before: 0.1,
          },
          { name: "b", label: "apple", status: "declined" },
          { name: "c", label: "pot", status: "no_fit" },
        ],
      },
    },
    objects: [{ name: "a", label: "cup", evidence: { mask_iou: 0.53 } }],
  });
  const { catalog, details } = buildSnapshot({
    ...config,
    roots: [root],
    examples: false,
  });
  const [scene] = catalog.scenes;
  assert.equal(scene.mode, "Qwen3-VL-2B");
  const { review } = details.get(scene.id)();
  assert.equal(review.noFit, 2);
  assert.equal(review.edits.length, 2);
  assert.equal(review.edits[0].before, 0.1);
  assert.equal(review.edits[0].after, 0.53);
  assert.equal(review.edits[1].status, "declined");
  assert.equal(review.edits[1].after, undefined);
});

test("photo mesh follows the source digest across scene versions and checks the GLB", (t) => {
  const { root } = temp(t);
  const photo = hash(Buffer.from("photo"));
  for (const name of ["one", "two", "different"]) {
    const dir = join(root, name);
    mkdirSync(dir);
    write(join(dir, "scene.json"), {
      schema: "robovision/scene/1",
      evidence: { placement: "kitchen" },
      objects: [],
    });
    write(join(dir, "recording.json"), {
      frames: [{ rgb: "frames/0.png" }],
      sha256: {
        "frames/0.png":
          name === "different" ? hash(Buffer.from("other")) : photo,
      },
    });
  }
  const dir = join(root, "visible");
  mkdirSync(dir);
  const asset = hash(Buffer.from("surface"));
  writeFileSync(join(dir, "surface.glb"), Buffer.from("surface"));
  write(join(dir, "surface.json"), {
    schema: "robovision/surface/1",
    photo,
    asset,
    image_size: [640, 480],
    camera: { height_m: 1.5, intrinsics: [540, 540, 320, 240], up: [0, -1, 0] },
    depth: "da3",
    triangles: 25,
  });
  const { catalog, media } = buildSnapshot({
    ...config,
    roots: [root],
    examples: false,
  });
  assert.equal(catalog.scenes.length, 3);
  assert.equal(
    catalog.scenes.find((s) => s.name === "Different").surfaces,
    undefined,
  );
  const shared = catalog.scenes.filter((s) => s.surfaces);
  assert.equal(shared.length, 2);
  const [mesh] = shared[0].surfaces;
  assert.equal(mesh.camera.width, 640);
  assert.equal(media.get(mesh.model.split("/").pop()).expected, asset);
});

test("room meshes link only matching scan frames and retain asset checksums", (t) => {
  const { root } = temp(t);
  const mesh = join(root, "mesh");
  mkdirSync(mesh);
  mkdirSync(join(root, "frames"));
  const take = {
    schema: "robovision/recording/1",
    kind: "scan",
    calibration: { scale_source: "anchor" },
    sha256: {},
    frames: [],
  };
  for (const frame of [0, 1]) {
    const rgb = "frames/" + frame + ".png";
    writeFileSync(join(root, rgb), String(frame));
    take.sha256[rgb] = hash(String(frame));
    take.frames.push({ frame, rgb, time_s: frame });
  }
  writeFileSync(join(root, "recording.json"), JSON.stringify(take) + "\n");
  const room = {
    schema: "robovision/room-mesh/1",
    recording: hash(JSON.stringify(take)),
    asset: hash("glb"),
    triangles: 450,
    frames: 2,
    texture_views: 2,
    cell_m: 0.01,
    frame: "first_camera_gltf",
    image_size: [640, 480],
    intrinsics: [500, 500, 320, 240],
  };
  writeFileSync(join(mesh, "room.glb"), "glb");
  write(join(mesh, "room.json"), room);
  const snapshot = (dir = root) =>
    buildSnapshot({ ...config, roots: [dir], examples: false });
  const { catalog, media, details } = snapshot();
  assert.deepEqual(catalog.warnings, []);
  const scene = catalog.scenes[0];
  assert.equal(scene.room.triangles, 450);
  assert.equal(
    media.get(scene.room.model.split("/").pop()).expected,
    room.asset,
  );
  const d = details.get(scene.id)();
  assert.equal(d.frames.length, 2);
  assert.equal(d.camera.height, 0);
  assert.equal(d.scale, "Anchored");
  assert.equal(
    media.get(d.frames[1].image.split("/").pop()).expected,
    hash("1"),
  );
  assert.equal(snapshot(mesh).catalog.scenes[0].thumb, undefined);
  write(join(root, "recording.json"), { ...take, kind: "photo" });
  assert.equal(snapshot().catalog.scenes[0].thumb, undefined);
  write(join(mesh, "room.json"), { ...room, texture_views: 123 });
  const bad = snapshot();
  assert.equal(bad.catalog.scenes.length, 0);
  assert.equal(bad.catalog.warnings.length, 1);
});

test("a reused category and sequence cannot attach cached images to another model", (t) => {
  const { base, root } = temp(t);
  const samples = join(base, "samples"),
    old = join(base, ".local", "previews", "masks");
  const model = join(root, "kettle");
  for (const path of [samples, old, model])
    mkdirSync(path, { recursive: true });
  const sequence = "sequence-1";
  writeFileSync(
    join(samples, "scans.json.gz"),
    gzipSync(
      JSON.stringify({
        kettle: { sequence, model_sha256: hash("previous") },
      }),
    ),
  );
  for (const name of ["kettle.webp", "kettle-0.webp"])
    writeFileSync(join(old, name), "stale");
  for (const name of ["model.glb", "model.ggg"])
    writeFileSync(join(model, name), "current");
  write(join(model, "scan.json"), {
    schema: "robovision/scan/1",
    sha256: { "model.glb": hash("current") },
  });
  write(join(root, "scores.json"), {
    mode: "masks",
    rows: [
      { category: "kettle", sequence, targets: [{ frame: 10, iou: 0.6 }] },
    ],
  });
  const load = () =>
    buildSnapshot({ ...config, cwd: base, roots: [root], examples: false })
      .catalog.scans[0];
  assert.equal(load().thumb, undefined);
  assert.equal(load().targets[0].overlay, undefined);
  writeFileSync(join(model, "preview.webp"), "current");
  assert.ok(load().thumb);
});

test("room layers bind only their shared frames, assets and checked placement", (t) => {
  const { root } = temp(t);
  const dir = join(root, "layers");
  mkdirSync(dir);
  mkdirSync(join(dir, "assets"));
  mkdirSync(join(root, "frames"));
  const take = {
    schema: "robovision/recording/1",
    kind: "scan",
    frames: [],
    sha256: {},
  };
  for (const frame of [0, 3, 6]) {
    const rgb = "frames/" + frame + ".png";
    writeFileSync(join(root, rgb), String(frame));
    take.sha256[rgb] = hash(String(frame));
    take.frames.push({ frame, rgb, time_s: frame });
  }
  write(join(root, "recording.json"), take);
  const recording = hash(JSON.stringify(take));
  const asset = hash("room");
  const visual = hash("box");
  const scene = {
    schema: "robovision/scene/1",
    camera: { intrinsics: [80, 80, 32, 24], height_m: 1, up: [0, -0.6, -0.8] },
    objects: [{ name: "box", visual, label: "carton" }],
    evidence: {
      source: "room_split",
      recording,
      frames: [3, 6],
      scale_source: "anchor",
      image_size: [64, 48],
    },
  };
  const validation = { ok: true, simulation: { steps: 1000 } };
  write(join(dir, "scene.json"), scene);
  write(join(dir, "validation.json"), validation);
  writeFileSync(join(dir, "room.glb"), "room");
  writeFileSync(join(dir, "assets", visual + ".glb"), "box");
  writeFileSync(join(dir, "layers.glb"), "combined");
  write(join(dir, "room.json"), {
    schema: "robovision/room-mesh/1",
    frame: "first_camera_gltf",
    image_size: [64, 48],
    intrinsics: [80, 80, 32, 24],
    triangles: 20,
    cell_m: 0.01,
    texture_views: 2,
    frames: 2,
    recording,
    asset,
  });
  const layers = {
    schema: "robovision/room-layers/1",
    recording,
    background: asset,
    scene: hash(JSON.stringify(scene)),
    validation: hash(JSON.stringify(validation)),
    objects: ["box"],
    reference_frame: 3,
    omitted_frames: [0],
    edits: [{ frame: 3 }, { frame: 6 }],
    layers: {
      asset: hash("combined"),
      background_transform: [
        [1, 0, 0, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
      ],
    },
  };
  write(join(dir, "layers.json"), layers);
  const snapshot = () =>
    buildSnapshot({ ...config, roots: [root], examples: false });
  const { catalog, media, details } = snapshot();
  assert.deepEqual(catalog.warnings, []);
  assert.equal(catalog.scenes.length, 1);
  const entry = catalog.scenes[0];
  assert.equal(entry.mode, "Room layers");
  assert.equal(entry.layers.steps, 1000);
  assert.equal(entry.layers.omitted, 1);
  assert.equal(
    media.get(entry.layers.model.split("/").pop()).expected,
    hash("combined"),
  );
  const detail = details.get(entry.id)();
  assert.deepEqual(
    detail.frames.map((f) => f.frame),
    [3, 6],
  );
  assert.equal(detail.camera.height, 1);
  assert.equal(detail.objects[0].label, "carton");
  assert.equal(detail.scale, "Anchored");
  write(join(dir, "validation.json"), { ok: false });
  assert.equal(snapshot().catalog.scenes.length, 0);
  write(join(dir, "validation.json"), validation);
  write(join(dir, "layers.json"), { ...layers, background: hash("wrong") });
  assert.equal(snapshot().catalog.scenes.length, 0);
});

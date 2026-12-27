import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import { zipSync } from "fflate";
import { editedArchive, openScan } from "../src/viewer/hybrid-data.ts";
import { depthSorter } from "../src/viewer/splat-data.ts";
import { sharpFixture } from "./gaussian-fixture.mjs";

function archive(change = () => {}, level = 0) {
  const rest = {
    center: [0, 0, -1],
    rotation: [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ],
    half: [0.1, 0.1, 0.1],
  };
  const files = {
    "scene.ply": new Uint8Array(sharpFixture().buffer),
    "room.glb": new Uint8Array([1, 2, 3, 4]),
    "faces.u8": new Uint8Array([0, 1]),
    "splats.u8": new Uint8Array([1]),
  };
  const doc = {
    schema: "robovision/hybrid/1",
    frame: "first_camera_gltf",
    units: "m",
    scale_source: "estimated",
    input_frames: [1, 4, 9],
    objects: [
      { id: 1, label: "book", views: 3, track: "object_001", box: rest },
    ],
    support: rest,
    triangles: 2,
    gaussians: 1,
    sha256: Object.fromEntries(
      Object.entries(files).map(([k, v]) => [
        k,
        createHash("sha256").update(v).digest("hex"),
      ]),
    ),
  };
  change(files, doc);
  return new Blob([
    zipSync(
      { ...files, "scene.json": new TextEncoder().encode(JSON.stringify(doc)) },
      { level },
    ),
  ]);
}
test("scene archive rejects mismatched layers, unknown files, invalid boxes and compression", async () => {
  const scan = await openScan(archive());
  assert.equal(scan.doc.objects[scan.splats[0] - 1].label, "book");
  assert.deepEqual([...scan.faces], [0, 1]);
  for (const file of [
    archive((files) => files["room.glb"][1]++),
    archive((files) => (files["../hidden"] = new Uint8Array())),
    archive((_, doc) => (doc.objects[0].box.half[0] = -1)),
    archive((_, doc) => (doc.triangles = 42)),
    archive((files) => (files["splats.u8"][0] = 3)),
    archive(undefined, 6),
  ])
    await assert.rejects(openScan(file), /scene ZIP/);
});

test("moved objects and fixed splats share one depth ordering", () => {
  const sort = depthSorter(
    new Float32Array([0, 0, -1, 0, 0, -3, 0, 0, -2]),
    new Uint8Array([1, 0, 0]),
  );
  assert.deepEqual([...sort([0, 0, -1])], [1, 2, 0]);
  assert.deepEqual(
    [
      ...sort(
        [0, 0, -1],
        [
          [0, 0, -1, 0],
          [0, 0, -1, 4],
        ],
      ),
    ],
    [0, 1, 2],
  );
});

test("survey frames match the camera path and exclude the held view", async () => {
  function withReview(change = () => {}) {
    return archive((files, doc) => {
      const report = {
        schema: "robovision/video-survey/1",
        size: [640, 480],
        frames: doc.input_frames,
        views: doc.input_frames.map(() => ({
          k: [500, 500, 320, 240],
          pos: [0, 0, 0],
          R: doc.objects[0].box.rotation,
        })),
        landmarks: [],
        holdout: {
          frame: 6,
          nearest_frame: 4,
          rgb_mae: 0.05,
          nearest_rgb_mae: 0.09,
        },
      };
      for (const name of ["view-0", "view-1", "view-2", "held", "predicted"])
        files[name + ".jpg"] = new Uint8Array([255, 216, 255, 217]);
      change(report, files);
      files["review.json"] = new TextEncoder().encode(JSON.stringify(report));
      for (const [k, v] of Object.entries(files))
        doc.sha256[k] = createHash("sha256").update(v).digest("hex");
    });
  }
  const scan = await openScan(withReview());
  assert.equal(scan.review.photos.length, 3);
  assert.equal(scan.review.comparison.length, 2);
  const pose = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0.15, 0, 1];
  const marks = [{ issues: ["Needs more views"], obs: { 1: [5, 8] } }];
  const edited = await openScan(await editedArchive(scan, [pose], marks));
  assert.deepEqual(edited.doc.placements, [pose]);
  assert.deepEqual(edited.review.report.landmarks, marks);
  assert.deepEqual(scan.review.report.landmarks, []);
  assert.equal(scan.doc.placements, undefined);
  await assert.rejects(
    editedArchive(scan, [[-1, ...pose.slice(1)]], marks),
    /placement/,
  );
  await assert.rejects(
    openScan(archive((_, d) => (d.placements = [[2, ...pose.slice(1)]]))),
    /scene ZIP/,
  );
  for (const mutation of [
    (r) => (r.refinement = { before_px: "bad" }),
    (r) => (r.holdout.frame = 4),
    (r) => (r.frames = [1, 5, 9]),
    (_, files) => delete files["view-1.jpg"],
    (r) => r.landmarks.push({ issues: [], obs: { 0: [-10, 5] } }),
  ])
    await assert.rejects(openScan(withReview(mutation)), /scene ZIP/);
});

test("local support indices refer to finite capture surfaces", async () => {
  function scan(index) {
    return archive((_, doc) => {
      doc.supports = [doc.support, { ...doc.support, center: [0, 0.26, 0] }];
      doc.objects[0].contact = { support: index, gap_m: 0.009, faces: 35 };
    });
  }
  const matched = await openScan(scan(1));
  assert.equal(
    matched.doc.supports[matched.doc.objects[0].contact.support].center[1],
    0.26,
  );
  await assert.rejects(openScan(scan(2)), /scene ZIP/);
  await assert.rejects(openScan(scan(-1)), /scene ZIP/);
});

test("capture suggestions use valid frame indices, marker counts and finite positions", async () => {
  const hint = {
    missing: 32,
    samples: 125,
    reference: 1,
    turn: -60,
    elevation: 35,
    position: [0.5, 0.2, -0.4],
    focus: "sides",
    visible: 6,
    markers: Array(6).fill([0.1, 0, -1]),
  };
  const sample = (next_view) =>
    archive((_, doc) => (doc.objects[0].next_view = next_view));
  assert.deepEqual(
    (await openScan(sample(hint))).doc.objects[0].next_view,
    hint,
  );
  await openScan(sample({ missing: 0, samples: 125 }));
  for (const update of [
    { turn: 5 },
    { position: [null, 0, 0] },
    { markers: [] },
    { focus: "unknown" },
    { reference: 3 },
    { missing: 4 },
    { samples: 100000 },
  ]) {
    await assert.rejects(openScan(sample({ ...hint, ...update })), /scene ZIP/);
  }
});

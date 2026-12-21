import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import { zipSync } from "fflate";
import { openScan } from "../src/viewer/hybrid-data.ts";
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

import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { deflateSync, crc32 } from "node:zlib";
import { Vector3 } from "three";
import { boxes, hash } from "../src/server/files.ts";
import { collisionLabel } from "../src/types.ts";
import { contactGeometry } from "../src/viewer/renderer.ts";

function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), "product-scan-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const path = (name) => join(root, name);
  function record(asset) {
    const data = Buffer.from(JSON.stringify({ asset }));
    const record = Buffer.concat([
      Buffer.from([71, 71, 71, 1, 73, 1]),
      deflateSync(data),
      Buffer.from(hash(data), "hex"),
      Buffer.alloc(4),
    ]);
    record.writeUInt32LE(crc32(record.subarray(0, -4)), record.length - 4);
    writeFileSync(path("model.ggg"), record);
    return hash(record);
  }
  return { root, path, record };
}

function volume(mesh) {
  const geometry = mesh.toNonIndexed();
  const v = geometry.attributes.position;
  const point = (i) => new Vector3().fromBufferAttribute(v, i);
  let sum = 0;
  for (let j = 0; j < v.count; j += 3)
    sum += point(j).dot(point(j + 1).cross(point(j + 2))) / 6;
  return sum;
}

const proxy = {
  name: "proxy",
  center: [0, 0, 0.1],
  size: [0.04, 0.2],
  visible: false,
};
const bottle = {
  parts: [proxy, { name: "shell", collision: false, size: [0.04, 0.2] }],
  radial: {
    foot: 0.04,
    sides: 24,
    sections: [
      [0.12, 0.04, 0.003],
      [0.16, 0.02, 0.003],
      [0.2, 0.02, 0.003],
    ],
  },
};

test("the viewer follows the native polygonal shoulder and inner wall", (t) => {
  const { root, path, record } = fixture(t);
  const digest = record(bottle);
  const parts = boxes(root, path("model.ggg"), digest);
  assert.equal(parts.length, 1);
  assert.deepEqual(parts[0].size, [0.08, 0.08, 0.2]);
  assert.equal(collisionLabel(parts), "3 sections · 24 sides");
  const geo = contactGeometry(parts[0]);
  const factor = 12 * Math.sin(Math.PI / 12);
  const integral =
    0.12 * 0.04 ** 2 +
    (0.04 * (0.04 ** 2 + 0.04 * 0.02 + 0.02 ** 2)) / 3 +
    0.04 * 0.02 ** 2 -
    0.08 * 0.003 ** 2;
  assert.ok(Math.abs(volume(geo) - factor * integral) < 1e-10);
  const tin = {
    ...bottle,
    radial: { foot: 0.04, sides: 24, sections: [[0.2, 0.04, 0]] },
  };
  record(tin);
  assert.throws(
    () => boxes(root, path("model.ggg"), digest),
    /digest mismatch/,
  );
  const can = boxes(root, path("model.ggg"));
  assert.equal(collisionLabel(can), "Cylinder · 24 sides");
  assert.ok(
    Math.abs(volume(contactGeometry(can[0])) - factor * 0.04 ** 2 * 0.2) <
      1e-10,
  );
});

test("reject invalid native wall data and retain disjoint blocks", (t) => {
  const { root, path, record } = fixture(t);
  for (const change of [
    { sides: 1024 },
    { sections: [] },
    { sections: [[0.2, 0.5, 0]] },
    { sections: [[0.15, 0.04, 0]] },
    {
      sections: [
        [0.2, 0.04, 0.003],
        [0.1, 0.03, 0.006],
      ],
    },
  ]) {
    record({ ...bottle, radial: { ...bottle.radial, ...change } });
    assert.throws(() => boxes(root, path("model.ggg")), /radial/i);
  }
  const blocks = [
    { size: [1, 1, 1], center: [0, 0, 0.5], collision: false },
    { size: [0.5, 0.5, 1], center: [0, 0, 1.5], collision: false },
  ];
  record({ parts: [proxy, ...blocks], compound: true });
  const parts = boxes(root, path("model.ggg"));
  assert.equal(collisionLabel(parts), "2 boxes");
  assert.deepEqual(
    parts.map((p) => p.size),
    blocks.map((p) => p.size),
  );
});

import assert from "node:assert/strict";
import {
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { deflateSync, crc32 } from "node:zlib";
import { Vector3 } from "three";
import { boxes, hash, stream } from "../src/server/files.ts";
import { buildSnapshot } from "../src/server/catalog.ts";
import { orbitReview } from "../src/server/products.ts";
import {
  collisionLabel,
  episodeSelection,
  librarySelection,
} from "../src/types.ts";
import { contactGeometry } from "../src/viewer/renderer.ts";

function fixture(t, nested = false) {
  const root = mkdtempSync(join(tmpdir(), "product-scan-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  if (nested) mkdirSync(join(root, "milk"));
  const path = (name) => join(root, nested ? "milk" : "", name);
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

test("Library opens the release, keeps explicit and saved runs and falls back to local fits", (t) => {
  const { root, path, record } = fixture(t, true);
  const old = { id: "benchmark" };
  const legacy = { id: "legacy", run: old.id };
  const report = {
    schema: "robovision/scan/1",
    fusion: { twin: { selection: "appearance", reference: "milk_bottle" } },
    sha256: { "model.glb": hash("mesh"), "model.ggg": record(bottle) },
  };
  const data = JSON.stringify(report);
  writeFileSync(path("model.glb"), "mesh");
  writeFileSync(path("scan.json"), data);
  writeFileSync(path("overview.png"), "lit");
  const digest = hash(data);
  const list = join(root, "products.json");
  writeFileSync(
    list,
    JSON.stringify({
      milk: {
        scan_sha256: digest,
        display_name: "Milk bottle",
        overview_sha256: hash("lit"),
      },
    }),
  );
  const index = join(root, "training", ".robovision");
  mkdirSync(index, { recursive: true });
  writeFileSync(
    join(index, "index.json"),
    JSON.stringify({
      schema: "robovision/studio-episodes/1",
      fps: 25,
      episodes: [digest, hash("other fit"), undefined].map(
        (scan_sha256, index) => ({
          index,
          scan_sha256,
          instruction: "Move the bottle",
          steps: 25,
          streams: [
            { file: "videos/front/chunk-000/file-000.mp4", start: 0, stop: 1 },
          ],
        }),
      ),
    }),
  );
  const { catalog, media } = buildSnapshot({ roots: [root], examples: false });
  const release = catalog.scans[0];
  assert.equal(release.name, "Milk bottle");
  assert.equal(release.productOrder, 0);
  assert.equal(release.episodeCount, 1);
  assert.deepEqual(
    catalog.episodes.map((e) => e.scanId),
    [release.id, undefined, undefined],
  );
  const first = catalog.episodes[0];
  const previous = { id: "old", source: "archive", instruction: "Milk bottle" };
  catalog.episodes.unshift(previous);
  assert.equal(episodeSelection(catalog, {}).source, "training");
  assert.deepEqual(episodeSelection(catalog, { asset: release.id }).items, [
    first,
  ]);
  assert.deepEqual(episodeSelection(catalog, { q: "milk" }).items, [first]);
  assert.deepEqual(episodeSelection(catalog, { dataset: "archive" }).items, [
    previous,
  ]);
  assert.deepEqual(episodeSelection(catalog, { episode: "old" }).items, [
    previous,
  ]);
  assert.equal(
    media.get(release.overview.split("/").pop()).expected,
    hash("lit"),
  );
  const other = { id: "trial", run: "local", product: "Shape substitute" };
  catalog.runs.unshift(old);
  catalog.scans.unshift(legacy, other);
  for (const key of [undefined, "", "products", "missing"]) {
    const choice = librarySelection(catalog, key);
    assert.equal(choice.group.name, "Current products");
    assert.deepEqual(choice.scans, [release]);
  }
  assert.deepEqual(librarySelection(catalog, "fits").scans, [other, release]);
  assert.deepEqual(librarySelection(catalog, old.id).scans, [legacy]);
  assert.deepEqual(
    librarySelection(catalog, undefined, true).scans,
    catalog.scans,
  );
  assert.deepEqual(librarySelection({ scans: [legacy], runs: [old] }).scans, [
    legacy,
  ]);
  writeFileSync(path("scan.json"), JSON.stringify(report, null, 2));
  const changed = buildSnapshot({ roots: [root], examples: false }).catalog;
  assert.equal(changed.scans[0].productOrder, undefined);
  assert.equal(changed.scans[0].overview, undefined);
  assert.ok(changed.episodes.every((e) => !e.scanId));
  assert.equal(librarySelection(changed).group.name, "Fitted products");
});

test("updating a product keeps demonstrations on the exact earlier fit", (t) => {
  const { root, path, record } = fixture(t, true);
  const old = join(root, "old");
  mkdirSync(old);
  const ggg = record(bottle);
  const scan = (version) =>
    JSON.stringify({
      schema: "robovision/scan/1",
      fusion: { twin: { selection: "appearance", reference: "milk_bottle" } },
      sha256: { "model.glb": hash(version), "model.ggg": ggg },
    });
  for (const [dir, version] of [
    [old, "0.19"],
    [join(root, "milk"), "0.21"],
  ]) {
    writeFileSync(join(dir, "model.glb"), version);
    if (dir === old) copyFileSync(path("model.ggg"), join(dir, "model.ggg"));
    writeFileSync(join(dir, "scan.json"), scan(version));
  }
  writeFileSync(
    join(root, "products.json"),
    JSON.stringify({
      milk: {
        display_name: "Milk bottle",
        scan_sha256: hash(scan("0.21")),
        roboassets_version: "0.21",
        previous: {
          scan_sha256: hash(scan("0.19")),
          roboassets_version: "0.19",
        },
      },
    }),
  );
  const index = join(root, "episodes", ".robovision");
  mkdirSync(index, { recursive: true });
  writeFileSync(
    join(index, "index.json"),
    JSON.stringify({
      schema: "robovision/studio-episodes/1",
      fps: 25,
      episodes: [
        {
          index: 0,
          scan_sha256: hash(scan("0.19")),
          steps: 25,
          streams: [
            { file: "videos/front/chunk-000/file-000.mp4", start: 0, stop: 1 },
          ],
        },
      ],
    }),
  );
  const load = () => buildSnapshot({ roots: [root], examples: false }).catalog;
  const catalog = load();
  const [updated] = librarySelection(catalog).scans;
  assert.equal(librarySelection(catalog).scans.length, 1);
  assert.equal(updated.assetVersion, "0.21");
  assert.equal(updated.episodeCount, undefined);
  const prior = catalog.scans.find((s) => s.id === updated.previousId);
  assert.equal(prior.assetVersion, "0.19");
  assert.equal(prior.episodeCount, 1);
  assert.equal(catalog.episodes[0].scanId, prior.id);
  writeFileSync(join(old, "scan.json"), scan("another"));
  const changed = load();
  assert.equal(changed.episodes[0].scanId, undefined);
  assert.equal(librarySelection(changed).scans[0].previousId, undefined);
});

test("product checks stay attached to the evaluated scan and later frames", (t) => {
  const { root, path, record } = fixture(t, true);
  const cameras = Array(3).fill(
    Array.from({ length: 4 }, (_, i) =>
      Array.from({ length: 4 }, (_, j) => Number(i === j)),
    ),
  );
  const inputs = [0, 9, 51];
  const twin = {
    pose_source: "joint_profile_da3",
    camera_model: "DA3-BASE",
    tracking: {},
    selection: "shape_substitute",
    reference: "thermal_carafe",
    candidates: [
      {
        reference: "thermal_carafe",
        color_agreement: 0.41,
        projection_iou: [0.94, 0.91, 0.93],
      },
    ],
    metrics: {
      mask_iou: 0.95,
      orbit: { profile_fit: { original_iou: 0.89, stopper_diameter_m: 0.033 } },
    },
    warnings: ["catalog_scale", "fixed_closure"],
  };
  const report = {
    schema: "robovision/scan/1",
    views: 3,
    texture: { method: "native_parts" },
    projected_area_fraction: 0,
    fusion: {
      twin,
      object_label: "product",
      camera_from_first: cameras,
      sweep: { video_frames: inputs },
    },
    sha256: { "model.glb": hash("mesh"), "model.ggg": record(bottle) },
  };
  writeFileSync(path("model.glb"), "mesh");
  writeFileSync(path("scan.json"), JSON.stringify(report));
  const folder = join(root, ".robovision", "milk");
  mkdirSync(folder, { recursive: true });
  const digest = hash(JSON.stringify(report));
  const review = {
    schema: "robovision/product-checks/1",
    sequence: "film",
    fps: 30,
    scan_sha256: digest,
    glb_sha256: hash("mesh"),
    sha256: { "checks.webp": hash("strips"), "colors.webp": hash("colors") },
    inputs,
    targets: Array.from({ length: 24 }, (_, i) => ({
      frame: 52 + i,
      iou: 0.92,
      rgb_mae: 15,
      overlap_pixels: 123,
    })),
  };
  writeFileSync(join(folder, "checks.webp"), "strips");
  writeFileSync(join(folder, "colors.webp"), "colors");
  writeFileSync(join(folder, "orbit.json"), JSON.stringify(review));
  const inspect = () => buildSnapshot({ roots: [root], examples: false });
  const { catalog, details, media } = inspect();
  assert.deepEqual(catalog.warnings, []);
  const scan = catalog.scans[0];
  assert.equal(scan.labelSource, undefined);
  assert.equal(scan.name, "Milk");
  assert.equal(scan.product, "Shape substitute");
  assert.ok(scan.suggestions.includes("thermal_carafe"));
  assert.equal(scan.coverage, null);
  assert.equal(scan.median, 0.92);
  assert.equal(scan.fps, 30);
  assert.equal(scan.targets[23].tiles, 24);
  assert.equal(scan.targets[23].tile, 23);
  assert.equal(catalog.runs[0].testScores.length, 24);
  const d = details.get(scan.id)();
  assert.equal(d.cameras.length, 3);
  assert.equal(d.product.stopper, 0.033);
  assert.equal(d.product.candidates[0].projection, 0.93);
  assert.equal(d.product.original, 0.89);
  const ref = media.get(scan.targets[23].colors.split("/").pop());
  assert.equal(ref.expected, hash("colors"));
  writeFileSync(join(folder, "colors.webp"), "wrong");
  assert.equal(stream(new Request("http://localhost/"), ref).status, 409);
  for (const change of [
    { inputs: [0, 4, 51] },
    { targets: review.targets.slice(0, -1) },
    { targets: [{ frame: 51, iou: 1 }, ...review.targets.slice(1)] },
    { targets: review.targets.toReversed() },
    { sha256: {} },
    { glb_sha256: hash("other") },
    { targets: review.targets.map((v) => ({ ...v, iou: 1.1 })) },
  ])
    assert.equal(
      orbitReview(report, digest, { ...review, ...change }),
      undefined,
    );
  writeFileSync(path("scan.json"), JSON.stringify(report, null, 2));
  assert.equal(inspect().catalog.scans[0].median, null);
  twin.pose_source = "independent_profile_fits";
  delete twin.tracking;
  writeFileSync(path("scan.json"), JSON.stringify(report));
  const next = inspect();
  const other = next.details.get(scan.id)();
  assert.deepEqual(other.samples, []);
  assert.deepEqual(other.cameras, []);
  assert.equal(next.catalog.scans[0].targets.length, 0);
});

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

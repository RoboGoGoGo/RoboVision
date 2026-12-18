import test from "node:test";
import assert from "node:assert/strict";
import {
  appendFileSync,
  cpSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  symlinkSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { buildSnapshot } from "../src/server/catalog.ts";
import { hash, stream } from "../src/server/files.ts";

function run(t) {
  const root = mkdtempSync(join(tmpdir(), "controls-run-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  cpSync("samples/controls", root, { recursive: true });
  const path = (k) => join(root, k);
  const load = (k) => JSON.parse(readFileSync(path(k), "utf8"));
  const report = load("discovery.json");
  const save = (plan) => {
    if (plan) {
      const bytes = JSON.stringify(plan);
      writeFileSync(path("parts.json"), bytes);
      report.sha256["parts.json"] = hash(bytes);
    }
    writeFileSync(path("discovery.json"), JSON.stringify(report));
  };
  return {
    root,
    path,
    report,
    save,
    plan: load("parts.json"),
    snapshot: () =>
      buildSnapshot({ roots: [root], videos: [], examples: false }),
  };
}

test("synthetic mechanism example has replayable tracks and verified artifacts", async () => {
  const s = buildSnapshot({ roots: [], videos: [] });
  const [item] = s.catalog.discoveries;
  assert.equal(item.example, true);
  assert.equal(item.frames, 272);
  assert.equal(item.validation, true);
  assert.equal(item.evidence, "logged_trials");
  assert.equal(item.textured, true);
  const d = s.details.get(item.id)();
  assert.deepEqual(d.outputs.map((o) => o.kind).sort(), [
    "level",
    "proportional",
    "set_reset",
    "toggle",
  ]);
  assert.equal(d.controls.length, 3);
  assert.equal(d.controls[0].positions.length, item.frames);
  assert.equal(d.originalFrames.at(-1), item.frames - 1);
  assert.equal(d.times[30], 1.2);
  assert.equal(d.split, 136);
  assert.deepEqual(d.idle, [2, 2]);
  assert.ok(d.controls.find((c) => c.current[0] > 0.09 && c.current[1] === 0));
  assert.ok(d.events.length);
  assert.ok(d.parts.some((p) => p.link === "dial_02" && p.collision));
  for (const url of [item.json, item.plan, item.native, item.preview]) {
    const ref = s.media.get(url.split("/").at(-1));
    const res = stream(new Request("http://localhost" + url), ref);
    assert.equal(res.status, 200);
    assert.equal(hash(Buffer.from(await res.arrayBuffer())), ref.expected);
  }
});
test("an abstained discovery remains reviewable without any model files", (t) => {
  const { path, report, save, snapshot } = run(t);
  Object.assign(report, {
    status: "no_controls",
    controls: {},
    events: [],
    sha256: {},
    responses: { status: "no_rgb", rejected: [] },
    rejected: [{ reason: "low_support", cells: 3 }],
    time_s: Array.from({ length: 272 }, (_, i) => 5 + i * 0.01),
    frame_indices: Array.from({ length: 272 }, (_, i) => 4 + i * 3),
  });
  for (const k of ["model.ggg", "parts.json", "preview.glb"])
    unlinkSync(path(k));
  save();
  const s = snapshot();
  const [item] = s.catalog.discoveries;
  assert.equal(item.status, "no_controls");
  assert.equal(item.example, false);
  assert.equal(item.plan, undefined);
  const d = s.details.get(item.id)();
  assert.equal(d.timing, "recorded");
  assert.equal(d.times[100], 1);
  assert.equal(d.originalFrames[100], 304);
  assert.deepEqual(d.rejected, [{ reason: "low_support", cells: 3 }]);
});
test("ignore paths supplied by reports and refuse symlinked previews", (t) => {
  const { path, report, save, snapshot } = run(t);
  report.sha256["../outside.glb"] = "0".repeat(64);
  save();
  const s = snapshot();
  assert.equal(s.media.size, 4);
  unlinkSync(path("preview.glb"));
  symlinkSync(path("model.ggg"), path("preview.glb"));
  assert.equal(snapshot().catalog.discoveries.length, 0);
  assert.equal(snapshot().catalog.warnings.length, 1);
});
test("modified artifacts are not mistaken for the original run", (t) => {
  const { path, snapshot } = run(t);
  const s = snapshot();
  const [item] = s.catalog.discoveries;
  for (const [k, url] of [
    ["discovery.json", item.json],
    ["preview.glb", item.preview],
    ["model.ggg", item.native],
    ["parts.json", item.plan],
  ]) {
    appendFileSync(path(k), " ");
    const ref = s.media.get(url.split("/").at(-1));
    assert.equal(
      stream(new Request("http://localhost" + url), ref).status,
      409,
    );
    if (k === "model.ggg" || k === "parts.json")
      assert.throws(s.details.get(item.id));
  }
});
test("disagreeing geometry, rules and truncated joint samples fail closed", (t) => {
  const { report, save, plan, snapshot } = run(t);
  const spec = plan.objects.station;
  for (const update of [
    () => {
      report.responses.outputs.output_00.rule.kind = "toggle";
    },
    () => {
      report.responses.outputs.output_00.rule.kind = "level";
      spec.controls.control.positions.pop();
    },
    () => {
      spec.controls.control.positions.push(0);
      spec.asset_sha256 = "a".repeat(64);
    },
  ]) {
    update();
    save(plan);
    const s = snapshot();
    assert.throws(s.details.get(s.catalog.discoveries[0].id));
  }
});

test("mark thickness assumptions separately from the observed marker motion", (t) => {
  const { report, save, snapshot } = run(t);
  report.rgb_prior = {
    kind: "rotary_cap",
    depth_m: 0.009,
    depth_source: "radius_estimate",
  };
  save();
  const a = snapshot();
  const item = a.catalog.discoveries[0];
  assert.deepEqual(a.details.get(item.id)().rgb, {
    kind: "rotary",
    capDepth: 0.009,
    supplied: false,
  });
  delete report.rgb_prior;
  report.opening = {
    projection: "metric_plane",
    distinct_poses: 3,
    automatic: true,
  };
  save();
  const b = snapshot();
  assert.deepEqual(b.details.get(item.id)().rgb, {
    kind: "opening",
    poses: 3,
    automatic: true,
  });
});

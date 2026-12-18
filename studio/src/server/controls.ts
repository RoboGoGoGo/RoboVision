import { statSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { isDeepStrictEqual } from "node:util";
import type {
  Discovery,
  DiscoveryDetails,
  Indicator,
  JointTrack,
  Triple,
} from "../types.ts";
import type { Store } from "./catalog.ts";
import {
  checked,
  doc,
  hash,
  id,
  inlineAsset,
  num,
  read,
  rows,
  str,
  triple,
  type Doc,
} from "./files.ts";

function ensure(ok: unknown): asserts ok {
  if (!ok) throw new Error("Inconsistent mechanism discovery");
}
function number(x: unknown, lower = 0, upper = Infinity) {
  const value = num(x);
  ensure(value !== null && value >= lower && value <= upper);
  return value;
}
function index(x: unknown, max: number) {
  const value = number(x, 0, max);
  ensure(Number.isInteger(value));
  return value;
}
function vector(x: unknown): Triple {
  ensure(rows(x).length === 3 && rows(x).every(Number.isFinite));
  return triple(x);
}
function digest(x: unknown) {
  const value = str(x);
  ensure(/^[0-9a-f]{64}$/.test(value));
  return value;
}
function keys(data: unknown) {
  const names = Object.keys(doc(data));
  ensure(
    names.length <= 16 &&
      names.every((k) => /^[a-zA-Z][a-zA-Z_0-9]{0,63}$/.test(k)),
  );
  return names;
}
function trace<T>(data: unknown, n: number, readValue: (x: unknown) => T) {
  const values = rows(data);
  ensure(values.length === n);
  return values.map(readValue);
}

function outputTrack(
  name: string,
  output: Doc,
  plan: Doc,
  controls: JointTrack[],
  n: number,
): Indicator {
  for (const key of ["levels", "rule", "initial_rgb", "active_rgb"])
    ensure(isDeepStrictEqual(output[key], plan[key]));
  const rule = doc(output.rule);
  const kind = rule.kind;
  ensure(
    kind === "level" ||
      kind === "toggle" ||
      kind === "set_reset" ||
      kind === "proportional",
  );
  const inputs = rows(rule.inputs).map((v) => str(v));
  ensure(
    inputs.length === (kind === "set_reset" ? 2 : 1) &&
      new Set(inputs).size === inputs.length &&
      inputs.every((k) =>
        controls.some((j) => j.name === k && !j.positions.includes(null)),
      ),
  );
  const high = number(rule.high, 0, 1);
  const low = number(rule.low, 0, 1);
  ensure(low < high);
  return {
    name,
    kind,
    inputs,
    high,
    low,
    exponent: number(rule.exponent ?? 1, 0.5, 2),
    lag: index(rule.lag_frames, 3),
    initial: vector(output.initial_rgb),
    active: vector(output.active_rgb),
    levels: trace(output.levels, n, (v) => number(v, 0, 1)),
    fit: number(output.fit_error, 0, 1),
    check: number(output.check_error, 0, 1),
  };
}

function loadDetails(
  root: string,
  dir: string,
  report: Doc,
  item: Discovery,
): DiscoveryDetails {
  const n = item.frames;
  const playback = number(doc(report.preview).fps ?? 30, 0.001, 1000000);
  const recorded = report.time_s !== undefined;
  const times = recorded
    ? trace(report.time_s, n, (x) => number(x, -Infinity))
    : Array.from({ length: n }, (_, i) => i / playback);
  const originalFrames =
    report.frame_indices === undefined
      ? times.map((_, i) => i)
      : trace(report.frame_indices, n, (x) =>
          index(x, Number.MAX_SAFE_INTEGER),
        );
  ensure(
    times.every(
      (t, i) =>
        !i || (t > times[i - 1] && originalFrames[i] > originalFrames[i - 1]),
    ),
  );
  const responses = doc(report.responses);
  const trials = doc(responses.trials);
  const details: DiscoveryDetails = {
    times: times.map((t) => t - times[0]),
    originalFrames,
    timing: recorded ? "recorded" : "playback",
    controls: [],
    parts: [],
    outputs: [],
    events: [],
    rejected: [...rows(report.rejected), ...rows(responses.rejected)]
      .slice(0, 256)
      .map(doc)
      .map((o) => ({
        reason: str(o.reason, "unknown"),
        cells: num(o.cells) ?? 0,
      })),
    split:
      responses.check_start === undefined
        ? null
        : index(responses.check_start, n - 1),
    behavior: str(report.behavior_prior),
    rgb:
      doc(report.rgb_prior).kind === "rotary_cap"
        ? {
            kind: "rotary",
            capDepth: num(doc(report.rgb_prior).depth_m),
            supplied: doc(report.rgb_prior).depth_source === "supplied",
          }
        : doc(report.opening).projection === "metric_plane"
          ? {
              kind: "opening",
              poses: index(doc(report.opening).distinct_poses, n),
              automatic: doc(report.opening).automatic === true,
            }
          : null,
    responses: str(responses.status),
    trialCounts: {},
    idle: rows(trials.idle).map((x) => index(x, n)),
  };
  if (report.panel_rejection)
    details.rejected.push({ reason: str(report.panel_rejection), cells: 0 });
  if (item.status === "no_controls") return details;
  const hashes = doc(report.sha256);
  const raw = read(root, join(dir, "parts.json"));
  ensure(hash(raw) === hashes["parts.json"]);
  const plan = doc(JSON.parse(raw.toString()));
  const spec = doc(doc(plan.objects)[item.name]);
  ensure(
    plan.schema === "robovision/parts/2" &&
      spec.asset_sha256 === digest(report.asset_sha256) &&
      spec.face === item.face,
  );
  const asset = inlineAsset(
    root,
    join(dir, "model.ggg"),
    digest(hashes["model.ggg"]),
  );
  const joints = rows(asset.joints).map(doc);
  const controls = doc(spec.controls);
  ensure(
    joints.length === item.mechanisms &&
      keys(controls).length === item.mechanisms,
  );
  details.controls = keys(report.controls).map((name): JointTrack => {
    const entry = doc(doc(report.controls)[name]);
    const ctl = doc(controls[name]);
    const joint = joints.find((j) => j.name === name);
    ensure(
      joint &&
        entry.kind === ctl.kind &&
        (entry.unit === "m" || entry.unit === "rad"),
    );
    const travel = number(joint.travel, Number.EPSILON);
    ensure(Math.abs(travel - number(entry.travel)) < 1e-6);
    const positions = trace(ctl.positions, n, (x) =>
      x === null ? null : number(x, 0, travel + 1e-7),
    );
    const validation = doc(doc(report.validation)[name]);
    if (item.validation)
      ensure(
        Math.abs(number(validation.opened) - travel) < 1e-6 &&
          Math.abs(number(validation.closed)) < 1e-6,
      );
    details.trialCounts[name] = rows(doc(trials.actions)[name]).map((x) =>
      index(x, n),
    );
    return {
      name,
      kind: str(entry.kind),
      unit: entry.unit,
      travel,
      estimator: str(entry.estimator),
      axis: vector(joint.axis),
      pivot: joint.pivot == null ? null : vector(joint.pivot),
      handle: vector(joint.handle),
      positions,
      coverage: number(entry.coverage, 0, 1),
      iou: number(entry.outline_iou, 0, 1),
      residual: number(entry.residual_m),
      stops: item.validation,
      current: rows(validation.current_a).map((x) => number(x)),
    };
  });
  const parts = rows(asset.parts);
  ensure(parts.length > 0 && parts.length <= 1024);
  details.parts = parts.map(doc).map((p) => ({
    name: str(p.name),
    link: str(p.link),
    center: vector(p.center),
    size: vector(p.size),
    color: vector(doc(p.finish).rgb),
    visible: p.visible !== false,
    collision: p.collision !== false,
    roundAxis: str(p.round_axis),
  }));
  const model = doc(spec.responses);
  ensure(keys(model.outputs).length === item.outputs);
  if (item.outputs)
    ensure(
      model.check_start === details.split &&
        (model.protocol !== undefined) === (item.evidence === "logged_trials"),
    );
  details.outputs = keys(responses.outputs).map((k) =>
    outputTrack(
      k,
      doc(doc(responses.outputs)[k]),
      doc(doc(model.outputs)[k]),
      details.controls,
      n,
    ),
  );
  details.events = rows(report.events)
    .map(doc)
    .map((e) => {
      const joint = str(e.joint);
      const start = index(e.start_frame, n - 1),
        end = index(e.end_frame, n - 1);
      ensure(end >= start && Object.hasOwn(controls, joint));
      return { joint, start, end, direction: str(e.direction) };
    });
  return details;
}

// Only link fixed artifacts from this directory. The catalog stays small even
// with long recordings. Positions and native geometry load when selected.
export function addDiscovery(
  store: Store,
  root: string,
  dir: string,
  report: Doc,
  expected?: string,
  example = false,
) {
  const path = checked(root, join(dir, "discovery.json"));
  const key = id("discovery:" + dir);
  const status = report.status;
  const mechanisms = keys(report.controls).length;
  const responses = doc(report.responses);
  const outputs = keys(responses.outputs).length;
  const frames = index(report.frames, 24000);
  ensure(
    frames &&
      str(report.object) &&
      ((status === "review" && mechanisms > 0) ||
        (status === "no_controls" && !mechanisms && !outputs)),
  );
  const hashes = doc(report.sha256);
  const files =
    status === "review"
      ? [
          "model.ggg",
          "parts.json",
          ...(Object.hasOwn(hashes, "preview.glb") ? ["preview.glb"] : []),
        ]
      : [];
  for (const name of files) {
    checked(root, join(dir, name));
    digest(hashes[name]);
  }
  const media = (name: string) =>
    files.includes(name)
      ? store.files(root, join(dir, name), digest(hashes[name]))
      : undefined;
  const item: Discovery = {
    id: key,
    name: str(report.object),
    folder:
      basename(dir) === "discovery" && dir !== root
        ? basename(dirname(dir))
        : basename(dir),
    example,
    updated: statSync(path).mtimeMs,
    face: str(report.face),
    frames,
    status,
    mechanisms,
    outputs,
    evidence: str(responses.evidence, "observation"),
    validation:
      !!mechanisms &&
      keys(report.controls).every((k) =>
        Object.hasOwn(doc(report.validation), k),
      ),
    json: store.files(root, path, expected),
    native: media("model.ggg"),
    plan: media("parts.json"),
    preview: media("preview.glb"),
    textured: doc(report.preview).appearance === true,
  };
  store.catalog.discoveries.push(item);
  store.details.set(key, () => loadDetails(root, dir, report, item));
}

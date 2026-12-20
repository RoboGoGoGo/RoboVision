import {
  existsSync,
  lstatSync,
  readdirSync,
  realpathSync,
  statSync,
} from "node:fs";
import { basename, delimiter, dirname, join, resolve } from "node:path";
import type {
  Box,
  Catalog,
  DiscoveryDetails,
  Episode,
  EpisodeDetails,
  LabelScore,
  LabelSource,
  Matrix,
  Mode,
  Run,
  Scan,
  ScanDetails,
  Scene,
  SceneDetails,
  SceneObject,
} from "../types.ts";
import { category, median, modeNames, objectName, pretty } from "../types.ts";
import {
  boxes,
  checked,
  doc,
  hash,
  id,
  json,
  num,
  read,
  register,
  rows,
  str,
  triple,
  validArtifact,
  type Doc,
  type FileRef,
} from "./files.ts";

import { addMatches } from "./matches.ts";
import { addDiscovery } from "./controls.ts";
import {
  orbitReview,
  productDetails,
  productFrames,
  productName,
} from "./products.ts";

const numbers = (x: unknown) =>
  rows(x).filter((v): v is number => num(v) !== null);
const strings = (x: unknown) => rows(x).map((v) => str(v));
const matrix = (x: unknown) => rows(x).map(numbers);
const realMatrix = (m: Matrix) =>
  m.length === 4 && m.every((r) => r.length === 4);
const asMode = (x: unknown): Mode =>
  x === "rgb" || x === "refined" || x === "calibrated" || x === "masks"
    ? x
    : "local";
const localRoots = (name: string, defaultValue = "") =>
  (process.env[name] ?? defaultValue)
    .split(delimiter)
    .filter(Boolean)
    .map((r) => resolve(r));
const isFile = (file: string) => existsSync(file) && lstatSync(file).isFile();
const ordered = (a: string, b: string) =>
  a.localeCompare(b, "en", { numeric: true });
const directoryNames = (root: string) =>
  readdirSync(root, { withFileTypes: true })
    .filter((e) => e.isDirectory() && !e.name.startsWith("."))
    .map((e) => e.name)
    .sort(ordered);
const filesToSkip = new Set([
  ".next",
  "node_modules",
  "assets",
  "observations",
  "frames",
  "skins",
  "videos",
  "data",
  "meta",
  "__pycache__",
  "dist",
  "catalog",
  "indexes",
]);
const liveModeOrder = { rgb: 0, refined: 1, calibrated: 2, masks: 3, local: 4 };
type Details = ScanDetails | EpisodeDetails | SceneDetails | DiscoveryDetails;
export type Snapshot = {
  catalog: Catalog;
  media: Map<string, FileRef>;
  details: Map<string, () => Details>;
};
type Config = {
  cwd?: string;
  roots?: string[];
  videos?: string[];
  now?: number;
  examples?: boolean;
};
type ProductList = Map<
  string,
  {
    order?: number;
    name: string;
    overview: string;
    previous?: string;
    version?: string;
  }
>;
type Entry = {
  key: string;
  root: string;
  dir: string;
  report: Doc;
  time: number;
  size: number;
  model: string;
  ggg?: string;
  json?: string;
  preview?: boolean;
  orbit?: Doc;
};
type Batch = {
  mode: Mode;
  run: string;
  score: Doc;
  progress: Doc;
  updated: number;
  scans: Entry[];
  report?: string;
};
export type Store = {
  catalog: Catalog;
  media: Map<string, FileRef>;
  details: Map<string, () => Details>;
  cwd: string;
  files: (root: string, path: string, digest?: string) => string;
};
const cache = new Map<string, { stamp: string; data: Doc }>();
const manifestDigests = new WeakMap<Doc, string>();
function manifest(root: string, path: string): Doc {
  const info = statSync(checked(root, path));
  const stamp = info.size + "-" + info.mtimeMs + "-" + info.ino;
  const old = cache.get(path);
  if (old?.stamp === stamp) return old.data;
  if (cache.size > 4000) cache.clear();
  // Hash the exact bytes that supplied the review, even if a scan is replaced later.
  const raw = ["scan.json", "discovery.json"].includes(basename(path))
    ? read(root, path)
    : undefined;
  const data = raw ? doc(JSON.parse(raw.toString())) : json(root, path);
  if (
    raw &&
    (basename(path) === "discovery.json" ||
      ["model.glb", "model.ggg"].every((k) =>
        /^[0-9a-f]{64}$/.test(str(doc(data.sha256)[k])),
      ))
  )
    manifestDigests.set(data, hash(raw));
  cache.set(path, { stamp, data });
  return data;
}
function lookup(root: string, dir: string, name: string): Doc {
  const path = join(dir, name);
  return isFile(path) ? manifest(root, path) : {};
}

function addEpisode(store: Store, root: string, dir: string, header: Doc) {
  const file = join(dir, "steps.jsonl");
  const data = read(root, file, 64 * 1024 * 1024);
  if (hash(data) !== header.steps_sha256) throw new Error("Bad step checksum");
  const steps = data
    .toString()
    .trim()
    .split("\n")
    .map((line) => doc(JSON.parse(line)));
  if (steps.length !== header.steps) throw new Error("Incomplete episode");
  const images = steps.map((s) => {
    const name = str(s.rgb);
    if (!/^observations\/[0-9a-f]{64}\.png$/.test(name))
      throw new Error("Unexpected image");
    return store.files(root, join(dir, name), basename(name, ".png"));
  });
  const controls = doc(header.controls);
  const times = steps.map(
    (s) => (num(s.time_s) ?? NaN) - (num(steps[0].time_s) ?? 0),
  );
  const width = rows(controls.state_names).length;
  const count = num(controls.commands_per_step) ?? 1;
  const actions = rows(controls.action_names).length;
  if (steps.length < 2 || !Number.isSafeInteger(count) || count < 1)
    throw new Error("Invalid episode length");
  for (const [i, s] of steps.entries()) {
    if (
      !Number.isFinite(times[i]) ||
      (i > 0 && times[i] <= times[i - 1]) ||
      s.step !== i
    )
      throw new Error("Unordered observations");
    if (numbers(s.state).length !== width) throw new Error("Invalid state");
    const valid = actions > 0 && i < steps.length - 1;
    const commands = matrix(s.actions);
    if (
      s.action_valid !== valid ||
      commands.length !== (valid ? count : 0) ||
      commands.some((row) => row.length !== actions)
    )
      throw new Error("Commands do not align with observations");
  }
  const seconds = num(header.duration_s) ?? 0;
  if (Math.abs(times[steps.length - 1] - seconds) > 1e-6)
    throw new Error("Invalid duration");
  const meta: Episode = {
    id: id("episode" + dir),
    index: store.catalog.episodes.length,
    name:
      controls.controller === "gantry_joint_effort"
        ? "Drawer transfer"
        : pretty(
            basename(dir) === "episode"
              ? basename(dirname(dir))
              : basename(dir),
          ),
    source: str(controls.source, "observation"),
    instruction: str(header.instruction),
    stepCount: steps.length,
    seconds,
    fps: seconds ? (steps.length - 1) / seconds : 0,
    cameras: 1,
    width,
    controls: actions,
    example: false,
    thumb: images[0],
    json: store.files(root, join(dir, "episode.json")),
  };
  store.catalog.episodes.push(meta);
  store.details.set(meta.id, () => ({
    images,
    times,
    commandsPerStep: count,
    streams: [],
    states: steps.map((s) => numbers(s.state)),
    actions: steps.flatMap((s) => (s.action_valid ? matrix(s.actions) : [])),
    stateNames: strings(controls.state_names),
    actionNames: strings(controls.action_names),
    controller: str(controls.controller),
  }));
}

function addLeRobot(
  store: Store,
  root: string,
  dir: string,
  header: Doc,
  byScan: Map<string, Episode[]>,
) {
  const fps = num(header.fps);
  if (!fps || fps <= 0) return;
  const stateNames = strings(header.state_names),
    actionNames = strings(header.action_names);
  for (const row of rows(header.episodes).map(doc)) {
    const i = num(row.index),
      steps = num(row.steps);
    if (
      i === null ||
      i < 0 ||
      !Number.isSafeInteger(i) ||
      !steps ||
      !Number.isSafeInteger(steps) ||
      steps < 2
    )
      throw new Error("Invalid episode");
    const streams = rows(row.streams)
      .map(doc)
      .map((stream, j) => {
        const name = str(stream.file);
        if (!/^videos\/[\w.-]+\/chunk-\d+\/file-\d+\.mp4$/.test(name))
          throw new Error("Unsupported video key");
        const start = num(stream.start),
          stop = num(stream.stop);
        const digest = str(stream.sheet_sha256);
        if (digest && !/^[0-9a-f]{64}$/.test(digest))
          throw new Error("Invalid frame sheet digest");
        const frames = digest ? steps - 1 : steps;
        if (
          start === null ||
          stop === null ||
          start < 0 ||
          Math.abs((stop - start) * fps - frames) > 0.02 ||
          Math.abs(start * fps - Math.round(start * fps)) > 0.01
        )
          throw new Error("Invalid clip offsets");
        return {
          name: str(stream.name).replace(/^observation\.images\./, ""),
          url: store.files(root, join(dir, name)),
          sheet: digest
            ? store.files(
                root,
                join(dir, ".robovision", i + "-" + j + ".webp"),
                digest,
              )
            : undefined,
          start,
          stop,
        };
      });
    if (!streams.length) throw new Error("No cameras");
    if (streams.some((s) => !!s.sheet !== !!streams[0].sheet))
      throw new Error("Missing camera sheet");
    const key = id("lerobot" + dir + "@" + i);
    const meta: Episode = {
      id: key,
      source: basename(dir),
      name: "Episode " + String(i).padStart(3, "0"),
      index: i,
      instruction: str(row.instruction),
      stepCount: steps,
      seconds: (steps - 1) / fps,
      fps,
      cameras: streams.length,
      width: stateNames.length,
      controls: actionNames.length,
      thumb: store.files(root, join(dir, ".robovision", i + ".webp")),
      example: false,
    };
    store.catalog.episodes.push(meta);
    const digest = str(row.scan_sha256);
    if (/^[a-f0-9]{64}$/.test(digest)) {
      const episodes = byScan.get(digest) ?? [];
      episodes.push(meta);
      byScan.set(digest, episodes);
    }
    store.details.set(key, () => {
      const commands = json(root, join(dir, ".robovision", i + ".json.gz"));
      const states = matrix(commands.states),
        actions = matrix(commands.actions);
      if (
        states.length !== steps ||
        actions.length !== steps - 1 ||
        states.some((s) => s.length !== stateNames.length) ||
        actions.some((s) => s.length !== actionNames.length)
      )
        throw new Error("Command shape mismatch");
      return {
        streams,
        stateNames,
        actionNames,
        states,
        actions,
        commandsPerStep: 1,
        times: streams[0].sheet
          ? states.map((_, step) => step / fps)
          : undefined,
        controller: str(header.controller),
      };
    });
  }
}

function addRoom(store: Store, root: string, dir: string, room: Doc) {
  const digest = str(room.asset),
    recording = str(room.recording);
  const [width, heightPx] = rows(room.image_size).map(num);
  const [fx, fy, cx, cy] = rows(room.intrinsics).map(num);
  const triangles = num(room.triangles),
    views = num(room.texture_views);
  const cell = num(room.cell_m),
    count = num(room.frames);
  const sha = /^[a-f0-9]{64}$/;
  if (
    !sha.test(digest) ||
    !sha.test(recording) ||
    room.frame !== "first_camera_gltf" ||
    !width ||
    !heightPx ||
    !fx ||
    !fy ||
    cx == null ||
    cy == null ||
    !triangles ||
    !views ||
    !cell ||
    !count ||
    Math.min(width, heightPx, fx, fy, triangles, views, cell) <= 0 ||
    ![width, heightPx, triangles, views, count].every(Number.isSafeInteger) ||
    count < 2 ||
    views > count
  )
    throw new Error("Invalid room mesh");

  const layers = lookup(root, dir, "layers.json");
  const split = layers.schema === "robovision/room-layers/1";
  const used = rows(layers.edits).map((e) => num(doc(e).frame));
  if (
    split &&
    (used.length !== count ||
      used.some(
        (v, i) =>
          v === null ||
          !Number.isSafeInteger(v) ||
          v < 0 ||
          (i > 0 && v <= (used[i - 1] ?? -1)),
      ) ||
      used[0] !== layers.reference_frame)
  )
    throw new Error("Invalid room layer frames");
  // A standalone mesh is portable. Only attach photos from a matching scan.
  const parent = dirname(dir),
    path = join(parent, "recording.json");
  let frames: SceneDetails["frames"] = [];
  let linked = false;
  let scale = "Estimated";
  if (dir !== root && isFile(path)) {
    const raw = read(root, path).toString().trimEnd();
    if (hash(raw) === recording) {
      const take = doc(JSON.parse(raw));
      linked = true;
      if (
        take.schema !== "robovision/recording/1" ||
        take.kind !== "scan" ||
        (!split && rows(take.frames).length !== count)
      )
        throw new Error("Invalid room recording");
      if (doc(take.calibration).scale_source === "anchor") scale = "Anchored";
      frames = rows(take.frames)
        .map(doc)
        .filter((row) => !split || used.includes(num(row.frame)))
        .map((row) => {
          const name = str(row.rgb),
            expected = str(doc(take.sha256)[name]);
          if (!/^frames\/\d+\.png$/.test(name) || !sha.test(expected))
            throw new Error("Invalid room photo");
          return {
            image: store.files(
              root,
              checked(root, join(parent, name)),
              expected,
            ),
            time: num(row.time_s) ?? 0,
            frame: num(row.frame) ?? 0,
            objects: {},
          };
        });
    }
  }
  const model = store.files(root, checked(root, join(dir, "room.glb")), digest);
  if (split) {
    const assembly = doc(layers.layers);
    const transform = matrix(assembly.background_transform);
    const modelHash = str(assembly.asset);
    const raw = read(root, join(dir, "scene.json"));
    const document = doc(JSON.parse(raw.toString()));
    const evidence = doc(document.evidence);
    const validation = read(root, join(dir, "validation.json"));
    const report = doc(JSON.parse(validation.toString()));
    const names = rows(document.objects).map((item) => str(doc(item).name));
    if (
      layers.background !== digest ||
      layers.recording !== recording ||
      layers.scene !== hash(raw) ||
      layers.validation !== hash(validation) ||
      document.schema !== "robovision/scene/1" ||
      evidence.recording !== recording ||
      evidence.source !== "room_split" ||
      !sha.test(modelHash) ||
      !realMatrix(transform) ||
      !names.length ||
      new Set(names).size !== names.length ||
      names.some(
        (n) =>
          !n || n === "room_background" || !rows(layers.objects).includes(n),
      ) ||
      rows(layers.objects).length !== names.length ||
      JSON.stringify(evidence.frames) !== JSON.stringify(used) ||
      (linked &&
        (frames.length !== count || frames.some((f, i) => f.frame !== used[i])))
    )
      throw new Error("Mismatched room layers");
    return addScene(store, root, dir, document, {
      frames,
      count,
      validation: report,
      layers: {
        model: store.files(
          root,
          checked(root, join(dir, "layers.glb")),
          modelHash,
        ),
        background: model,
        transform,
        steps: num(doc(report.simulation).steps) ?? 0,
        omitted: rows(layers.omitted_frames).length,
      },
    });
  }
  const scene: Scene = {
    id: id("room" + dir),
    recording: id("room" + recording),
    name: pretty(
      basename(dir) === "mesh" && dir !== root
        ? basename(parent)
        : basename(dir),
    ),
    mode: "Room mesh",
    room: { triangles, views, cell, model },
    ok: null,
    issues: [],
    frames: count,
    objects: 0,
    thumb: frames[0]?.image,
    json: store.files(root, join(dir, "room.json")),
    updated: statSync(join(dir, "room.json")).mtimeMs,
    example: false,
  };
  store.catalog.scenes.push(scene);
  store.details.set(
    scene.id,
    () =>
      ({
        frames,
        relations: [],
        scale,
        camera: {
          width,
          heightPx,
          focal: Math.min(fx, fy),
          height: 0,
          up: [0, -1, 0],
        },
        objects: [],
      }) satisfies SceneDetails,
  );
}

function addScene(
  store: Store,
  root: string,
  dir: string,
  document: Doc,
  split?: {
    frames: SceneDetails["frames"];
    count: number;
    layers: Scene["layers"];
    validation: Doc;
  },
) {
  const take = lookup(root, dir, "recording.json");
  const validation = split?.validation ?? lookup(root, dir, "validation.json");
  const parent = basename(dirname(dir));
  const label = ["recording", "scene"].includes(basename(dir))
    ? parent
    : basename(dir);
  const family = ["recording", "scene"].includes(basename(dir))
    ? dirname(dir)
    : dir;
  const recording = label.startsWith("video-") ? dirname(family) : family;
  const sub = label.startsWith("video-") ? basename(recording) : label;
  const name = /^\d+$/.test(sub) ? "Scene " + Number(sub) : pretty(sub);
  const key = id("scene" + dir);
  const assets = rows(document.objects).map(doc);
  const evidence = doc(document.evidence);
  const kitchen = evidence.placement === "kitchen";
  const previews = kitchen ? lookup(root, dir, "studio-models.json") : {};
  const models = assets.map((item) => {
    const ggg = str(item.asset),
      glb = str(item.visual) || str(previews[ggg]);
    return {
      model: glb
        ? store.files(root, validArtifact(root, dir, glb, "glb"), glb)
        : undefined,
      native: ggg
        ? store.files(root, validArtifact(root, dir, ggg, "ggg"), ggg)
        : undefined,
    };
  });
  const frames =
    split?.frames ??
    rows(take.frames)
      .map(doc)
      .map((frame) => {
        const image = str(frame.rgb);
        if (!/^frames\/\d+\.png$/.test(image))
          throw new Error("Unsupported scene image");
        const objects = Object.fromEntries(
          Object.entries(doc(frame.objects)).map(([k, raw]) => {
            const o = doc(raw),
              mask = str(o.mask);
            return [
              k,
              {
                label: str(o.label, k),
                box: numbers(o.box_xyxy),
                mask: /^(?:masks\/[\w.-]+|frames\/\d+_\w+)\.png$/.test(mask)
                  ? store.files(
                      root,
                      join(dir, mask),
                      str(doc(take.sha256)[mask]),
                    )
                  : undefined,
              },
            ];
          }),
        );
        return {
          image: store.files(
            root,
            join(dir, image),
            str(doc(take.sha256)[image]),
          ),
          time: num(frame.time_s) ?? 0,
          frame: num(frame.frame) ?? 0,
          objects,
        };
      });
  const photo =
    kitchen && frames.length === 1
      ? str(doc(take.sha256)[str(doc(rows(take.frames)[0]).rgb)])
      : "";
  const seconds = kitchen
    ? num(lookup(root, dir, "timing.json").seconds)
    : null;
  const review = doc(evidence.kitchen_review);
  const reviewer = kitchen ? str(review.model) : "";
  const mode = reviewer
    ? reviewer === "geometry" || reviewer === "geometry-refit"
      ? pretty(reviewer)
      : reviewer.replace(/-Instruct$/, "")
    : kitchen
      ? evidence.pipeline === "fitted"
        ? "Fitted"
        : evidence.pipeline === "fast"
          ? "Fast"
          : "Full"
      : label.startsWith("video-")
        ? pretty(label.slice(6))
        : pretty(str(evidence.scale_source, "scene"));
  const scene: Scene = {
    kitchen: kitchen
      ? {
          ...(existsSync(join(dir, "projection.png"))
            ? { projection: store.files(root, join(dir, "projection.png")) }
            : {}),
          ...(seconds !== null && seconds >= 0 ? { seconds } : {}),
          detections: num(evidence.detections) ?? 0,
          placed: assets.filter((a) => doc(a.evidence).geometry !== "inferred")
            .length,
          catalog: assets.filter((a) => doc(a.evidence).geometry === "catalog")
            .length,
          steps: num(doc(validation.simulation).steps) ?? 0,
        }
      : undefined,
    id: key,
    recording: /^[a-f0-9]{64}$/.test(photo)
      ? id("kitchen" + photo)
      : id("recording" + recording),
    name,
    layers: split?.layers,
    mode: split ? "Room layers" : mode,
    ok: typeof validation.ok === "boolean" ? validation.ok : null,
    issues: rows(validation.issues)
      .map(doc)
      .map(
        (issue) =>
          pretty(str(issue.kind, "issue")) +
          " · " +
          str(issue.object, str(issue.subject, "Scene")) +
          (issue.other ? " / " + str(issue.other) : ""),
      ),
    frames: split?.count ?? frames.length,
    objects: assets.length,
    thumb: frames[0]?.image,
    json: store.files(root, join(dir, "scene.json")),
    updated: statSync(join(dir, "scene.json")).mtimeMs,
    example: false,
  };
  store.catalog.scenes.push(scene);
  store.details.set(key, () => {
    const objects = assets.map((item, i): SceneObject => {
      const info = doc(item.evidence),
        scan = doc(info.scan);
      const ref = str(item.asset);
      const shape = ref
        ? boxes(root, validArtifact(root, dir, ref, "ggg"), ref)
        : [];
      return {
        ...models[i],
        name: str(item.name),
        label: str(item.label),
        role: str(item.role, "object"),
        position: triple(item.translation_m),
        yaw: num(item.yaw_rad) ?? 0,
        boxes: shape,
        geometry: str(info.geometry),
        projectionIoU: num(info.projection_iou) ?? undefined,
        design: str(info.design),
        score: num(info.score) ?? undefined,
        support: str(info.support),
        warnings: rows(info.warnings)
          .map((w) => str(w))
          .filter(Boolean),
        size:
          scan.size_m || info.size_m
            ? triple(scan.size_m ?? info.size_m)
            : undefined,
        color: triple(scan.base_color_srgb, [164, 175, 190]),
      };
    });
    const relations = relationNames(document);
    const cam = doc(document.camera);
    const width = num(rows(evidence.image_size)[0]),
      heightPx = num(rows(evidence.image_size)[1]);
    const focal = num(rows(cam.intrinsics)[0]),
      height = num(cam.height_m);
    return {
      camera:
        (kitchen || split) &&
        width &&
        heightPx &&
        height &&
        focal &&
        Math.min(width, heightPx, focal, height) > 0
          ? {
              width,
              heightPx,
              height,
              focal,
              up: triple(cam.up, [0, -1, 0]),
              floor: evidence.floor_rgb
                ? triple(evidence.floor_rgb)
                : undefined,
            }
          : undefined,
      frames,
      objects,
      relations,
      review: reviewer
        ? {
            model: reviewer,
            noFit: num(doc(review.counts).no_fit) ?? 0,
            edits: rows(review.decisions)
              .map(doc)
              .filter((r) =>
                ["moved", "added", "rejected", "declined"].includes(
                  str(r.status),
                ),
              )
              .map((r) => {
                const name = str(r.name);
                const asset = assets.find((a) => a.name === name);
                return {
                  name,
                  label: str(r.label),
                  status: str(r.status),
                  before:
                    r.reason === "poor_alignment"
                      ? (num(r.mask_before) ?? undefined)
                      : undefined,
                  after:
                    asset && (r.status === "moved" || r.status === "added")
                      ? (num(doc(asset.evidence).mask_iou) ?? undefined)
                      : undefined,
                };
              }),
          }
        : undefined,
      skipped: rows(evidence.skipped)
        .map(doc)
        .map((row) => ({
          name: str(row.name),
          label: str(row.label),
          reason: str(row.reason),
          target: str(row.target),
        })),
      scale:
        split && evidence.scale_source === "anchor"
          ? "Anchored"
          : str(evidence.scale_source, "unknown"),
    };
  });
}

function readRecognition(fusion: Doc): ScanDetails["recognition"] {
  const raw = doc(fusion.recognition);
  if (
    raw.source !== "supplied" &&
    raw.source !== "predicted" &&
    raw.source !== "unknown"
  )
    return;
  const score = (v: unknown): LabelScore | undefined => {
    const item = doc(v);
    const label = str(item.label).trim().slice(0, 80);
    const cosine = num(item.cosine);
    if (label && cosine !== null && Math.abs(cosine) <= 1.001)
      return { label, cosine };
  };
  const candidates = rows(raw.candidates)
    .slice(0, 5)
    .map(score)
    .filter((p): p is LabelScore => !!p);
  if (!candidates.length) return;
  const votes = rows(raw.views)
    .slice(0, 8)
    .flatMap((item) => {
      const vote = score(item);
      const index = num(doc(item).input);
      return vote && index !== null && Number.isSafeInteger(index) && index >= 0
        ? [{ ...vote, index }]
        : [];
    });
  const agreement = num(raw.agreement);
  return {
    source: raw.source,
    model: str(raw.model),
    decision: str(raw.decision),
    count: num(raw.vocabulary_size),
    margin: num(raw.margin),
    agreement:
      agreement !== null && agreement >= 0 && agreement <= 1 ? agreement : null,
    votes,
    candidates,
    alternative: score(raw.alternative),
  };
}

function scanDetails(
  report: Doc,
  shapes: Box[],
  measured?: unknown,
): ScanDetails {
  const fusion = doc(report.fusion),
    sweep = doc(fusion.sweep),
    twin = doc(fusion.twin),
    mass = doc(report.mass_kg);
  const first = matrix(fusion.first_camera_from_asset);
  const plane = doc(fusion.flat_base);
  const texture = doc(report.texture);
  const records = rows(fusion.registration).map(doc);
  const reg = records[0] ?? {};
  const fit =
    records.find((r) => r.method === "feature_refinement") ?? doc(measured);
  return {
    mass: num(mass.value),
    massSource: str(mass.source, "unknown"),
    friction: num(doc(doc(report.material).friction).value),
    finish: str(report.finish_preset, "unknown"),
    cameras:
      twin.pose_source === "independent_profile_fits"
        ? []
        : rows(fusion.camera_from_first).map(matrix).filter(realMatrix),
    first: realMatrix(first) ? first : undefined,
    retained: numbers(sweep.retained),
    samples: productFrames(fusion) ? numbers(sweep.video_frames) : [],
    agreement: numbers(sweep.agreement),
    recovered: sweep.edge_recovery === true,
    recognition: readRecognition(fusion),
    product: productDetails(twin),
    reportDigest: manifestDigests.get(report),
    texture: texture.selection
      ? {
          selection: str(texture.selection),
          before: num(texture.initial_seams),
          after: num(texture.seams),
          measured: num(texture.observed_edges),
          changed: num(texture.changed_faces),
          fallback: str(texture.fallback),
        }
      : undefined,
    base:
      typeof plane.applied === "boolean"
        ? {
            applied: plane.applied,
            height: num(plane.trimmed_height_m),
            loss: num(plane.max_support_loss),
            reason: str(plane.reason),
          }
        : undefined,
    refinement:
      fit.method === "feature_refinement"
        ? {
            accepted: fit.accepted === true,
            windows: fit.windows === true,
            reason: str(fit.reason),
            tracks: num(fit.tracks),
            before: num(fit.median_before_px),
            after: num(fit.median_after_px),
            inliers: num(fit.inlier_fraction),
            views: num(fit.supported_views),
            focal: num(fit.focal_px),
          }
        : undefined,
    boxes: shapes,
    resolution: num(fusion.resolution),
    method:
      str(twin.camera_model) ||
      [str(reg.method), str(reg.model)].filter(Boolean).join(" "),
    scaleSamples: numbers(fusion.scale_samples),
  };
}

function collectVideo(roots: string[]) {
  const result = new Map<string, { root: string; path: string }>();
  for (const raw of roots) {
    if (!existsSync(raw)) continue;
    const root = realpathSync(raw);
    for (const family of directoryNames(root)) {
      const base = join(root, family);
      for (const category of directoryNames(base)) {
        const folder = join(base, category);
        for (const name of directoryNames(folder)) {
          const file = join(folder, name, "rgb_video.mp4");
          if (isFile(file)) result.set(name, { root, path: file });
        }
      }
    }
  }
  return result;
}
function sourceSummary(batch: Batch, now: number, example = false): Run {
  const { run, mode, scans, progress, score } = batch;
  const failed = rows(score.rows)
    .map(doc)
    .filter((row) => row.error)
    .map((row) => str(row.category));
  for (const problem of strings(progress.failed))
    if (!failed.includes(problem)) failed.push(problem);
  const expected = num(progress.total) ?? num(doc(score.summary).clips);
  const reviews = [
    ...rows(score.rows),
    ...scans.flatMap((s) => (s.orbit ? [s.orbit] : [])),
  ];
  const evaluated = reviews.length || (Array.isArray(score.rows) ? 0 : null);
  const testScores = reviews.flatMap((r) =>
    rows(doc(r).targets)
      .map((v) => num(doc(v).iou))
      .filter((v): v is number => v !== null && v >= 0 && v <= 1),
  );
  const updated = Math.max(
    batch.updated,
    num(progress.updated_ms) ?? 0,
    ...scans.map((s) => s.time),
  );
  let state: Run["state"] = "available";
  if (expected !== null)
    state =
      scans.length + failed.length >= expected
        ? failed.length
          ? "failed"
          : "complete"
        : "partial";
  if (progress.status === "running")
    state = now - updated > 120000 ? "interrupted" : "running";
  if (progress.status === "failed") state = "failed";
  const flatBase = score.flat_base === true;
  const patches = score.texture === "patches";
  return {
    id: id(run),
    name:
      mode === "local"
        ? pretty(basename(run))
        : modeNames[mode] +
          (flatBase ? " · flat base" : "") +
          (patches ? " · patches" : ""),
    flatBase,
    patches,
    mode,
    state,
    example,
    expected,
    failed,
    evaluated,
    testScores,
    completed: scans.length,
    bytes: scans.reduce((sum, x) => sum + x.size, 0),
    updated,
    started: num(progress.started_ms) ?? undefined,
    active: str(progress.current),
    scores: batch.report,
  };
}

function linkRefinements(catalog: Catalog, cameras: Map<string, string>) {
  // Compare the same sequence and frame numbers only. Multiple baselines are ambiguous.
  const modes = new Map(catalog.runs.map((r) => [r.id, r.mode]));
  const flat = new Set(catalog.runs.filter((r) => r.flatBase).map((r) => r.id));
  const patches = new Set(
    catalog.runs.filter((r) => r.patches).map((r) => r.id),
  );
  const signature = (s: Scan) =>
    JSON.stringify([
      flat.has(s.run),
      s.key,
      s.sequence,
      s.targets.map((t) => t.frame),
    ]);
  // Compare textures only on matched cameras, geometry and support assumptions.
  const refinementKey = (s: Scan) =>
    JSON.stringify([patches.has(s.run), signature(s)]);
  const textureKey = (s: Scan) =>
    JSON.stringify([
      signature(s),
      cameras.get(s.id),
      modes.get(s.run),
      s.size,
      s.faces,
      s.views,
      s.coverage,
      s.targets.map((t) => [t.pixels, t.iou]),
    ]);
  const local = new Map<string, Scan | null>();
  for (const s of catalog.scans) {
    if (
      patches.has(s.run) ||
      !s.sequence ||
      !cameras.has(s.id) ||
      !s.targets.length
    )
      continue;
    const key = textureKey(s);
    local.set(key, local.has(key) ? null : s);
  }
  for (const s of catalog.scans) {
    if (!patches.has(s.run) || !s.sequence) continue;
    const base = local.get(textureKey(s));
    if (!base) continue;
    s.targets.forEach((t, i) => {
      const prior = base.targets[i];
      if (t.colors && prior.colors && prior.error != null && t.error != null)
        t.baseline = { colors: prior.colors, error: prior.error };
    });
  }
  const originals = new Map<string, Scan | null>();
  for (const s of catalog.scans) {
    if (modes.get(s.run) !== "rgb" || !s.sequence || s.median === null)
      continue;
    const key = refinementKey(s);
    originals.set(key, originals.has(key) ? null : s);
  }
  for (const s of catalog.scans) {
    if (modes.get(s.run) !== "refined" || !s.sequence || s.median === null)
      continue;
    const base = originals.get(refinementKey(s));
    if (!base || base.median === null) continue;
    s.rgbId = base.id;
    s.change = Math.round((s.median - base.median) * 1000) / 10;
  }
}

export function buildSnapshot(config: Config = {}): Snapshot {
  const now = config.now ?? Date.now();
  const cwd = realpathSync(config.cwd ?? process.cwd());
  const catalog: Catalog = {
    matches: [],
    benchmarks: [],
    scans: [],
    runs: [],
    scenes: [],
    episodes: [],
    discoveries: [],
    warnings: [],
    revision: "",
  };
  const media = new Map<string, FileRef>(),
    details = new Map<string, () => Details>();
  const store: Store = {
    catalog,
    media,
    details,
    cwd,
    files: (root, path, expected) => register(media, root, path, expected),
  };
  const samples = join(cwd, "samples");
  const demos = isFile(join(samples, "scans.json.gz"))
    ? manifest(samples, join(samples, "scans.json.gz"))
    : {};
  const revised = isFile(join(samples, "refined.json.gz"))
    ? manifest(samples, join(samples, "refined.json.gz"))
    : {};
  const videos = collectVideo(config.videos ?? localRoots("ROBOVISION_VIDEOS"));
  const cameras = new Map<string, string>();
  const batches = new Map<string, Batch>();
  const collections = new Map<string, ProductList>();
  const episodesByScan = new Map<string, Episode[]>();
  const visited = new Set<string>();
  function batch(root: string, dir: string) {
    const current = batches.get(dir);
    if (current) return current;
    const score = lookup(root, dir, "scores.json");
    const candidate = lookup(root, dir, "progress.json");
    const progress = candidate.schema === "robovision/run/1" ? candidate : {};
    const building = !!progress.schema && progress.status !== "complete";
    const isScore = asMode(score.mode) !== "local";
    const value: Batch = {
      run: dir,
      mode: asMode(progress.mode ?? score.mode),
      score: building ? progress : isScore ? score : progress,
      progress,
      scans: [],
      updated:
        isScore && !building ? statSync(join(dir, "scores.json")).mtimeMs : 0,
      report:
        isScore && !building
          ? store.files(root, join(dir, "scores.json"))
          : undefined,
    };
    batches.set(dir, value);
    return value;
  }
  const surfaces = new Map<string, NonNullable<Scene["surfaces"]>>();
  function walk(root: string, dir: string, depth: number) {
    if (visited.has(dir)) return;
    visited.add(dir);
    try {
      const matches = lookup(root, dir, "matches.json");
      if (matches.schema === "robovision/matches/1") {
        addMatches(store, root, dir, matches);
        return;
      }
      const discovery = lookup(root, dir, "discovery.json");
      if (discovery.schema === "robovision/discovery/1") {
        addDiscovery(
          store,
          root,
          dir,
          discovery,
          manifestDigests.get(discovery),
        );
        return;
      }
      const index = lookup(root, join(dir, ".robovision"), "index.json");
      if (index.schema === "robovision/studio-episodes/1") {
        addLeRobot(store, root, dir, index, episodesByScan);
        return;
      }
      // A dataset can embed a copy of a source scan for replay.
      if (
        isFile(join(dir, "payload", "scan.json")) &&
        lookup(root, dir, "manifest.json").episodes
      )
        return;
      const episode = lookup(root, dir, "episode.json");
      if (episode.schema === "robovision/episode/1") {
        addEpisode(store, root, dir, episode);
        return;
      }
      const room = lookup(root, dir, "room.json");
      if (room.schema === "robovision/room-mesh/1") {
        addRoom(store, root, dir, room);
        return;
      }
      if (isFile(join(dir, "surface.json"))) {
        const surface = lookup(root, dir, "surface.json");
        if (surface.schema === "robovision/surface/1") {
          const photo = str(surface.photo),
            digest = str(surface.asset);
          const [width, heightPx] = numbers(surface.image_size);
          const camera = doc(surface.camera);
          const focal = num(rows(camera.intrinsics)[0]),
            height = num(camera.height_m);
          const triangles = num(surface.triangles);
          if (
            ![photo, digest].every((v) => /^[a-f0-9]{64}$/.test(v)) ||
            !focal ||
            !height ||
            !triangles ||
            !width ||
            !heightPx ||
            Math.min(width, heightPx, focal, height, triangles) <= 0
          )
            throw new Error("Invalid surface reference");
          const key = id("kitchen" + photo);
          const group = surfaces.get(key) ?? [];
          group.push({
            model: store.files(
              root,
              checked(root, join(dir, "surface.glb")),
              digest,
            ),
            depth: str(surface.depth),
            triangles,
            camera: {
              width,
              heightPx,
              focal,
              height,
              up: triple(camera.up, [0, -1, 0]),
            },
          });
          surfaces.set(key, group);
          return;
        }
      }
      const scene = lookup(root, dir, "scene.json");
      if (scene.schema === "robovision/scene/1") {
        addScene(store, root, dir, scene);
        return;
      }
      const report = lookup(root, dir, "scan.json");
      if (report.schema === "robovision/scan/1") {
        const model = checked(root, join(dir, "model.glb"));
        const ggg = checked(root, join(dir, "model.ggg"));
        const meta = join(dir, "scan.json");
        const hashes = doc(report.sha256);
        const group = batch(root, dir === root ? dir : dirname(dir));
        let orbit: Doc | undefined;
        if (
          dir !== root &&
          doc(doc(report.fusion).twin).pose_source === "joint_profile_da3"
        ) {
          const folder = join(group.run, ".robovision", basename(dir));
          if (isFile(join(folder, "orbit.json"))) {
            try {
              orbit = orbitReview(
                report,
                manifestDigests.get(report),
                lookup(root, folder, "orbit.json"),
              );
            } catch {
              // A broken evaluation must not hide a valid asset.
            }
            if (!orbit)
              catalog.warnings.push(
                "Ignored stale or invalid product checks for " +
                  basename(dir) +
                  ".",
              );
          }
        }
        group.scans.push({
          root,
          dir,
          key: basename(dir),
          report,
          orbit,
          time: statSync(meta).mtimeMs,
          size: [model, ggg, meta].reduce((n, p) => n + statSync(p).size, 0),
          model: store.files(root, model, str(hashes["model.glb"])),
          ggg: store.files(root, ggg, str(hashes["model.ggg"])),
          json: store.files(root, meta),
        });
        return;
      }
      if (
        isFile(join(dir, "progress.json")) ||
        isFile(join(dir, "scores.json"))
      )
        batch(root, dir);
      if (depth >= 5) return;
      for (const name of directoryNames(dir))
        if (!filesToSkip.has(name)) walk(root, join(dir, name), depth + 1);
    } catch {
      catalog.warnings.push(
        "Could not read " +
          basename(dir) +
          ". Check its manifest and local files.",
      );
    }
  }
  for (const dir of config.roots ?? localRoots("ROBOVISION_RUNS", "../runs")) {
    if (!existsSync(dir)) continue;
    const root = realpathSync(dir);
    // Product packs identify a particular fit by its scan digest, even when
    // multiple runs have the same filename or product label.
    if (isFile(join(root, "products.json"))) {
      try {
        const collection: ProductList = new Map();
        const products = Object.values(lookup(root, root, "products.json")).map(
          doc,
        );
        for (const item of products) {
          const digest = str(item.scan_sha256);
          if (/^[0-9a-f]{64}$/.test(digest) && !collection.has(digest))
            collection.set(digest, {
              order: collection.size,
              name: str(item.display_name),
              overview: str(item.overview_sha256),
              version: str(item.roboassets_version),
              previous: str(doc(item.previous).scan_sha256),
            });
        }
        // Preserve the fit that generated a dataset without putting it in the current release.
        for (const item of products) {
          const prior = doc(item.previous);
          const digest = str(prior.scan_sha256);
          if (/^[0-9a-f]{64}$/.test(digest) && !collection.has(digest))
            collection.set(digest, {
              name: str(item.display_name) + " · earlier fit",
              overview: str(prior.overview_sha256),
              version: str(prior.roboassets_version),
            });
        }
        if (collection.size) collections.set(root, collection);
      } catch {
        catalog.warnings.push(
          "Could not read the product list in " + basename(root) + ".",
        );
      }
    }
    walk(root, root, 0);
  }
  if (
    config.examples !== false &&
    Object.keys(demos).length &&
    ![...batches.values()].some((b) => b.scans.length || b.progress.schema)
  ) {
    const docs = resolve(cwd, "../docs");
    const path = join(docs, "uco3d.json");
    const benchmarks = rows(manifest(docs, path).runs).map(doc);
    catalog.benchmarks = benchmarks.map((b) => ({
      mode: asMode(b.mode),
      scores: Object.fromEntries(
        rows(b.rows)
          .map(doc)
          .map((r) => [
            str(r.category),
            rows(r.targets).map((t) => num(doc(t).iou) ?? 0),
          ]),
      ),
    }));
    for (const mode of ["rgb", "refined"] as const) {
      const scores = benchmarks.find((s) => s.mode === mode);
      if (!scores || (mode === "refined" && !Object.keys(revised).length))
        continue;
      const demo: Batch = {
        mode,
        run: "published-" + mode,
        updated: 0,
        progress: {},
        score: scores,
        report: store.files(docs, path),
        scans: [],
      };
      for (const [key, initial] of Object.entries(demos)) {
        if (!/^[\w-]+$/.test(key)) continue;
        const changed = mode === "refined" && Object.hasOwn(revised, key);
        const model = join(
          samples,
          changed ? "refined" : "models",
          key + ".glb.gz",
        );
        if (isFile(model))
          demo.scans.push({
            key,
            root: samples,
            dir: samples,
            model: store.files(samples, model),
            time: 0,
            preview: true,
            size: statSync(model).size,
            report: doc(doc(changed ? revised[key] : initial).report),
          });
      }
      batches.set(demo.run, demo);
    }
  }
  const preferred = new Map<string, Entry>();
  const released = new Map<string, Scan>();
  const revisions = new Map<Scan, string>();
  for (const batch of batches.values()) {
    for (const entry of batch.scans) {
      const digest = manifestDigests.get(entry.report);
      if (!digest || !collections.get(entry.root)?.has(digest)) continue;
      const previous = preferred.get(digest);
      if (
        !previous ||
        (entry.orbit && !previous.orbit) ||
        (!!entry.orbit === !!previous.orbit && entry.time > previous.time)
      )
        preferred.set(digest, entry);
    }
  }
  for (const batch of batches.values()) {
    if (!batch.scans.length && !batch.progress.schema && !batch.score.mode)
      continue;
    const run = sourceSummary(batch, now, batch.run.startsWith("published-"));
    catalog.runs.push(run);
    const results = new Map(
      rows(batch.score.rows)
        .map(doc)
        .map((r) => [str(r.category), r]),
    );
    for (const entry of batch.scans) {
      const { root, dir, key, report } = entry;
      const ref = entry.orbit ?? results.get(key) ?? {};
      const fusion = doc(report.fusion);
      const twin = doc(fusion.twin);
      const product = productName(twin);
      const digest = manifestDigests.get(report);
      const listed =
        product && digest && preferred.get(digest) === entry
          ? collections.get(root)?.get(digest)
          : undefined;
      const overview = join(dir, "overview.png");
      const sequence = str(ref.sequence);
      const changed = run.mode === "refined" && Object.hasOwn(revised, key);
      const demo = changed
        ? { ...doc(demos[key]), ...doc(revised[key]) }
        : doc(demos[key]);
      const previewRoot = join(samples, changed ? "refined" : "models");
      const known = !!sequence && sequence === demo.sequence;
      const matches =
        known &&
        (entry.preview ||
          str(doc(report.sha256)["model.glb"]) === demo.model_sha256);
      const file = (name: string) =>
        isFile(name) ? store.files(cwd, name) : undefined;
      const poster =
        matches && (run.mode === "rgb" || run.mode === "refined")
          ? file(join(previewRoot, key + ".webp"))
          : undefined;
      const info = doc(report.preview);
      const previewHash = str(info.preview_sha256);
      const sourceHash = str(info.source_sha256);
      const signed = (hash: string) => /^[a-f0-9]{64}$/.test(hash);
      const thumb =
        !entry.preview && isFile(join(dir, "preview.webp"))
          ? store.files(
              root,
              join(dir, "preview.webp"),
              previewHash || undefined,
            )
          : poster;
      // Never discover an input photo by its filename alone.
      const inputIndex = num(info.input);
      const sourcePath = join(dir, "source.webp");
      const paired =
        !entry.preview &&
        thumb &&
        signed(previewHash) &&
        signed(sourceHash) &&
        inputIndex !== null &&
        inputIndex >= 0 &&
        Number.isSafeInteger(inputIndex) &&
        isFile(join(dir, "preview.webp")) &&
        isFile(sourcePath);
      const original = paired
        ? store.files(root, sourcePath, sourceHash)
        : known
          ? file(join(samples, "models", key + "-source.webp"))
          : undefined;
      const frame = productFrames(fusion) ? num(info.frame) : null;
      const overlap = num(info.input_iou);
      const input = paired
        ? {
            index: inputIndex,
            frame:
              frame !== null && frame >= 0 && Number.isSafeInteger(frame)
                ? frame
                : undefined,
            iou:
              overlap !== null && overlap >= 0 && overlap <= 1 ? overlap : null,
          }
        : undefined;
      const hash = entry.preview
        ? str(demo.model_sha256)
        : str(doc(report.sha256)["model.glb"]);
      const reviewed =
        !!entry.orbit ||
        (/^[0-9a-f]{64}$/.test(hash) &&
          ref.review_sha256 === hash &&
          rows(ref.targets).length === 4);
      const strip = (name: string) => {
        const path = join(batch.run, ".robovision", key, name + ".webp");
        if (reviewed && !entry.preview && isFile(path))
          return store.files(
            root,
            path,
            entry.orbit
              ? str(doc(entry.orbit.sha256)[name + ".webp"])
              : undefined,
          );
        if (entry.orbit) return;
        return matches
          ? file(join(previewRoot, key + "-" + name + ".webp"))
          : undefined;
      };
      const tiles = strip("checks");
      const colors = reviewed ? strip("colors") : undefined;
      const targets = rows(ref.targets)
        .map(doc)
        .filter((t) => num(t.iou) !== null)
        .map((t, i) => ({
          frame: num(t.frame) ?? 0,
          iou: num(t.iou) ?? 0,
          colors,
          error: reviewed ? num(t.rgb_mae) : undefined,
          pixels: reviewed ? (num(t.overlap_pixels) ?? undefined) : undefined,
          overlay: tiles,
          tile: tiles || colors ? i : undefined,
          tiles: entry.orbit ? rows(ref.targets).length : undefined,
        }));
      const video = entry.preview ? undefined : videos.get(sequence);
      const url = video ? store.files(video.root, video.path) : undefined;
      const recognition = readRecognition(fusion);
      const label =
        product && fusion.object_label === "product"
          ? ""
          : str(fusion.object_label).trim();
      const labelSource: LabelSource | undefined =
        recognition?.source ??
        (label && (!sequence || product) ? "supplied" : undefined);
      const name =
        sequence && !product ? objectName(key, label) : pretty(label || key);
      const labelCategory = category(label.toLowerCase().replaceAll(" ", "_"));
      const item: Scan = {
        id: id(batch.run + "/" + key),
        key,
        run: run.id,
        name: listed?.name || name,
        productOrder: listed?.order,
        assetVersion: listed?.version || undefined,
        overview:
          listed && /^[a-f0-9]{64}$/.test(listed.overview) && isFile(overview)
            ? store.files(root, overview, listed.overview)
            : undefined,
        category:
          sequence || labelCategory === "Other" ? category(key) : labelCategory,
        labelSource,
        product,
        suggestions: product
          ? [
              str(twin.reference),
              str(doc(twin.detection).prompt),
              name,
              product,
            ].filter(Boolean)
          : recognition?.candidates.map((x) => x.label),
        sequence,
        views: num(report.views) ?? 0,
        faces: num(report.triangles) ?? 0,
        size: triple(report.size_m),
        coverage:
          doc(report.texture).method === "native_parts"
            ? null
            : num(report.projected_area_fraction),
        source: str(fusion.scale_source, "unknown"),
        median: median(targets.map((t) => t.iou)),
        targets,
        cloud: num(ref.cloud_within_5pct),
        surface: num(ref.surface_within_5pct),
        rotation:
          num(ref.median_rotation_error_deg) ??
          num(ref.median_camera_error_deg),
        updated: entry.time,
        bytes: entry.size,
        thumb,
        original,
        input,
        video: url,
        playback:
          url && process.env.ROBOVISION_FFMPEG
            ? url.replace("/media/", "/play/")
            : undefined,
        model: entry.model,
        native: entry.ggg,
        json: entry.json,
        preview: !!entry.preview,
        fps: entry.orbit
          ? (num(ref.fps) ?? undefined)
          : known
            ? (num(demo.fps) ?? undefined)
            : undefined,
      };
      catalog.scans.push(item);
      if (listed && digest) released.set(digest, item);
      if (listed?.previous) revisions.set(item, listed.previous);
      // A fitted variant can share a label with a different training asset.
      const linked = listed && digest ? episodesByScan.get(digest) : undefined;
      if (linked) {
        item.episodeCount = linked.length;
        for (const ep of linked) ep.scanId = item.id;
      }
      const proxy = str(doc(report.sha256)["model.ggg"]);
      if (
        reviewed &&
        /^[0-9a-f]{64}$/.test(proxy) &&
        rows(fusion.camera_from_first).length &&
        (!run.patches || doc(report.texture).selection === "patches")
      ) {
        cameras.set(
          item.id,
          id(
            JSON.stringify([
              proxy,
              fusion.intrinsics,
              fusion.camera_from_first,
              fusion.first_camera_from_asset,
              doc(fusion.sweep).retained,
            ]),
          ),
        );
      }
      details.set(item.id, () =>
        scanDetails(
          report,
          entry.ggg
            ? boxes(
                root,
                join(dir, "model.ggg"),
                str(doc(report.sha256)["model.ggg"]),
              )
            : shapes(demo.boxes),
          entry.preview ? ref.refinement : undefined,
        ),
      );
    }
  }
  catalog.matches.sort((a, b) => b.updated - a.updated);
  for (const report of catalog.matches)
    for (const pair of report.pairs)
      pair.scanId = released.get(pair.scanHash)?.id;
  for (const [scan, digest] of revisions) {
    const earlier = released.get(digest);
    if (earlier && earlier !== scan && earlier.productOrder === undefined)
      scan.previousId = earlier.id;
  }
  catalog.runs.sort(
    (a, b) =>
      liveModeOrder[a.mode] - liveModeOrder[b.mode] ||
      Number(a.flatBase) - Number(b.flatBase) ||
      Number(a.patches) - Number(b.patches) ||
      b.updated - a.updated,
  );
  if (
    config.examples !== false &&
    !catalog.episodes.length &&
    isFile(join(samples, "episode", "commands.json.gz"))
  )
    exampleEpisode(store, samples);
  if (
    config.examples !== false &&
    !catalog.scenes.length &&
    existsSync(join(samples, "scenes"))
  ) {
    for (const key of directoryNames(join(samples, "scenes")))
      exampleScene(store, samples, key);
  }
  const exampleControls = join(samples, "controls");
  if (
    config.examples !== false &&
    !catalog.discoveries.length &&
    isFile(join(exampleControls, "discovery.json"))
  ) {
    const demo = lookup(samples, exampleControls, "discovery.json");
    addDiscovery(
      store,
      samples,
      exampleControls,
      demo,
      manifestDigests.get(demo),
      true,
    );
  }
  catalog.discoveries.sort((a, b) => b.updated - a.updated);
  catalog.episodes.sort(
    (a, b) => ordered(a.source, b.source) || a.index - b.index,
  );
  for (const scene of catalog.scenes) {
    if (scene.kitchen && surfaces.has(scene.recording))
      scene.surfaces = surfaces.get(scene.recording);
  }
  catalog.scenes.sort(
    (a, b) => ordered(a.name, b.name) || ordered(a.mode, b.mode),
  );
  linkRefinements(catalog, cameras);
  catalog.revision = id(JSON.stringify(catalog));
  return { catalog, media, details };
}

let snapshot: Snapshot | undefined;
let built = 0;
export function current(force = false) {
  if (!snapshot || force || Date.now() - built > 5000) {
    snapshot = buildSnapshot();
    built = Date.now();
  }
  return snapshot;
}

function shapes(input: unknown): Box[] {
  return rows(input)
    .map(doc)
    .map((b) => ({
      size: triple(b.size),
      center: triple(b.center),
      color: triple(b.color),
    }));
}

// These small, display-only examples do not masquerade as native scene or episode archives.
function exampleScene(store: Store, root: string, key: string) {
  const base = join(root, "scenes", key);
  const data = manifest(root, join(base, "scene.json.gz"));
  const validation = doc(data.validation);
  const objects = rows(data.objects)
    .map(doc)
    .map((o, i): SceneObject => ({
      name: str(o.name),
      label: str(o.label),
      role: str(o.role),
      position: triple(o.translation_m),
      yaw: num(o.yaw_rad) ?? 0,
      size: triple(o.size_m),
      boxes: shapes(o.boxes),
      color: [127, 138, 147],
      model: store.files(root, join(base, i + ".glb.gz")),
    }));
  const frames = rows(data.frames)
    .map(doc)
    .map((f, i) => ({
      image: store.files(root, join(base, i + ".webp")),
      frame: num(f.frame) ?? i,
      time: num(f.time_s) ?? 0,
      objects: Object.fromEntries(
        Object.entries(doc(f.objects)).map(([name, value]) => [
          name,
          { label: str(doc(value).label), box: numbers(doc(value).box_xyxy) },
        ]),
      ),
    }));
  const scene: Scene = {
    id: id("sample-scene" + key),
    recording: id("sample-recording" + key),
    name: "Scene " + key,
    mode: "Depth",
    ok: validation.ok === true,
    issues: rows(validation.issues)
      .map(doc)
      .map((issue) => pretty(str(issue.kind)) + " · " + str(issue.object)),
    frames: frames.length,
    objects: objects.length,
    thumb: frames[0]?.image,
    example: true,
    updated: 0,
  };
  store.catalog.scenes.push(scene);
  store.details.set(scene.id, () => ({
    frames,
    objects,
    relations: relationNames(data),
    scale: str(data.scale),
  }));
}

function relationNames(document: Doc) {
  return rows(document.relations)
    .map(doc)
    .map((r) =>
      [str(r.subject), str(r.relation, str(r.kind)), str(r.object)]
        .filter(Boolean)
        .join(" "),
    )
    .filter(Boolean);
}

function exampleEpisode(store: Store, root: string) {
  const base = join(root, "episode");
  const data = manifest(root, join(base, "commands.json.gz"));
  const times = numbers(data.times),
    seconds = times.at(-1) ?? 0;
  const controls = doc(data.controls);
  const actionNames = strings(controls.action_names),
    stateNames = strings(controls.state_names);
  const fps = (times.length - 1) / seconds;
  const meta: Episode = {
    id: id("sample-drawer"),
    index: 0,
    name: "Drawer transfer",
    source: "simulation",
    instruction: str(data.instruction),
    stepCount: times.length,
    seconds,
    fps,
    cameras: 1,
    width: stateNames.length,
    controls: actionNames.length,
    example: true,
    thumb: store.files(root, join(base, "drawer.webp")),
  };
  const streams = [
    {
      name: "Gantry",
      url: store.files(root, join(base, "drawer.webm")),
      start: 0,
      stop: times.length / fps,
    },
  ];
  store.catalog.episodes.push(meta);
  store.details.set(meta.id, () => ({
    times,
    commandsPerStep: num(controls.commands_per_step) ?? 1,
    streams,
    states: matrix(data.states),
    actions: matrix(data.actions),
    stateNames,
    actionNames,
    controller: str(controls.controller),
  }));
}

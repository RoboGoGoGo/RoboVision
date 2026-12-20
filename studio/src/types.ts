export type Triple = [number, number, number];
export type Matrix = number[][];
export type Mode = "rgb" | "refined" | "calibrated" | "masks" | "local";
type RunState =
  "complete" | "running" | "failed" | "interrupted" | "partial" | "available";
export type Target = {
  frame: number;
  iou: number;
  overlay?: string;
  colors?: string;
  error?: number | null;
  pixels?: number;
  baseline?: { colors: string; error: number };
  tile?: number;
  tiles?: number;
};
export type LabelSource = "predicted" | "supplied" | "unknown";
export const labelStatus: Record<LabelSource, string> = {
  predicted: "Predicted name",
  supplied: "Supplied name",
  unknown: "Review name",
};
export type LabelScore = { label: string; cosine: number };
export type Scan = {
  id: string;
  run: string;
  key: string;
  name: string;
  category: string;
  labelSource?: LabelSource;
  suggestions?: string[];
  product?: string;
  productOrder?: number;
  assetVersion?: string;
  previousId?: string;
  episodeCount?: number;
  overview?: string;
  sequence?: string;
  views: number;
  faces: number;
  size: Triple;
  coverage: number | null;
  source: string;
  median: number | null;
  targets: Target[];
  cloud: number | null;
  surface: number | null;
  rgbId?: string;
  change?: number;
  rotation: number | null;
  updated: number;
  bytes: number;
  thumb?: string;
  original?: string;
  input?: { index: number; frame?: number; iou: number | null };
  video?: string;
  playback?: string;
  model: string;
  native?: string;
  json?: string;
  preview: boolean;
  fps?: number;
};
export type Run = {
  id: string;
  name: string;
  mode: Mode;
  flatBase: boolean;
  patches: boolean;
  state: RunState;
  example: boolean;
  expected: number | null;
  completed: number;
  failed: string[];
  active?: string;
  updated: number;
  started?: number;
  bytes: number;
  scores?: string;
  evaluated: number | null;
  testScores: number[];
};
export type Radial = { foot: number; sides: number; sections: Triple[] };
export type Box = {
  center: Triple;
  size: Triple;
  color: Triple;
  radial?: Radial;
};

export function collisionLabel(parts: Box[]) {
  const profiles = parts.filter((part) => part.radial);
  const boxes = parts.length - profiles.length;
  const first = profiles[0]?.radial;
  if (first && parts.length === 1)
    return first.sections.length === 1
      ? `Cylinder · ${first.sides} sides`
      : `${first.sections.length} sections · ${first.sides} sides`;
  return [
    boxes ? `${boxes} ${boxes === 1 ? "box" : "boxes"}` : "",
    profiles.length
      ? `${profiles.length} radial ${profiles.length === 1 ? "solid" : "solids"}`
      : "",
  ]
    .filter(Boolean)
    .join(" · ");
}
export type ScanDetails = {
  mass: number | null;
  massSource: string;
  friction: number | null;
  finish: string;
  cameras: Matrix[];
  first?: Matrix;
  retained: number[];
  samples: number[];
  agreement: number[];
  recovered: boolean;
  reportDigest?: string;
  product?: {
    reference: string;
    palette: string;
    pose: string;
    heading: string;
    prompt: string;
    warnings: string[];
    preserved: string[];
    overlap: number | null;
    sourceOverlap: number | null;
    original: number | null;
    parallax: number | null;
    stopper: number | null;
    candidates: {
      reference: string;
      profile: number | null;
      color: number | null;
      projection: number | null;
      score: number | null;
      compatible?: boolean;
    }[];
  };
  recognition?: {
    source: LabelSource;
    model: string;
    count: number | null;
    decision: string;
    margin: number | null;
    agreement: number | null;
    candidates: LabelScore[];
    alternative?: LabelScore;
    votes: (LabelScore & { index: number })[];
  };
  texture?: {
    selection: string;
    before: number | null;
    after: number | null;
    measured: number | null;
    changed: number | null;
    fallback: string;
  };
  base?: {
    applied: boolean;
    height: number | null;
    loss: number | null;
    reason: string;
  };
  refinement?: {
    accepted: boolean;
    windows: boolean;
    reason: string;
    tracks: number | null;
    before: number | null;
    after: number | null;
    inliers: number | null;
    views: number | null;
    focal: number | null;
  };
  boxes: Box[];
  resolution: number | null;
  method: string;
  scaleSamples: number[];
};
export type SourceCamera = {
  up: Triple;
  height: number;
  focal: number;
  width: number;
  heightPx: number;
  floor?: Triple | null;
};
type PhotoSurface = {
  model: string;
  depth: string;
  triangles: number;
  camera: SourceCamera;
};
export type Scene = {
  layers?: {
    model: string;
    background: string;
    transform: Matrix;
    steps: number;
    omitted: number;
  };
  room?: { triangles: number; views: number; cell: number; model: string };
  surfaces?: PhotoSurface[];
  kitchen?: {
    projection?: string;
    seconds?: number;
    detections: number;
    placed: number;
    catalog: number;
    steps: number;
  };
  id: string;
  recording: string;
  name: string;
  mode: string;
  ok: boolean | null;
  issues: string[];
  objects: number;
  frames: number;
  thumb?: string;
  json?: string;
  updated: number;
  example: boolean;
};
export type SceneObject = {
  projectionIoU?: number;
  geometry?: string;
  design?: string;
  score?: number;
  warnings?: string[];
  support?: string;
  name: string;
  label: string;
  role: string;
  position: Triple;
  yaw: number;
  model?: string;
  native?: string;
  boxes: Box[];
  size?: Triple;
  color: Triple;
};
type FrameObject = { label: string; box: number[]; mask?: string };
export type SceneFrame = {
  image: string;
  frame: number;
  time: number;
  objects: Record<string, FrameObject>;
};
export type SceneDetails = {
  review?: {
    model: string;
    noFit: number;
    edits: {
      name: string;
      label: string;
      status: string;
      before?: number;
      after?: number;
    }[];
  };
  camera?: SourceCamera;
  skipped?: { name: string; label: string; reason: string; target: string }[];
  objects: SceneObject[];
  frames: SceneFrame[];
  relations: string[];
  scale: string;
};
export type Episode = {
  id: string;
  scanId?: string;
  name: string;
  source: string;
  index: number;
  instruction: string;
  stepCount: number;
  seconds: number;
  fps: number;
  cameras: number;
  width: number;
  controls: number;
  thumb?: string;
  example: boolean;
  json?: string;
};
export type EpisodeDetails = {
  stateNames: string[];
  actionNames: string[];
  states: number[][];
  actions: number[][];
  images?: string[];
  times?: number[];
  commandsPerStep: number;
  controller?: string;
  streams: {
    name: string;
    url: string;
    start: number;
    stop: number;
    sheet?: string;
  }[];
};
type Baseline = { mode: Mode; scores: Record<string, number[]> };
export const matchModes = [
  "clip_size",
  "clip",
  "track",
  "visual_size",
  "visual",
] as const;
export type MatchMode = (typeof matchModes)[number];
export type MatchPair = {
  key: string;
  scanHash: string;
  scanId?: string;
  source: string;
  projection: string;
  choices: Partial<Record<MatchMode, string[]>>;
  candidate: string;
  expected: string[];
  size?: Triple;
  overlap: number;
  steps: number;
  stable: boolean;
};
type MatchDesign = {
  name: string;
  family: string;
  size: Triple;
  thumb: string;
  model: string;
  native: string;
};
export type MatchReport = {
  id: string;
  name: string;
  updated: number;
  designs: number;
  families: number;
  pairs: MatchPair[];
  assets: Record<string, MatchDesign>;
};
export type Catalog = {
  matches: MatchReport[];
  benchmarks: Baseline[];
  runs: Run[];
  scans: Scan[];
  scenes: Scene[];
  episodes: Episode[];
  discoveries: Discovery[];
  warnings: string[];
  revision: string;
};
export const modeNames: Record<Mode, string> = {
  rgb: "RGB video",
  refined: "Refined RGB",
  calibrated: "Calibrated video",
  masks: "Reference masks",
  local: "Local scans",
};
export function median(values: number[]) {
  if (!values.length) return null;
  const a = [...values].sort((x, y) => x - y);
  const i = Math.floor(a.length / 2);
  return a.length % 2 ? a[i] : (a[i] + a[i - 1]) / 2;
}
export function quality(score: number | null) {
  if (score === null) return "Unscored";
  return score >= 0.75 ? "Strong" : score >= 0.5 ? "Fair" : "Needs review";
}
export const grades = ["Strong", "Fair", "Needs review", "Unscored"] as const;
export function changeLabel(points: number) {
  return points === 0
    ? "Unchanged"
    : (points > 0 ? "+" : "−") + Math.abs(points).toFixed(1) + " pp";
}
export function percent(score: number | null, digits = 0) {
  return score === null ? "—" : (score * 100).toFixed(digits) + "%";
}
export function bytes(size: number) {
  if (size < 1024) return size + " B";
  const k = Math.min(Math.floor(Math.log(size) / Math.log(1024)), 4);
  return (
    (size / 1024 ** k).toFixed(1) + " " + ["B", "KiB", "MiB", "GiB", "TiB"][k]
  );
}
export function duration(t: number) {
  if (!Number.isFinite(t) || t < 0) return "0:00";
  return Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
}
export function pretty(name: string) {
  return name
    .replace(/[_-]+/g, " ")
    .trim()
    .replace(/^./, (s) => s.toUpperCase());
}
const names: Record<string, string> = {
  mouse_computer_equipment: "Computer mouse",
  cap_headwear: "Baseball cap",
  ball: "Basketball",
  speaker_stero_equipment: "Speaker",
  orange_fruit: "Orange",
  fireplug: "Fire hydrant",
  bait: "Fishing lure",
  truck: "Toy truck",
  motor_vehicle: "Toy vehicle",
  motor: "Electric motor",
  cooker: "Pressure cooker",
  bass_horn: "Horn",
  helicopter: "Toy helicopter",
  "first-aid_kit": "First aid kit",
  shopping_cart: "Shopping basket",
};
export function objectName(key: string, label: string) {
  return names[key] ?? pretty(label || key);
}
const families: Record<string, string[]> = {
  "Tools & hardware": [
    "flashlight",
    "motor",
    "scraper",
    "fire_extinguisher",
    "fireplug",
    "funnel",
    "matchbox",
    "sharpener",
  ],
  "Kitchen & dining": [
    "wineglass",
    "water_bottle",
    "pot",
    "cooker",
    "fruit_juice",
    "ashtray",
  ],
  "Home & office": [
    "chair",
    "sculpture",
    "flowerpot",
    "book",
    "hand_towel",
    "pillow",
    "dustpan",
    "vase",
    "shopping_cart",
    "thread",
    "pinecone",
  ],
  Electronics: [
    "speaker_stero_equipment",
    "battery",
    "mouse_computer_equipment",
    "telephone",
    "binoculars",
  ],
  "Food & grocery": ["bagel", "muffin", "sour_cream", "onion", "orange_fruit"],
  "Sports & play": [
    "ball",
    "helicopter",
    "motor_vehicle",
    "truck",
    "teddy_bear",
    "bait",
    "bass_horn",
  ],
  "Personal items": [
    "aerosol_can",
    "pacifier",
    "handbag",
    "perfume",
    "first-aid_kit",
    "cap_headwear",
    "shirt",
    "shoe",
    "soap",
    "dog_collar",
  ],
};
export function category(key: string) {
  return (
    Object.keys(families).find((k) => families[k].includes(key)) ?? "Other"
  );
}
const priorities = [
  "flashlight",
  "chair",
  "truck",
  "ball",
  "fire_extinguisher",
  "pillow",
  "water_bottle",
  "vase",
  "teddy_bear",
  "soap",
  "helicopter",
  "sharpener",
  "pot",
  "telephone",
  "shirt",
  "funnel",
];
export function featured(key: string) {
  const i = priorities.indexOf(key);
  return i < 0 ? priorities.length : i;
}

export function episodeSelection(
  data: Pick<Catalog, "scans" | "episodes">,
  query: Record<string, string>,
) {
  const sources = Array.from(new Set(data.episodes.map((e) => e.source)));
  const episode = data.episodes.find((e) => e.id === query.episode);
  const source =
    episode?.source ??
    query.dataset ??
    data.episodes.find(
      (e) => e.scanId && (!query.asset || e.scanId === query.asset),
    )?.source ??
    sources[0];
  const dataset = data.episodes.filter((e) => e.source === source);
  const ids = new Set(dataset.map((e) => e.scanId));
  const assets = new Map(
    data.scans
      .filter((s) => ids.has(s.id))
      .sort((a, b) => a.name.localeCompare(b.name))
      .map((s) => [s.id, s.name]),
  );
  const term = (query.q ?? "").toLowerCase().trim();
  const items = dataset.filter(
    (e) =>
      (!query.asset || e.scanId === query.asset) &&
      (!query.filter ||
        query.filter === "all" ||
        !!e.instruction.trim() === (query.filter === "present")) &&
      [e.name, e.instruction, e.scanId && assets.get(e.scanId)]
        .join(" ")
        .toLowerCase()
        .includes(term),
  );
  return { sources, source, assets, dataset, items, episode };
}

/** Keep explicit run links and saved scans independent of the Library landing view. */
export function librarySelection(
  data: Pick<Catalog, "scans" | "runs">,
  requested?: string,
  saved = false,
) {
  const fits = data.scans.filter((s) => s.product);
  const current = fits.filter((s) => s.productOrder !== undefined);
  const groups: { id: string; name: string; scans: Scan[] }[] = [];
  if (current.length)
    groups.push({ id: "products", name: "Current products", scans: current });
  if (fits.length > current.length)
    groups.push({
      id: current.length ? "fits" : "products",
      name: current.length ? "All product fits" : "Fitted products",
      scans: fits,
    });
  const run = data.runs.find((r) => r.id === requested);
  const group =
    groups.find((g) => g.id === requested) ??
    (!saved && !run ? groups[0] : undefined);
  const selected = run ?? (!group && !saved ? data.runs[0] : undefined);
  return {
    groups,
    selected,
    group,
    scans:
      group?.scans ??
      (selected ? data.scans.filter((s) => s.run === selected.id) : data.scans),
  };
}

export type Discovery = {
  id: string;
  name: string;
  folder: string;
  example: boolean;
  updated: number;
  face: string;
  frames: number;
  status: "review" | "no_controls";
  mechanisms: number;
  outputs: number;
  evidence: string;
  validation: boolean;
  json: string;
  plan?: string;
  native?: string;
  preview?: string;
  textured: boolean;
};
export type JointTrack = {
  name: string;
  kind: string;
  unit: "m" | "rad";
  travel: number;
  estimator: string;
  axis: Triple;
  pivot: Triple | null;
  handle: Triple;
  positions: (number | null)[];
  coverage: number;
  iou: number;
  residual: number;
  stops: boolean;
  current: number[];
};
export type Indicator = {
  name: string;
  initial: Triple;
  active: Triple;
  levels: number[];
  inputs: string[];
  kind: "level" | "toggle" | "set_reset" | "proportional";
  high: number;
  low: number;
  exponent: number;
  lag: number;
  fit: number;
  check: number;
};
export type FixturePart = Box & {
  name: string;
  link: string;
  visible: boolean;
  collision: boolean;
  roundAxis: string;
};
export type DiscoveryDetails = {
  times: number[];
  originalFrames: number[];
  controls: JointTrack[];
  parts: FixturePart[];
  outputs: Indicator[];
  events: { joint: string; start: number; end: number; direction: string }[];
  rejected: { reason: string; cells: number }[];
  split: number | null;
  timing: "recorded" | "playback";
  behavior: string;
  rgb:
    | { kind: "opening"; poses: number; automatic: boolean }
    | { kind: "rotary"; capDepth: number | null; supplied: boolean }
    | null;
  responses: string;
  trialCounts: Record<string, number[]>;
  idle: number[];
};

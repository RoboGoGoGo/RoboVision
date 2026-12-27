import { evidence, reviewLimit, type Evidence } from "./video-review.ts";
import { unzipSync, zipSync } from "fflate";

type Vector = [number, number, number];
export type ScanBox = {
  center: Vector;
  rotation: [Vector, Vector, Vector];
  half: Vector;
};
export type ViewSuggestion = {
  reference: number;
  position: Vector;
  elevation: number;
  turn: number;
  visible: number;
  markers: Vector[];
  focus: "top" | "sides" | "base" | "landing";
};
type ViewReport = { samples: number; missing: number } & (
  ViewSuggestion | { position?: undefined }
);
export type ScanObject = {
  next_view?: ViewReport;
  contact?: {
    faces: number;
    support: number | null;
    gap_m?: number;
    transfer_angles?: number[];
    footprint_extension_m?: number;
  };
  id: number;
  track: string;
  label: string;
  views: number;
  box: ScanBox;
};
export type ScanManifest = {
  placements?: number[][];
  schema: string;
  frame: string;
  units: string;
  scale_source: "estimated" | "anchor";
  input_frames: number[];
  gaussians: number;
  triangles: number;
  objects: ScanObject[];
  support: ScanBox | null;
  supports?: ScanBox[];
  sha256: Record<string, string>;
};
export type Scan = {
  review?: Evidence;
  doc: ScanManifest;
  glb: Blob;
  ply: Blob;
  archive: Blob;
  faces: Uint8Array;
  splats: Uint8Array;
};
const limits = new Map([
  ["scene.json", 65536],
  ["scene.ply", 84 * 1024 * 1024],
  ["room.glb", 128 * 1024 * 1024],
  ["faces.u8", 2000000],
  ["splats.u8", 1500000],
]);
function vector(v: number[]) {
  return (
    Array.isArray(v) &&
    v.length === 3 &&
    v.every((x) => Number.isFinite(x) && Math.abs(x) < 1e4)
  );
}
function validReport(r: ViewReport, frames: number) {
  if (
    !r ||
    ![125, 197].includes(r.samples) ||
    !Number.isInteger(r.missing) ||
    r.missing < 0 ||
    r.missing > r.samples
  )
    return false;
  if (r.position === undefined)
    return Object.keys(r).every(
      (key) => key === "samples" || key === "missing",
    );
  return (
    vector(r.position) &&
    ["top", "sides", "base", "landing"].includes(r.focus) &&
    Number.isInteger(r.reference) &&
    r.reference >= 0 &&
    r.reference < frames &&
    [15, 35, 55].includes(r.elevation) &&
    [-90, -60, -30, 0, 30, 60, 90].includes(r.turn) &&
    Number.isInteger(r.visible) &&
    r.visible >= 4 &&
    r.visible <= r.missing &&
    Array.isArray(r.markers) &&
    r.markers.length === Math.min(12, r.visible) &&
    r.markers.every(vector)
  );
}

function box(b: ScanBox) {
  return (
    b &&
    vector(b.center) &&
    vector(b.half) &&
    b.half.every((x) => x > 0) &&
    Array.isArray(b.rotation) &&
    b.rotation.length === 3 &&
    b.rotation.every(vector) &&
    b.rotation.every((row, i) =>
      b.rotation.every(
        (other, j) =>
          Math.abs(
            row.reduce((sum, v, k) => sum + v * other[k], 0) -
              (i === j ? 1 : 0),
          ) < 1e-8,
      ),
    )
  );
}

export async function openScan(archive: Blob): Promise<Scan> {
  const invalid = new Error("Choose an intact RoboVision scene ZIP.");
  if (archive.size > 220 * 1024 * 1024) throw invalid;
  try {
    const seen = new Set<string>();
    const files = unzipSync(new Uint8Array(await archive.arrayBuffer()), {
      filter: ({ name, compression, size, originalSize }) => {
        if (
          (!limits.has(name) && !reviewLimit(name)) ||
          seen.has(name) ||
          compression !== 0 ||
          size !== originalSize ||
          size > (limits.get(name) ?? reviewLimit(name))
        )
          throw invalid;
        seen.add(name);
        return true;
      },
    });
    for (const name of limits.keys()) if (!seen.has(name)) throw invalid;
    const doc: ScanManifest = JSON.parse(
      new TextDecoder().decode(files["scene.json"]),
    );
    if (
      doc.schema !== "robovision/hybrid/1" ||
      doc.frame !== "first_camera_gltf" ||
      doc.units !== "m" ||
      !["estimated", "anchor"].includes(doc.scale_source) ||
      !Array.isArray(doc.input_frames) ||
      doc.input_frames.length < 3 ||
      doc.input_frames.length > 32 ||
      doc.input_frames.some(
        (v, i) =>
          !Number.isInteger(v) ||
          v < 0 ||
          (i > 0 && v <= doc.input_frames[i - 1]),
      ) ||
      !Array.isArray(doc.objects) ||
      doc.objects.length > 24 ||
      doc.objects.some(
        (o, i) =>
          o.id !== i + 1 ||
          typeof o.track !== "string" ||
          !Number.isInteger(o.views) ||
          o.views < 2 ||
          o.views > doc.input_frames.length ||
          typeof o.label !== "string" ||
          o.label.length > 80 ||
          !box(o.box) ||
          (o.next_view !== undefined &&
            !validReport(o.next_view, doc.input_frames.length)),
      ) ||
      (doc.support !== null && !box(doc.support)) ||
      (doc.supports !== undefined &&
        (!doc.support ||
          !Array.isArray(doc.supports) ||
          !doc.supports.length ||
          doc.supports.length > 24 ||
          doc.supports.some((b) => !box(b)))) ||
      doc.objects.some((o) => {
        const c = o.contact;
        if (c === undefined) return doc.supports !== undefined;
        if (!c || !Number.isInteger(c.faces) || c.faces < 24) return true;
        if (
          c.footprint_extension_m !== undefined &&
          (!Number.isFinite(c.footprint_extension_m) ||
            c.footprint_extension_m < 0)
        )
          return true;
        if (
          c.transfer_angles !== undefined &&
          (!Array.isArray(c.transfer_angles) ||
            c.transfer_angles.length > 24 ||
            c.transfer_angles.some(
              (x) => !Number.isInteger(x) || x < 0 || x >= 360 || x % 15 !== 0,
            ))
        )
          return true;
        return (
          c.support !== null &&
          (!doc.supports ||
            !Number.isInteger(c.support) ||
            c.support < 0 ||
            c.support >= doc.supports.length ||
            !Number.isFinite(c.gap_m))
        );
      })
    )
      throw invalid;
    if (
      doc.placements !== undefined &&
      (!Array.isArray(doc.placements) ||
        doc.placements.length !== doc.objects.length ||
        doc.placements.some((m) => !validPlacement(m)))
    )
      throw invalid;
    const faces = files["faces.u8"],
      splats = files["splats.u8"];
    if (
      faces.length !== doc.triangles ||
      splats.length !== doc.gaussians ||
      faces.some((i) => i > doc.objects.length) ||
      splats.some((i) => i > doc.objects.length)
    )
      throw invalid;
    for (const [key, data] of Object.entries(files)) {
      if (key === "scene.json") continue;
      const bytes = await crypto.subtle.digest(
        "SHA-256",
        data as Uint8Array<ArrayBuffer>,
      );
      const hex = Array.from(new Uint8Array(bytes), (b) =>
        b.toString(16).padStart(2, "0"),
      ).join("");
      if (hex !== doc.sha256[key]) throw invalid;
    }
    const file = (name: string) =>
      new Blob([files[name] as Uint8Array<ArrayBuffer>]);
    return {
      doc,
      review: evidence(files, doc.input_frames, seen.size - limits.size),
      archive,
      ply: file("scene.ply"),
      glb: file("room.glb"),
      faces,
      splats,
    };
  } catch {
    throw invalid;
  }
}

// Matrices are column-major rigid deltas from the original glTF pose.
function validPlacement(m: number[]) {
  if (
    !Array.isArray(m) ||
    m.length !== 16 ||
    !m.every(Number.isFinite) ||
    m[3] ||
    m[7] ||
    m[11] ||
    m[15] !== 1
  )
    return false;
  const [a, b, c, , d, e, f, , g, h, i] = m;
  const determinant =
    a * (e * i - f * h) - d * (b * i - c * h) + g * (b * f - c * e);
  return (
    Math.abs(determinant - 1) < 1e-5 &&
    box({
      center: [m[12], m[13], m[14]],
      half: [1, 1, 1],
      rotation: [
        [a, b, c],
        [d, e, f],
        [g, h, i],
      ],
    })
  );
}

export async function editedArchive(
  scan: Scan,
  placements: number[][],
  landmarks: NonNullable<Scan["review"]>["report"]["landmarks"],
) {
  if (
    !scan.review ||
    placements.length !== scan.doc.objects.length ||
    !placements.every(validPlacement)
  )
    throw Error("Invalid placement");
  // The immutable file passed the entry size and compression checks in openScan.
  const files = unzipSync(new Uint8Array(await scan.archive.arrayBuffer()));
  const encode = (value: unknown) =>
    new TextEncoder().encode(JSON.stringify(value));
  const bytes = encode({ ...scan.review.report, landmarks });
  if (bytes.length > reviewLimit("review.json")) throw Error("Too many marks");
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  const digest = Array.from(new Uint8Array(hash), (b) =>
    b.toString(16).padStart(2, "0"),
  ).join("");
  files["review.json"] = bytes;
  files["scene.json"] = encode({
    ...scan.doc,
    placements,
    sha256: { ...scan.doc.sha256, "review.json": digest },
  });
  if (files["scene.json"].length > limits.get("scene.json")!)
    throw Error("Edited scene metadata too large");
  const archive = zipSync(files, { level: 0 });
  if (archive.byteLength > 220 * 1024 * 1024)
    throw Error("Edited scene too large");
  return new Blob([archive as Uint8Array<ArrayBuffer>], {
    type: "application/zip",
  });
}

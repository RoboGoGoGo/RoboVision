import { evidence, reviewLimit, type Evidence } from "./video-review.ts";
import { unzipSync } from "fflate";

type Vector = [number, number, number];
export type ScanBox = {
  center: Vector;
  rotation: [Vector, Vector, Vector];
  half: Vector;
};
export type ScanObject = {
  id: number;
  track: string;
  label: string;
  views: number;
  box: ScanBox;
};
export type ScanManifest = {
  schema: string;
  frame: string;
  units: string;
  scale_source: "estimated" | "anchor";
  input_frames: number[];
  gaussians: number;
  triangles: number;
  objects: ScanObject[];
  support: ScanBox | null;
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
          !box(o.box),
      ) ||
      (doc.support !== null && !box(doc.support))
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

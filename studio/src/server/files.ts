import { createHash } from "node:crypto";
import {
  createReadStream,
  lstatSync,
  readFileSync,
  realpathSync,
  statSync,
} from "node:fs";
import { basename, extname, join, resolve, sep } from "node:path";
import { Readable } from "node:stream";
import { crc32, gunzipSync, inflateSync } from "node:zlib";
import type { Box, Triple, Radial } from "../types.ts";

const MIB = 1024 * 1024;
export const hash = (data: Buffer | string) =>
  createHash("sha256").update(data).digest("hex");
export const id = (s: string) => hash(s).slice(0, 24);
export function within(root: string, path: string) {
  const absolute = resolve(path);
  return absolute === root || absolute.startsWith(root + sep);
}
export function checked(root: string, path: string) {
  if (!within(root, path) || lstatSync(path).isSymbolicLink())
    throw new Error("Invalid local path");
  const file = realpathSync(path);
  if (!within(root, file) || !statSync(file).isFile())
    throw new Error("Not a regular local file");
  return file;
}
export function read(root: string, path: string, maxSize = 16 * MIB) {
  const file = checked(root, path);
  if (statSync(file).size > maxSize) throw new Error("Manifest too large");
  return readFileSync(file);
}
export type Doc = Record<string, unknown>;
export const doc = (value: unknown): Doc =>
  value && typeof value === "object" && !Array.isArray(value)
    ? (value as Doc)
    : {};
export const rows = (value: unknown): unknown[] =>
  Array.isArray(value) ? value : [];
export const num = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) ? value : null;
export const str = (value: unknown, fallback = "") =>
  typeof value === "string" ? value.slice(0, 500) : fallback;
export const triple = (value: unknown, fallback: Triple = [0, 0, 0]): Triple =>
  Array.isArray(value) && value.length === 3 && value.every(Number.isFinite)
    ? (value as Triple)
    : fallback;
export function json(root: string, path: string) {
  const data = read(root, path);
  return doc(
    JSON.parse(
      (path.endsWith(".gz")
        ? gunzipSync(data, { maxOutputLength: 32 * MIB })
        : data
      ).toString(),
    ),
  );
}
export function inlineAsset(
  root: string,
  file: string,
  expected?: string,
): Doc {
  const data = read(root, file, 17 * MIB);
  if (expected && hash(data) !== expected)
    throw new Error("GGG digest mismatch");
  if (
    !data.subarray(0, 4).equals(Buffer.from([71, 71, 71, 1])) ||
    data.length < 10 ||
    data.readUInt32LE(data.length - 4) !== crc32(data.subarray(0, -4))
  )
    throw new Error("Invalid GGG record");
  if (data[4] !== 73 || data[5] !== 1) return {};
  const text = inflateSync(data.subarray(6, -36), {
    maxOutputLength: 16 * MIB,
  }).toString();
  return doc(JSON.parse(text).asset);
}
function profile(value: unknown, r: number, h: number): Radial {
  const data = doc(value);
  const sides = num(data.sides) ?? 12;
  const foot = num(data.foot) ?? 0;
  const levels = rows(data.sections);
  if (
    !Number.isInteger(sides) ||
    sides < 8 ||
    sides > 48 ||
    sides % 4 ||
    foot <= 0 ||
    foot > r + 1e-8 ||
    levels.length < 1 ||
    levels.length > 16
  )
    throw new Error("Invalid radial collider");
  let z = 0;
  const sections = levels.map((level) => {
    const row = triple(level);
    const [top, outer, inner] = row;
    if (
      top <= z ||
      inner < 0 ||
      inner >= outer ||
      outer > r + 1e-8 ||
      (inner === 0) !== (levels.length === 1)
    ) {
      throw new Error("Invalid radial section");
    }
    z = top;
    return row;
  });
  if (Math.abs(z - h) > 1e-8) throw new Error("Radial height mismatch");
  return { foot, sides, sections };
}

export function boxes(root: string, file: string, expected?: string): Box[] {
  const asset = inlineAsset(root, file, expected);
  const attachments = new Set(rows(asset.attachments));
  return rows(asset.parts)
    .map(doc)
    .filter((p) =>
      asset.compound
        ? p.visible !== false
        : p.collision !== false || attachments.has(p.name),
    )
    .slice(0, 2048)
    .map((p): Box => {
      const center = triple(p.center);
      const color = triple(doc(p.finish).rgb, [155, 165, 177]);
      const dims = rows(p.size);
      if (dims.length === 2 && p.collision !== false && asset.radial) {
        const r = num(dims[0]) ?? 0,
          h = num(dims[1]) ?? 0;
        if (!(r > 0 && h > 0 && Number.isFinite(2 * r)))
          throw new Error("Invalid cylinder bounds");
        return {
          center,
          size: [2 * r, 2 * r, h],
          color,
          radial: profile(asset.radial, r, h),
        };
      }
      return { center, size: triple(p.size), color };
    });
}
const mime: Record<string, string> = {
  ".json": "application/json",
  ".webp": "image/webp",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".mp4": "video/mp4",
  ".webm": "video/webm",
  ".ggg": "application/octet-stream",
  ".glb": "model/gltf-binary",
};
export type FileRef = {
  root: string;
  file: string;
  type: string;
  compressed: boolean;
  expected?: string;
};
export function register(
  files: Map<string, FileRef>,
  root: string,
  path: string,
  expected?: string,
) {
  const file = resolve(path);
  const compressed = file.endsWith(".glb.gz");
  const ext = extname(compressed ? file.slice(0, -3) : file);
  if (!within(root, file) || !mime[ext]) throw new Error("Unsupported media");
  const key = id(file) + ext;
  files.set(key, { root, file, type: mime[ext], compressed, expected });
  return "/api/media/" + key;
}

export function byteRange(
  value: string | null,
  size: number,
): [number, number] | null {
  if (!value) return null;
  const m = /^bytes=(\d*)-(\d*)$/.exec(value);
  if (!m || (!m[1] && !m[2])) throw new RangeError();
  const start = m[1] ? Number(m[1]) : Math.max(0, size - Number(m[2]));
  const last = m[1] && m[2] ? Math.min(size - 1, Number(m[2])) : size - 1;
  if (
    !Number.isSafeInteger(start) ||
    !Number.isSafeInteger(last) ||
    start > last ||
    start >= size
  )
    throw new RangeError();
  return [start, last];
}

export function allowed(request: Request) {
  const host = request.headers.get("host") ?? "";
  if (!/^(?:127\.0\.0\.1|localhost|\[::1\])(?::\d+)?$/i.test(host))
    return false;
  const site = request.headers.get("sec-fetch-site");
  const origin = request.headers.get("origin");
  if (site && site !== "same-origin" && site !== "none") return false;
  return !origin || origin === "http://" + host || origin === "https://" + host;
}

const verified = new Map<string, string>();
export function stream(request: Request, ref: FileRef) {
  const path = checked(ref.root, ref.file);
  const info = statSync(path);
  const size = info.size;
  const version = id(path + ":" + info.mtimeMs + ":" + size + ":" + info.ino);
  if (ref.expected && verified.get(ref.expected) !== version) {
    if (hash(read(ref.root, path, 128 * MIB)) !== ref.expected)
      return new Response("File digest mismatch", { status: 409 });
    verified.set(ref.expected, version);
  }
  const headers = new Headers({
    "Content-Type": ref.type,
    "Cache-Control": "private, no-cache",
    "X-Content-Type-Options": "nosniff",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Content-Security-Policy": "default-src 'none'",
    ETag: '"' + version + '"',
  });
  if (!size) return new Response(null, { status: 404 });
  if (
    request.headers.get("if-none-match") === headers.get("ETag") &&
    !request.headers.has("range")
  )
    return new Response(null, { status: 304, headers });
  let range = null;
  if (ref.compressed) {
    // Next can strip a route handler's Content-Encoding. Return an actual GLB
    // so model viewers and file downloads always receive the same bytes.
    const bytes = gunzipSync(read(ref.root, path, 8 * MIB), {
      maxOutputLength: 32 * MIB,
    });
    headers.set("Content-Length", String(bytes.length));
    return new Response(
      request.method === "HEAD" ? null : new Uint8Array(bytes),
      { headers },
    );
  }
  {
    headers.set("Accept-Ranges", "bytes");
    try {
      range = byteRange(request.headers.get("range"), size);
    } catch {
      headers.set("Content-Range", "bytes */" + size);
      return new Response(null, { status: 416, headers });
    }
  }
  const [start, end] = range ?? [0, size - 1];
  if (range)
    headers.set("Content-Range", "bytes " + start + "-" + end + "/" + size);
  headers.set("Content-Length", String(end - start + 1));
  const opts = { status: range ? 206 : 200, headers };
  if (request.method === "HEAD") return new Response(null, opts);
  const source = createReadStream(path, { start, end });
  const stop = () => source.destroy();
  request.signal.addEventListener("abort", stop, { once: true });
  source.once("close", () => request.signal.removeEventListener("abort", stop));
  return new Response(Readable.toWeb(source) as ReadableStream, opts);
}

export function validArtifact(
  root: string,
  base: string,
  name: string,
  ext: "ggg" | "glb",
) {
  if (!/^[a-f0-9]{64}$/.test(name)) throw new Error("Invalid scene asset key");
  return checked(root, join(base, "assets", basename(name) + "." + ext));
}

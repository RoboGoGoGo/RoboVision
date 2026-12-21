// SHARP's binary export has 14 floats per Gaussian and a fixed camera trailer.
const fields =
  "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3";
const layout = [
  ...fields.split(" ").map((name) => "property float " + name),
  "element extrinsic 16",
  "property float extrinsic",
  "element intrinsic 9",
  "property float intrinsic",
  "element image_size 2",
  "property uint image_size",
  "element frame 2",
  "property int frame",
  "element disparity 2",
  "property float disparity",
  "element color_space 1",
  "property uchar color_space",
  "element version 3",
  "property uchar version",
  "end_header",
].join("\n");
export const textureWidth = 4096;
const channel = (dc: number) =>
  Math.round(255 * Math.max(0, Math.min(1, 0.5 + 0.28209479 * dc)));

function cameraPath(lines: string[]) {
  const cameras = lines.filter((line) =>
    line.startsWith("comment robovision_view "),
  );
  if (!cameras.length) return undefined;
  const invalid = new Error("Invalid video camera path.");
  if (cameras.length > 32) throw invalid;
  let last = -1;
  return cameras.map((line) => {
    const values = line.split(" ").slice(2).map(Number);
    const [frame, fx, fy, cx, cy, x, y, z, qx, qy, qz, qw] = values;
    if (
      values.length !== 12 ||
      !values.every((v) => Number.isFinite(v) && Math.abs(v) < 1e6) ||
      !Number.isInteger(frame) ||
      frame <= last ||
      fx <= 0 ||
      fy <= 0 ||
      Math.abs(Math.hypot(qx, qy, qz, qw) - 1) > 0.001
    )
      throw invalid;
    last = frame;
    return { frame, fx, fy, cx, cy, x, y, z, qx, qy, qz, qw };
  });
}

export function decodeSharp(buffer: ArrayBuffer) {
  const prefix = new TextDecoder("latin1").decode(
    new Uint8Array(buffer, 0, Math.min(16384, buffer.byteLength)),
  );
  const offset = prefix.indexOf("end_header\n") + "end_header\n".length;
  const lines = prefix.slice(0, offset).trim().split("\n");
  const path = cameraPath(lines);
  const header = lines.filter((line) => !line.startsWith("comment "));
  const count = Number(header[2]?.match(/^element vertex (\d+)$/)?.[1]);
  const trailer = offset + count * 56;
  if (
    header[0] !== "ply" ||
    header[1] !== "format binary_little_endian 1.0" ||
    header.slice(3).join("\n") !== layout ||
    !Number.isSafeInteger(count) ||
    count < 1 ||
    count > 1500000 ||
    trailer + 128 !== buffer.byteLength
  )
    throw new Error(
      "Choose a binary Gaussian PLY exported by RoboVision or SHARP.",
    );
  const camera = new DataView(buffer, trailer);
  const focal = camera.getFloat32(64, true);
  const width = camera.getUint32(100, true),
    height = camera.getUint32(104, true);
  if (
    !(
      width &&
      height &&
      width <= 32000 &&
      height <= 32000 &&
      focal > 0 &&
      Number.isFinite(focal)
    ) ||
    camera.getUint8(124) !== 0
  )
    throw new Error("Unsupported SHARP camera or color space.");
  const data = new DataView(buffer, offset);
  const positions = new Float32Array(count * 3);
  const pixels = new Float32Array(
    Math.ceil((count * 3) / textureWidth) * textureWidth * 4,
  );
  const depths: number[] = [];
  const invalid = new Error("Invalid Gaussian parameters.");
  for (let i = 0; i < count; i++) {
    const base = i * 56,
      j = i * 12;
    const read = (k: number) => data.getFloat32(base + k * 4, true);
    // OpenCV to Three.js. Flip Y and Z on both the centers and the covariance.
    pixels[j] = positions[i * 3] = read(0);
    pixels[j + 1] = positions[i * 3 + 1] = -read(1);
    pixels[j + 2] = positions[i * 3 + 2] = -read(2);
    if (i % 128 === 0 && read(2) > 0) depths.push(read(2));
    const r = read(3),
      g = read(4),
      b = read(5),
      opacity = read(6);
    if (
      !Number.isFinite(r + g + b + opacity) ||
      Math.max(Math.abs(read(0)), Math.abs(read(1)), Math.abs(read(2))) > 1e6
    )
      throw invalid;
    pixels[j + 3] = channel(r) + 256 * channel(g) + 65536 * channel(b);
    const sx = Math.exp(2 * read(7)),
      sy = Math.exp(2 * read(8)),
      sz = Math.exp(2 * read(9));
    let w = read(10),
      x = read(11),
      y = -read(12),
      z = -read(13);
    const norm = Math.sqrt(w * w + x * x + y * y + z * z);
    if (!(
      norm > 0 &&
      Number.isFinite(norm) &&
      sx + sy + sz < 1e12 &&
      Math.min(sx, sy, sz) > 0
    ))
      throw invalid;
    w /= norm;
    x /= norm;
    y /= norm;
    z /= norm;
    // Store the six unique entries of R diag(sigma^2) R^T.
    const a = 1 - 2 * (y * y + z * z),
      c = 2 * (x * y - z * w),
      d = 2 * (x * z + y * w);
    const e = 2 * (x * y + z * w),
      f = 1 - 2 * (x * x + z * z),
      h = 2 * (y * z - x * w);
    const l = 2 * (x * z - y * w),
      m = 2 * (y * z + x * w),
      n = 1 - 2 * (x * x + y * y);
    pixels[j + 4] = a * a * sx + c * c * sy + d * d * sz;
    pixels[j + 5] = a * e * sx + c * f * sy + d * h * sz;
    pixels[j + 6] = a * l * sx + c * m * sy + d * n * sz;
    pixels[j + 7] = e * e * sx + f * f * sy + h * h * sz;
    pixels[j + 8] = e * l * sx + f * m * sy + h * n * sz;
    pixels[j + 9] = l * l * sx + m * m * sy + n * n * sz;
    pixels[j + 10] = 1 / (1 + Math.exp(-opacity));
    if (!Number.isFinite(pixels[j] + pixels[j + 1] + pixels[j + 2]))
      throw invalid;
  }
  depths.sort((a, b) => a - b);
  const depth = depths[depths.length >> 1];
  if (!depth) throw invalid;
  return {
    pixels,
    positions,
    info: { width, height, focal, depth, count, ...(path ? { path } : {}) },
  };
}

export type SplatInfo = ReturnType<typeof decodeSharp>["info"];
export type Direction = [number, number, number];

// Stable far-to-near counting sort. Translation adds a constant to all depths.
export function depthSorter(positions: Float32Array, labels?: Uint8Array) {
  const size = positions.length / 3;
  const depths = new Float32Array(size),
    histogram = new Uint32Array(65536);
  return ([x, y, z]: Direction, axes?: number[][]) => {
    const order = new Float32Array(size);
    let low = Infinity,
      high = -Infinity;
    for (let i = 0; i < size; i++) {
      const j = i * 3;
      const a = axes && labels ? axes[labels[i]] : null;
      depths[i] = a
        ? a[0] * positions[j] +
          a[1] * positions[j + 1] +
          a[2] * positions[j + 2] +
          a[3]
        : x * positions[j] + y * positions[j + 1] + z * positions[j + 2];
      low = Math.min(low, depths[i]);
      high = Math.max(high, depths[i]);
    }
    const scale = 65535 / (high - low || 1);
    histogram.fill(0);
    for (let i = 0; i < size; i++) {
      const bucket = Math.floor((high - depths[i]) * scale);
      depths[i] = bucket;
      histogram[bucket]++;
    }
    let start = 0;
    for (let i = 0; i < histogram.length; i++) {
      const length = histogram[i];
      histogram[i] = start;
      start += length;
    }
    for (let i = 0; i < size; i++) order[histogram[depths[i]]++] = i;
    return order;
  };
}

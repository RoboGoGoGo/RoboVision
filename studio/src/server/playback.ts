import { spawn } from "node:child_process";
import { basename, isAbsolute } from "node:path";
import { Readable } from "node:stream";
import { checked, type FileRef } from "./files.ts";

// Optional compatibility path for local MP4V recordings. Pipe a preview to
// one viewer at a time per request. The original files are never modified.
let active = 0;
export function playback(request: Request, ref: FileRef) {
  const binary = process.env.ROBOVISION_FFMPEG;
  if (
    !binary ||
    !isAbsolute(binary) ||
    ref.type !== "video/mp4" ||
    basename(ref.file) !== "rgb_video.mp4"
  )
    return new Response(null, { status: 404 });
  const query = new URL(request.url).searchParams;
  const start = Number(query.get("start") ?? 0),
    still = query.get("still") === "1";
  if (!Number.isFinite(start) || start < 0 || start > 3600)
    return new Response(null, { status: 400 });
  if (active >= 3)
    return new Response(null, { status: 429, headers: { "Retry-After": "2" } });
  const file = checked(ref.root, ref.file);
  const common = [
    "-nostdin",
    "-hide_banner",
    "-loglevel",
    "error",
    "-threads",
    "2",
    "-ss",
    start.toFixed(6),
    "-protocol_whitelist",
    "file,pipe",
    "-f",
    "mov",
    "-i",
    file,
    "-map",
    "0:v:0",
    "-an",
    "-sn",
    "-dn",
    "-map_metadata",
    "-1",
    "-threads",
    "2",
  ];
  const encode = still
    ? [
        "-frames:v",
        "1",
        "-vf",
        "scale=960:-2",
        "-c:v",
        "mjpeg",
        "-q:v",
        "3",
        "-f",
        "image2pipe",
      ]
    : [
        "-t",
        "120",
        "-vf",
        "fps=15,scale=768:-2",
        "-c:v",
        "libvpx-vp9",
        "-deadline",
        "realtime",
        "-cpu-used",
        "8",
        "-g",
        "15",
        "-crf",
        "32",
        "-b:v",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-cluster_time_limit",
        "500",
        "-f",
        "webm",
      ];
  const child = spawn(binary, [...common, ...encode, "pipe:1"], {
    stdio: ["ignore", "pipe", "ignore"],
    timeout: 140000,
  });
  active++;
  const stop = () => {
    if (child.exitCode === null && !child.killed) child.kill();
  };
  request.signal.addEventListener("abort", stop, { once: true });
  if (request.signal.aborted) stop();
  child.once("error", () => child.stdout.destroy());
  child.stdout.once("close", stop);
  child.once("close", () => {
    active--;
    request.signal.removeEventListener("abort", stop);
  });
  return new Response(Readable.toWeb(child.stdout) as ReadableStream, {
    headers: {
      "Content-Type": still ? "image/jpeg" : "video/webm",
      "Cache-Control": still ? "private, max-age=60" : "private, no-store",
      "X-Content-Type-Options": "nosniff",
      "Cross-Origin-Resource-Policy": "same-origin",
    },
  });
}

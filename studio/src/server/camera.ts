import { spawn } from "node:child_process";
import { delimiter, resolve } from "node:path";
import { allowed } from "./files.ts";

const limit = 1024 * 1024;
const headers = { "Cache-Control": "private, no-store" };
const error = (status: number, error: string) =>
  Response.json({ error }, { status, headers });
const unavailable = () =>
  error(
    503,
    "Camera worker unavailable. Check the local Python environment and kitchen models.",
  );

const runtime = globalThis as typeof globalThis & {
  roboCamera?: ReturnType<typeof startWorker>;
};

function startWorker() {
  const child = spawn(
    process.env.ROBOVISION_PYTHON || "python3",
    ["-u", "-m", "robovision.camera_worker"],
    {
      cwd: resolve(process.cwd(), ".."),
      env: {
        ...process.env,
        PYTHONPATH:
          process.env.ROBOVISION_CAMERA_PATH ||
          ["src", process.env.PYTHONPATH].filter(Boolean).join(delimiter),
        HF_HUB_OFFLINE: "1",
        TOKENIZERS_PARALLELISM: "false",
        OPENBLAS_NUM_THREADS: "1",
        MKL_NUM_THREADS: "8",
        OMP_NUM_THREADS: "8",
      },
      stdio: ["pipe", "pipe", "inherit"],
    },
  );
  let timer: NodeJS.Timeout;
  let pending: ((response: Response) => void) | undefined;
  let chunks: Buffer[] = [];
  let length = 0;
  function stop() {
    clearTimeout(timer);
    if (runtime.roboCamera === worker) delete runtime.roboCamera;
    if (!child.killed && child.exitCode === null) child.kill("SIGKILL");
    pending?.(unavailable());
    pending = undefined;
  }
  const worker = {
    convert(frame: Buffer) {
      // Even if the browser disconnects, drain its reply before accepting another image.
      if (pending)
        return error(429, "Worker busy. Waiting for the next frame.");
      clearTimeout(timer);
      timer = setTimeout(stop, 90000).unref();
      return new Promise<Response>((resolve) => {
        pending = resolve;
        child.stdin.write(frame.toString("base64") + "\n");
      });
    },
  };
  child.on("error", stop);
  child.on("exit", stop);
  child.stdin.on("error", stop);
  child.stdout.on("error", stop);
  child.stdout.on("data", (chunk: Buffer) => {
    length += chunk.length;
    if (!pending || length > 32 * limit) return stop();
    chunks.push(chunk);
    if (chunk.at(-1) !== 10) return;
    try {
      const json = Buffer.concat(chunks).toString();
      const result = JSON.parse(json);
      pending(
        result.error
          ? error(result.status, result.error)
          : new Response(json, {
              headers: { ...headers, "Content-Type": "application/json" },
            }),
      );
      chunks = [];
      length = 0;
      pending = undefined;
      clearTimeout(timer);
      timer = setTimeout(stop, 60000).unref();
    } catch {
      stop();
    }
  });
  return worker;
}

export async function postCamera(request: Request) {
  if (!allowed(request)) return error(403, "Local Studio only.");
  if (request.headers.get("content-type") !== "image/jpeg" || !request.body)
    return error(415, "Send a JPEG camera frame.");
  const tooLarge = () => error(413, "Camera frame exceeds 1 MiB.");
  if (Number(request.headers.get("content-length")) > limit) return tooLarge();
  const reader = request.body.getReader();
  const parts: Uint8Array[] = [];
  let size = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      size += value.length;
      if (size > limit) {
        void reader.cancel();
        return tooLarge();
      }
      parts.push(value);
    }
  } catch {
    return error(400, "Incomplete camera frame.");
  }
  const jpeg = Buffer.concat(parts);
  if (jpeg[0] !== 255 || jpeg[1] !== 216 || jpeg[2] !== 255)
    return error(400, "Invalid camera frame.");
  if (request.signal.aborted) return error(400, "Camera stopped.");
  try {
    return (runtime.roboCamera ??= startWorker()).convert(jpeg);
  } catch {
    return unavailable();
  }
}

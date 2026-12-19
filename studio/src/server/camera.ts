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
  roboPhoto?: ReturnType<typeof startWorker>;
};

function startWorker(photo = false) {
  const child = spawn(
    process.env.ROBOVISION_PYTHON || "python3",
    ["-u", "-m", "robovision.camera_worker", ...(photo ? ["--photo"] : [])],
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
  type Job = {
    resolve: (response: Response) => void;
    output?: ReadableStreamDefaultController<Uint8Array>;
    cancelled?: boolean;
    detach?: () => void;
  };
  let pending: Job | undefined;
  let chunks: Buffer[] = [];
  let length = 0;
  function stop() {
    clearTimeout(timer);
    pending?.detach?.();
    if (runtime.roboPhoto === worker) delete runtime.roboPhoto;
    if (runtime.roboCamera === worker) delete runtime.roboCamera;
    if (!child.killed && child.exitCode === null) child.kill("SIGKILL");
    if (pending?.output && !pending.cancelled)
      pending.output.error(new Error("Camera worker stopped."));
    else pending?.resolve(unavailable());
    pending = undefined;
  }
  const worker = {
    convert(frame: Buffer, session: string | null, signal: AbortSignal) {
      // Even if the browser disconnects, drain its reply before accepting another image.
      if (pending)
        return error(
          429,
          photo
            ? "Photo reconstruction busy. Try again shortly."
            : "Worker busy. Waiting for the next frame.",
        );
      clearTimeout(timer);
      timer = setTimeout(stop, photo ? 240000 : 90000).unref();
      return new Promise<Response>((resolve) => {
        pending = { resolve };
        if (photo) {
          signal.addEventListener("abort", stop, { once: true });
          pending.detach = () => signal.removeEventListener("abort", stop);
        }
        child.stdin.write(
          JSON.stringify({ session, image: frame.toString("base64") }) + "\n",
        );
      });
    },
  };
  child.on("error", stop);
  child.on("exit", stop);
  child.stdin.on("error", stop);
  child.stdout.on("error", stop);
  // Progress and coarse geometry precede the single terminal record.
  function line(job: Job, data: Buffer) {
    const result = JSON.parse(data.toString());
    if (result.stage === "coarse" || result.stage === "progress") {
      if (job.output) {
        if (!job.cancelled) job.output.enqueue(data);
        return;
      }
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          job.output = controller;
          controller.enqueue(data);
        },
        cancel() {
          job.cancelled = true;
          if (photo) stop();
        },
      });
      job.resolve(
        new Response(body, {
          headers: { ...headers, "Content-Type": "application/x-ndjson" },
        }),
      );
      return;
    }
    if (job.output) {
      if (!job.cancelled) {
        job.output.enqueue(data);
        job.output.close();
      }
    } else {
      job.resolve(
        result.error
          ? error(result.status, result.error)
          : new Response(data.toString(), {
              headers: { ...headers, "Content-Type": "application/json" },
            }),
      );
    }
    job.detach?.();
    pending = undefined;
    clearTimeout(timer);
    timer = setTimeout(stop, 60000).unref();
  }
  child.stdout.on("data", (chunk: Buffer) => {
    try {
      while (chunk.length) {
        const end = chunk.indexOf(10);
        const part = end < 0 ? chunk : chunk.subarray(0, end + 1);
        length += part.length;
        if (!pending || length > 32 * limit) return stop();
        chunks.push(part);
        if (end < 0) return;
        line(pending, Buffer.concat(chunks));
        chunks = [];
        length = 0;
        chunk = chunk.subarray(end + 1);
      }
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
  const session = request.headers.get("x-robovision-world");
  const mode = request.headers.get("x-robovision-mode");
  const photo = mode === "photo";
  if (mode !== null && (!photo || session !== null))
    return error(400, "Invalid camera mode.");
  if (
    session !== null &&
    !/^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/.test(session)
  )
    return error(400, "Invalid camera session.");
  const max = photo ? 4 * limit : limit;
  const tooLarge = () =>
    error(413, photo ? "Photo exceeds 4 MiB." : "Camera frame exceeds 1 MiB.");
  if (Number(request.headers.get("content-length")) > max) return tooLarge();
  const reader = request.body.getReader();
  const parts: Uint8Array[] = [];
  let size = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      size += value.length;
      if (size > max) {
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
    const worker = photo
      ? (runtime.roboPhoto ??= startWorker(true))
      : (runtime.roboCamera ??= startWorker());
    return worker.convert(jpeg, session, request.signal);
  } catch {
    return unavailable();
  }
}

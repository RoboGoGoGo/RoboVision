import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { promisify } from "node:util";
import { allowed, stream } from "./files.ts";

const run = promisify(execFile);
const root = resolve(process.cwd(), "..");
const folder = join(root, "build/gaussian");
const example = join(folder, "attic.ply");
const python =
  process.env.ROBOVISION_GAUSSIAN_PYTHON || join(folder, ".venv/bin/python");
const checkpoint =
  process.env.ROBOVISION_SHARP_CHECKPOINT ||
  join(folder, "sharp_2572gikvuh.pt");
const ready = () => existsSync(python) && existsSync(checkpoint);
const type = "application/octet-stream";
const runtime = globalThis as typeof globalThis & { gaussianBusy?: boolean };
const failure = (status: number, error: string) =>
  Response.json({ error }, { status });
const maxBytes = 16 * 1024 * 1024;

export function getGaussian(request: Request) {
  if (!allowed(request)) return failure(403, "Use local Studio.");
  if (new URL(request.url).searchParams.get("example") === "attic") {
    try {
      return stream(request, {
        root: folder,
        file: example,
        type,
        compressed: false,
      });
    } catch {
      return failure(404, "Attic example unavailable.");
    }
  }
  return Response.json(
    {
      ready: ready(),
      example: existsSync(example),
      reference: existsSync(
        resolve(process.cwd(), "public/.local/attic/reference.png"),
      ),
    },
    { headers: { "Cache-Control": "no-store" } },
  );
}

export async function postGaussian(request: Request) {
  if (!allowed(request)) return failure(403, "Use local Studio.");
  if (
    !/^image\/(png|jpeg|webp)$/.test(request.headers.get("content-type") || "")
  )
    return failure(415, "Choose a JPEG, PNG or WebP photo.");
  const length = Number(request.headers.get("content-length"));
  if (
    !request.body ||
    !Number.isSafeInteger(length) ||
    length <= 0 ||
    length > maxBytes
  )
    return failure(413, "Choose a photo up to 16 MiB.");
  if (!ready())
    return failure(503, "Set up local SHARP inference using docs/gaussian.md.");
  if (runtime.gaussianBusy)
    return failure(409, "Another photo is processing. Try again shortly.");
  runtime.gaussianBusy = true;
  let work: string | undefined;
  try {
    const reader = request.body.getReader();
    const bytes = new Uint8Array(length);
    let offset = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (offset + value.length > length) {
        await reader.cancel();
        return failure(413, "Photo exceeds declared size.");
      }
      bytes.set(value, offset);
      offset += value.length;
    }
    if (offset !== length) return failure(400, "Incomplete photo.");
    work = await mkdtemp(join(tmpdir(), "robovision-gaussian-"));
    const photo = join(work, "photo");
    const output = join(work, "scene.ply");
    await writeFile(photo, bytes);
    await run(
      python,
      [
        "-m",
        "robovision",
        "gaussian",
        photo,
        "--checkpoint",
        checkpoint,
        "-o",
        output,
      ],
      {
        cwd: root,
        signal: request.signal,
        timeout: 300_000,
        env: {
          ...process.env,
          PYTHONPATH: [join(root, "src"), process.env.PYTHONPATH]
            .filter(Boolean)
            .join(delimiter),
          OMP_NUM_THREADS: "4",
          OPENBLAS_NUM_THREADS: "1",
          HF_HUB_OFFLINE: "1",
        },
      },
    );
    const file = await readFile(output);
    return new Response(
      new Uint8Array(file.buffer, file.byteOffset, file.byteLength),
      {
        headers: {
          "Content-Type": type,
          "Content-Length": String(file.length),
          "Cache-Control": "no-store",
          "Content-Disposition": 'attachment; filename="scene.ply"',
        },
      },
    );
  } catch (error) {
    if (request.signal.aborted) return failure(499, "Cancelled.");
    if (
      error instanceof Error &&
      /UnidentifiedImageError|Use a single photo|Use a perspective photo/.test(
        error.message,
      )
    )
      return failure(
        422,
        "Use a still perspective photo between 32 pixels per side and 32 megapixels.",
      );
    return failure(
      500,
      "SHARP couldn't generate the scene. Check the local Python environment, checkpoint and available memory.",
    );
  } finally {
    runtime.gaussianBusy = false;
    if (work) await rm(work, { recursive: true, force: true });
  }
}

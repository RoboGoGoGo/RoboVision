import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm, open } from "node:fs/promises";
import { delimiter, join, resolve } from "node:path";
import { promisify } from "node:util";
import { videoFormats, videoLimit, photoLimit } from "../gaussian-input.ts";
import { allowed, stream } from "./files.ts";

const run = promisify(execFile);
const root = resolve(process.cwd(), "..");
const folder = join(root, "build/gaussian");
const example = join(folder, "attic.ply");
const reviewed = join(folder, "hybrid/survey.zip");
const combined = existsSync(reviewed)
  ? reviewed
  : join(folder, "hybrid/aligned.zip");
const office = join(folder, "video/office.ply");
const demos = {
  attic: example,
  office,
  hybrid: combined,
  kitchen: join(folder, "hybrid/kitchen.zip"),
  tabletop: join(folder, "hybrid/tabletop.zip"),
};
const videoPython =
  process.env.ROBOVISION_VIDEO_PYTHON || join(folder, "video/bin/python");
const model =
  process.env.ROBOVISION_VIDEO_MODEL || join(root, "build/room-model");
const videoReady = () =>
  existsSync(videoPython) && existsSync(join(model, "model.safetensors"));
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

export function getGaussian(request: Request) {
  if (!allowed(request)) return failure(403, "Use local Studio.");
  const demo = new URL(request.url).searchParams.get("example");
  if (demo && Object.hasOwn(demos, demo)) {
    try {
      return stream(request, {
        root: folder,
        file: demos[demo as keyof typeof demos],
        type,
        compressed: false,
      });
    } catch {
      return failure(404, "Local example unavailable.");
    }
  }
  return Response.json(
    {
      ready: ready(),
      videoReady: videoReady(),
      office: existsSync(office),
      tabletop: existsSync(demos.tabletop),
      kitchen: existsSync(demos.kitchen),
      hybrid: existsSync(combined),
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
  const mime = request.headers.get("content-type") || "";
  const refine =
    mime === "application/zip" &&
    new URL(request.url).searchParams.get("output") === "scene";
  const extension = refine ? "zip" : videoFormats.get(mime);
  const hybrid =
    extension && new URL(request.url).searchParams.get("output") === "scene";
  if (!extension && !/^image\/(png|jpeg|webp)$/.test(mime))
    return failure(415, "Choose a supported photo or video.");
  const values = request.headers.get("x-survey-distance");
  const distance = values?.split(",").map(Number);
  if (
    distance &&
    (refine ||
      !hybrid ||
      distance.length !== 5 ||
      !distance.every(Number.isFinite) ||
      !distance
        .slice(0, 4)
        .every((v) => Number.isInteger(v) && v >= 0 && v < 768) ||
      distance[4] <= 0 ||
      (distance[0] === distance[2] && distance[1] === distance[3]))
  )
    return failure(400, "Choose two distinct pixels and a positive length.");
  const length = Number(request.headers.get("content-length"));
  const limit = refine ? 220 : extension ? videoLimit : photoLimit;
  if (
    !request.body ||
    !Number.isSafeInteger(length) ||
    length <= 0 ||
    length > limit * 1024 * 1024
  )
    return failure(413, "Choose a file up to " + limit + " MiB.");
  if (!(extension ? videoReady() : ready()))
    return failure(503, "Set up the local model using docs/gaussian.md.");
  if (runtime.gaussianBusy)
    return failure(409, "Another scene is processing. Try again shortly.");
  runtime.gaussianBusy = true;
  let work: string | undefined;
  try {
    // Keep large uploads and the intermediate PLY/ZIP off shared tmpfs.
    await mkdir(folder, { recursive: true });
    work = await mkdtemp(join(folder, ".studio-"));
    const source = join(work, extension ? "clip." + extension : "photo");
    const output = join(work, hybrid ? "scene.zip" : "scene.ply");
    const reader = request.body.getReader();
    const handle = await open(source, "wx");
    try {
      let offset = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        offset += value.length;
        if (offset > length) {
          await reader.cancel();
          return failure(413, "Upload exceeds declared size.");
        }
        await handle.writeFile(value);
      }
      if (offset !== length) return failure(400, "Incomplete upload.");
    } finally {
      await handle.close();
    }
    await run(
      extension ? videoPython : python,
      [
        "-m",
        "robovision",
        ...(extension
          ? [
              "gaussian-video",
              source,
              "--model-dir",
              model,
              ...(distance ? ["--distance", ...distance.map(String)] : []),
            ]
          : ["gaussian", source, "--checkpoint", checkpoint]),
        "-o",
        output,
      ],
      {
        cwd: root,
        signal: request.signal,
        timeout: extension ? 900_000 : 300_000,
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
          "Content-Type": hybrid ? "application/zip" : type,
          "Content-Length": String(file.length),
          "Cache-Control": "no-store",
          "Content-Disposition": hybrid
            ? 'attachment; filename="scene.zip"'
            : 'attachment; filename="scene.ply"',
        },
      },
    );
  } catch (error) {
    if (request.signal.aborted) return failure(499, "Cancelled.");
    if (extension) {
      if (
        error instanceof Error &&
        /requested and .* written|ENOSPC|No space left/.test(error.message)
      )
        return failure(
          507,
          "Insufficient scratch space in build/gaussian. Free space and retry.",
        );
      if (
        refine &&
        error instanceof Error &&
        /survey ZIP|screened landmarks|screened tracks|landmark depths/.test(
          error.message,
        )
      )
        return failure(
          422,
          "Check the ZIP and mark six consistent points in overlapping views. The original scan is unchanged.",
        );
      if (
        error instanceof Error &&
        /distinct views|camera translation/.test(error.message)
      )
        return failure(
          422,
          "Move slowly past the scene. Keep the same objects visible from different positions.",
        );
      if (
        error instanceof Error &&
        /Invalid data|Missing video|short video|perspective video|Video too long|moov atom/.test(
          error.message,
        )
      )
        return failure(422, "Use a playable video up to 4K and 1,800 frames.");
      return failure(
        500,
        "Video fitting failed. Check the recording, CUDA setup and local MapAnything weights.",
      );
    }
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

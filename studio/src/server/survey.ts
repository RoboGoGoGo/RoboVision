import { execFile } from "node:child_process";
import { delimiter, resolve } from "node:path";
import { allowed } from "./files.ts";

const fail = (status: number, error: string) =>
  Response.json({ error }, { status });
let busy = false;

export async function postSurvey(request: Request) {
  if (!allowed(request)) return fail(403, "Local Studio only.");
  if (request.headers.get("content-type") !== "application/json")
    return fail(415, "Send marks as JSON.");
  const size = Number(request.headers.get("content-length"));
  if (!Number.isInteger(size) || size <= 0 || size > 65536)
    return fail(413, "Marks must fit in 64 KiB.");
  const raw = await request.text();
  if (Buffer.byteLength(raw) !== size) return fail(400, "Incomplete survey.");
  if (busy) return fail(429, "A survey is running. Try again shortly.");
  busy = true;
  try {
    return await new Promise<Response>((done) => {
      const task = execFile(
        process.env.ROBOVISION_PYTHON || "python3",
        ["-m", "robovision.survey.worker"],
        {
          cwd: resolve(process.cwd(), ".."),
          env: {
            ...process.env,
            PYTHONPATH: [
              "src",
              process.env.ROBOVISION_CAMERA_PATH,
              process.env.PYTHONPATH,
            ]
              .filter(Boolean)
              .join(delimiter),
            OPENBLAS_NUM_THREADS: "1",
            MKL_NUM_THREADS: "1",
          },
          timeout: 60000,
          signal: request.signal,
        },
        (err, stdout) => {
          if (err)
            return done(
              fail(
                503,
                err.killed
                  ? "Survey timed out. Try fewer views."
                  : "Set ROBOVISION_PYTHON to a Python environment with RoboVision installed.",
              ),
            );
          try {
            const data = JSON.parse(stdout);
            done(
              Response.json(data, {
                status: data.error ? 400 : 200,
                headers: { "Cache-Control": "no-store" },
              }),
            );
          } catch {
            done(fail(502, "Invalid response from the local solver."));
          }
        },
      );
      task.stdin?.on("error", () => {}).end(raw);
    });
  } finally {
    busy = false;
  }
}

import { spawn } from "node:child_process";
import { delimiter, resolve } from "node:path";
import { createInterface } from "node:readline";
import { allowed } from "./files.ts";

const runtime = globalThis as typeof globalThis & {
  physicsWorker?: ReturnType<typeof startWorker>;
};
const failure = (status: number) => new Response(null, { status });

function startWorker() {
  const child = spawn(
    process.env.ROBOVISION_PYTHON || "python3",
    ["-u", "-m", "robovision.room_learning.worker"],
    {
      cwd: resolve(process.cwd(), ".."),
      env: {
        ...process.env,
        PYTHONPATH:
          process.env.ROBOVISION_PHYSICS_PATH ||
          ["src", process.env.PYTHONPATH].filter(Boolean).join(delimiter),
        OPENBLAS_NUM_THREADS: "1",
      },
      stdio: ["pipe", "pipe", "inherit"],
    },
  );
  const pending: ((response: Response) => void)[] = [];
  let timer: NodeJS.Timeout;
  function stop() {
    clearTimeout(timer);
    if (runtime.physicsWorker === worker) delete runtime.physicsWorker;
    if (child.exitCode === null && !child.killed) child.kill();
    for (const resolve of pending.splice(0)) resolve(failure(503));
  }
  function timeout() {
    clearTimeout(timer);
    timer = setTimeout(stop, pending.length ? 60000 : 180000).unref();
  }
  const worker = {
    submit(line: string) {
      if (pending.length >= 8) return failure(429);
      return new Promise<Response>((resolve) => {
        pending.push(resolve);
        if (pending.length === 1) timeout();
        child.stdin.write(line + "\n");
      });
    },
  };
  child.once("error", stop);
  child.once("exit", stop);
  child.stdin.once("error", stop);
  child.stdout.once("error", stop);
  createInterface({ input: child.stdout }).on("line", (line) => {
    const reply = pending.shift();
    if (!reply) return stop();
    timeout();
    if (line === "null") return reply(failure(409));
    if (line === "false") return reply(failure(400));
    reply(
      new Response(line, {
        headers: {
          "Content-Type": "application/json",
          "Cache-Control": "no-store",
        },
      }),
    );
  });
  return worker;
}

export async function postPhysics(request: Request) {
  if (!allowed(request)) return failure(403);
  if (request.headers.get("content-type") !== "application/json")
    return failure(415);
  const size = Number(request.headers.get("content-length"));
  if (!Number.isInteger(size) || size <= 0 || size > 262144)
    return failure(413);
  let line: string;
  try {
    const command = await request.json();
    if (
      !command ||
      typeof command.room !== "string" ||
      !/^[A-Za-z0-9_-]{1,100}$/.test(command.room) ||
      typeof command.session !== "string" ||
      !/^[a-f0-9-]{36}$/.test(command.session)
    )
      return failure(400);
    line = JSON.stringify(command);
  } catch {
    return failure(400);
  }
  return (runtime.physicsWorker ??= startWorker()).submit(line);
}

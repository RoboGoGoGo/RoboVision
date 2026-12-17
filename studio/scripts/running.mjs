// Reuse a running local Studio without taking over another service's port.
const port = Number(process.argv[2]);
const origin = "http://127.0.0.1:" + port;
try {
  const response = await fetch(origin + "/api/catalog", {
    signal: AbortSignal.timeout(1800),
    redirect: "error",
  });
  if (response.ok && response.headers.get("X-RoboVision-Studio") === "1")
    console.log("RoboVision Studio is already running at", origin);
  else process.exitCode = 1;
  await response.body?.cancel();
} catch {
  process.exitCode = 1;
}

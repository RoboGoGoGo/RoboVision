import type { Preview } from "../viewer/live";

export type Snapshot = Omit<Preview, "models"> & {
  source: string;
  width: number;
  height: number;
  elapsed: number;
  sequence: number;
};

export async function cameraStream(
  video: HTMLVideoElement,
  signal: AbortSignal,
  photo = false,
) {
  if (!navigator.mediaDevices?.getUserMedia)
    throw new Error(
      "Open Studio on localhost in a browser with camera access.",
    );
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: { ideal: "environment" },
      width: { ideal: photo ? 1920 : 1280 },
      height: { ideal: photo ? 1440 : 960 },
    },
  });
  const release = () => {
    for (const track of stream.getTracks()) track.stop();
    if (video.srcObject === stream) video.srcObject = null;
  };
  if (signal.aborted) {
    release();
    signal.throwIfAborted();
  }
  signal.addEventListener("abort", release, { once: true });
  video.srcObject = stream;
  await video.play();
}

// A frame is streamed as an early box layout and a complete validated preview.
export async function* updates(
  response: Response,
  progress?: (message: string) => void,
): AsyncGenerator<Preview> {
  if (!response.headers.get("content-type")?.includes("application/x-ndjson")) {
    yield await response.json();
    return;
  }
  const reader = response
    .body!.pipeThrough(new TextDecoderStream())
    .getReader();
  let text = "",
    complete = false;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      text += value;
      let end;
      while ((end = text.indexOf("\n")) >= 0) {
        const update = JSON.parse(text.slice(0, end));
        text = text.slice(end + 1);
        if (update.error) throw new Error(update.error);
        if (update.stage === "progress") {
          progress?.(update.message);
          continue;
        }
        complete = update.stage === "refined";
        yield update;
      }
    }
    if (!complete || text) throw new Error("Incomplete scene update.");
  } finally {
    await reader.cancel();
  }
}

// Take a new snapshot only after the preceding scene is on screen.
export async function captureLoop(
  input: HTMLImageElement | HTMLVideoElement,
  signal: AbortSignal,
  show: (preview: Preview) => Promise<boolean | void>,
  publish: (snapshot: Snapshot) => void,
  notice: (message: string) => void,
  photo?: {
    captured: (source: string) => void;
    progress: (message: string) => void;
  },
) {
  const headers: Record<string, string> = photo
    ? { "X-RoboVision-Mode": "photo" }
    : { "X-RoboVision-World": crypto.randomUUID() };
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d");
  if (!context) throw new Error("This browser cannot capture images.");
  const live = input instanceof HTMLVideoElement;
  let previous = -1,
    sequence = 0;
  while (!signal.aborted) {
    if (live) {
      if (input.srcObject instanceof MediaStream && !input.srcObject.active)
        throw new Error("Camera disconnected.");
      if (input.readyState < 2 || previous === input.currentTime) {
        await new Promise((r) => setTimeout(r, 80));
        continue;
      }
      previous = input.currentTime;
    }
    const start = performance.now();
    const width = live ? input.videoWidth : input.naturalWidth;
    const height = live ? input.videoHeight : input.naturalHeight;
    const scale = Math.min(1, (photo ? 1920 : 640) / Math.max(width, height));
    const quality = photo ? 0.95 : 0.9;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    context.drawImage(input, 0, 0, canvas.width, canvas.height);
    const jpeg = await new Promise<Blob | null>((r) =>
      canvas.toBlob(r, "image/jpeg", quality),
    );
    if (!jpeg) throw new Error("Could not capture this image.");
    signal.throwIfAborted();
    const source = canvas.toDataURL("image/jpeg", quality);
    photo?.captured(source);
    const response = await fetch("/api/camera", {
      method: "POST",
      body: jpeg,
      headers,
      signal,
      cache: "no-store",
    });
    if (!response.ok) {
      const result = await response.json();
      signal.throwIfAborted();
      if (
        !photo &&
        live &&
        (response.status === 422 || response.status === 429)
      ) {
        notice(result.error);
        await new Promise((r) => setTimeout(r, 450));
        continue;
      }
      throw new Error(result.error || "Camera worker unavailable.");
    }
    ++sequence;
    for await (const result of updates(response, photo?.progress)) {
      signal.throwIfAborted();
      const displayed = await show(result);
      signal.throwIfAborted();
      if (displayed === false) continue;
      const { objects, detections, issues, seconds, stage } = result;
      publish({
        photo: result.photo,
        objects,
        detections,
        issues,
        seconds,
        stage,
        source,
        width: canvas.width,
        height: canvas.height,
        elapsed: (performance.now() - start) / 1000,
        sequence: result.sequence ?? sequence,
      });
    }
    if (photo || !live) return;
  }
}

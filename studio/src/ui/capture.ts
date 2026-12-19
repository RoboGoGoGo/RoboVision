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
) {
  if (!navigator.mediaDevices?.getUserMedia)
    throw new Error(
      "Open Studio on localhost in a browser with camera access.",
    );
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: { ideal: "environment" },
      width: { ideal: 1280 },
      height: { ideal: 960 },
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

// Take a new snapshot only after the preceding scene is on screen.
export async function captureLoop(
  input: HTMLImageElement | HTMLVideoElement,
  signal: AbortSignal,
  show: (preview: Preview) => Promise<void>,
  publish: (snapshot: Snapshot) => void,
  notice: (message: string) => void,
) {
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
    const scale = Math.min(1, 640 / Math.max(width, height));
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    context.drawImage(input, 0, 0, canvas.width, canvas.height);
    const jpeg = await new Promise<Blob | null>((r) =>
      canvas.toBlob(r, "image/jpeg", 0.9),
    );
    if (!jpeg) throw new Error("Could not capture this image.");
    signal.throwIfAborted();
    const response = await fetch("/api/camera", {
      method: "POST",
      body: jpeg,
      signal,
      cache: "no-store",
    });
    const result = await response.json();
    signal.throwIfAborted();
    if (!response.ok) {
      if (live && (response.status === 422 || response.status === 429)) {
        notice(result.error);
        await new Promise((r) => setTimeout(r, 450));
        continue;
      }
      throw new Error(result.error || "Camera worker unavailable.");
    }
    await show(result);
    signal.throwIfAborted();
    const { objects, detections, issues, seconds } = result;
    publish({
      objects,
      detections,
      issues,
      seconds,
      source: canvas.toDataURL("image/jpeg", 0.9),
      width: canvas.width,
      height: canvas.height,
      elapsed: (performance.now() - start) / 1000,
      sequence: ++sequence,
    });
    if (!live) return;
  }
}

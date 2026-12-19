import { useEffect, useRef, useState } from "react";
import {
  Box,
  Camera,
  Image as Photo,
  RotateCcw,
  Square,
  LoaderCircle,
} from "lucide-react";
import type { liveViewer } from "../viewer/live";
import { cameraStream, captureLoop, type Snapshot } from "./capture";
import { type PageProps } from "./shared";

function Detections({ frame }: { frame: Snapshot }) {
  const placed = new Set(frame.objects.map((o) => o.name));
  return (
    <svg
      className="camera-still"
      viewBox={`0 0 ${frame.width} ${frame.height}`}
      role="img"
      aria-label="Source frame with placed objects outlined in green and skipped detections in orange"
    >
      <image href={frame.source} width={frame.width} height={frame.height} />
      {frame.detections.map(({ name, label, box }) => {
        if (!box) return null;
        const [x, y, right, bottom] = box;
        const used = placed.has(name);
        return (
          <rect
            key={name}
            x={x}
            y={y}
            width={right - x}
            height={bottom - y}
            fill="transparent"
            stroke={used ? "#4ff4b7" : "#ffab5e"}
            strokeWidth={1.6}
            strokeDasharray={used ? undefined : "4 3"}
          >
            <title>
              {label} · {used ? "placed" : "skipped"}
            </title>
          </rect>
        );
      })}
    </svg>
  );
}

export function CameraDemo({ data }: PageProps) {
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const viewer = useRef<ReturnType<typeof liveViewer> | null>(null);
  const session = useRef<AbortController | null>(null);
  const [phase, setPhase] = useState<"idle" | "opening" | "camera" | "sample">(
    "idle",
  );
  const [frame, setFrame] = useState<Snapshot>();
  const [inspect, setInspect] = useState(false);
  const [message, setMessage] = useState("");
  const sample = data.scenes.find((s) => s.kitchen && s.thumb)?.thumb;
  const active = phase !== "idle";
  const still = !!frame && (inspect || phase !== "camera");

  function stop() {
    session.current?.abort();
    session.current = null;
    setPhase("idle");
    setMessage("");
  }
  useEffect(() => {
    const hide = () => {
      if (document.hidden) stop();
    };
    document.addEventListener("visibilitychange", hide);
    window.addEventListener("pagehide", stop);
    return () => {
      document.removeEventListener("visibilitychange", hide);
      window.removeEventListener("pagehide", stop);
      session.current?.abort();
      viewer.current?.dispose();
      viewer.current = null;
    };
  }, []);

  async function start(photo?: string) {
    if (session.current) return;
    const run = new AbortController();
    session.current = run;
    const { signal } = run;
    setMessage("");
    setInspect(false);
    setPhase(photo ? "sample" : "opening");
    setFrame(undefined);
    try {
      const input = photo ? new Image() : video.current!;
      if (input instanceof HTMLImageElement) {
        input.src = photo!;
        await input.decode();
      } else {
        await cameraStream(input, signal);
        signal.throwIfAborted();
        setPhase("camera");
      }
      signal.throwIfAborted();
      await captureLoop(
        input,
        signal,
        async (result) => {
          const { liveViewer } = await import("../viewer/live");
          signal.throwIfAborted();
          try {
            viewer.current ??= liveViewer(canvas.current!);
            await viewer.current.show(result, signal);
          } catch {
            throw new Error(
              "Could not display the scene. Check WebGL 2 support in your browser.",
            );
          }
        },
        (next) => {
          setMessage("");
          setFrame(next);
        },
        setMessage,
      );
      if (!signal.aborted) stop();
    } catch (error) {
      if (signal.aborted) return;
      stop();
      setMessage(
        error instanceof DOMException && error.name === "NotAllowedError"
          ? "Allow camera access in your browser, or try the sample."
          : error instanceof DOMException && error.name === "NotFoundError"
            ? "No camera found. Connect a camera or try the sample."
            : error instanceof Error
              ? error.message
              : "Could not start the camera.",
      );
    }
  }
  const byName = new Map(frame?.objects.map((o) => [o.name, o]));
  const placed = frame?.detections.filter((d) => byName.has(d.name)) ?? [];
  const labels = new Map<string, number>();
  for (const d of placed) {
    const label = byName.get(d.name)?.design || d.label;
    labels.set(label, (labels.get(label) ?? 0) + 1);
  }
  return (
    <div className="camera-demo">
      <div className="title-row">
        <h1>Live camera</h1>
        <div className="group">
          {!active && sample && (
            <button className="btn" onClick={() => void start(sample)}>
              <Photo size={17} />
              Try sample
            </button>
          )}
          {active ? (
            <button className="btn primary" onClick={stop}>
              <Square size={15} />
              {phase === "sample" ? "Cancel" : "Stop camera"}
            </button>
          ) : (
            <button className="btn primary" onClick={() => void start()}>
              <Camera size={18} />
              Start camera
            </button>
          )}
        </div>
      </div>
      <p>
        Point at a kitchen with the floor and counters visible. Hold still while
        the first scene loads. Frames are processed locally and aren’t saved.
      </p>
      <div className="camera-pair">
        <section className="panel">
          <header>
            <strong>{still ? "Source frame" : "Camera"}</strong>
            {phase === "camera" && frame ? (
              <button
                className="quiet"
                aria-pressed={inspect}
                onClick={() => setInspect(!inspect)}
              >
                {inspect ? "Show live video" : "Show detections"}
              </button>
            ) : (
              <span>
                {phase === "camera"
                  ? "Live"
                  : phase === "opening"
                    ? "Connecting"
                    : still
                      ? "Detection overlay"
                      : "Off"}
              </span>
            )}
          </header>
          <div className="camera-stage input">
            <video
              ref={video}
              muted
              playsInline
              aria-label="Live camera feed"
              hidden={phase === "idle" || phase === "sample"}
            />
            {still ? (
              <Detections frame={frame} />
            ) : (
              phase !== "camera" && (
                <div className="camera-placeholder">
                  <Camera size={36} />
                  {phase === "opening"
                    ? "Waiting for camera access"
                    : phase === "sample"
                      ? "Loading kitchen sample"
                      : "Camera off"}
                </div>
              )
            )}
          </div>
          <footer>
            {still ? (
              <>
                <span className="placed">Solid · placed</span>
                <span className="skipped">Dashed · skipped</span>
              </>
            ) : phase === "camera" ? (
              "Live video · latest frame only"
            ) : (
              "Video only · no audio"
            )}
          </footer>
        </section>
        <section className="panel">
          <header>
            <strong>3D kitchen</strong>
            {frame && (
              <button className="quiet" onClick={() => viewer.current?.reset()}>
                <RotateCcw size={14} />
                Reset view
              </button>
            )}
          </header>
          <div className="camera-stage">
            <canvas
              ref={canvas}
              aria-label="Interactive reconstructed kitchen"
              style={{ visibility: frame ? "visible" : "hidden" }}
            />
            {!frame && (
              <div className="camera-placeholder">
                {active ? (
                  <LoaderCircle size={36} className="spin" />
                ) : (
                  <Box size={36} />
                )}
                {active
                  ? "Preparing first reconstruction…"
                  : "Your 3D scene will appear here"}
              </div>
            )}
          </div>
          <footer>
            {frame ? (
              <>
                <span>
                  {active && !message ? "Update" : "Last frame"}{" "}
                  {frame.sequence} · {frame.elapsed.toFixed(2)} s
                </span>
                <span>Drag to orbit · Scroll to zoom</span>
              </>
            ) : (
              "First frame includes model startup"
            )}
          </footer>
        </section>
      </div>
      {message && (
        <div className="alert" role="status">
          {message}
          {frame && " Showing the last successful reconstruction."}
        </div>
      )}
      {frame && (
        <section className="camera-summary">
          <h2>
            {placed.length} of {frame.detections.length} detections placed
          </h2>
          <p>
            {frame.seconds.toFixed(2)} s reconstruction · Estimated scale ·{" "}
            {frame.issues.length
              ? "Check " + frame.issues.join(", ")
              : "Static contact checks passed"}{" "}
            · Physics simulation off
          </p>
          <div>
            {Array.from(labels, ([label, count]) => (
              <span key={label}>
                {label.replaceAll("_", " ")}
                {count > 1 ? " × " + count : ""}
              </span>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}

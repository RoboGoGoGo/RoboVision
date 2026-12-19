import { useEffect, useRef, useState } from "react";
import {
  Box,
  Camera,
  Image as Photo,
  RotateCcw,
  Square,
  LoaderCircle,
} from "lucide-react";
import type { Layer, Part, liveViewer } from "../viewer/live";
import { cameraStream, captureLoop, type Snapshot } from "./capture";
import { Segments, type PageProps } from "./shared";

const layers = {
  Anchors:
    "Lines connect each object to its support. Blue marks structure, green marks objects and amber marks missed detections.",
  Coarse:
    "Oriented boxes show the footprint and height of each tracked object.",
  Assets:
    "Current frame only. Inspect the latest asset matches before stabilization.",
  Refined:
    "Stable supports, filtered poses and the strongest observed asset match for each track.",
};
const title = (part: Part) =>
  part.label + " #" + Number(part.name.split("_").pop());

function Detections({
  frame,
  selected,
}: {
  frame: Snapshot;
  selected: string;
}) {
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
            stroke={selected === name ? "#fff" : used ? "#4ff4b7" : "#ffab5e"}
            strokeWidth={selected === name ? 3 : 1.6}
            opacity={!selected || selected === name ? 1 : 0.3}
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
  const [layer, setLayer] = useState<Layer>("Refined");
  const [selected, select] = useState("");
  const stream = useRef<AbortController | null>(null);
  const session = useRef<AbortController | null>(null);
  const [mode, setMode] = useState<"Photo" | "Live">("Photo");
  const [frozen, setFrozen] = useState("");
  const [progress, setProgress] = useState("");
  const [phase, setPhase] = useState<
    "idle" | "opening" | "camera" | "ready" | "processing" | "sample"
  >("idle");
  const [frame, setFrame] = useState<Snapshot>();
  const [inspect, setInspect] = useState(false);
  const [message, setMessage] = useState("");
  const sample = data.scenes.find((s) => s.kitchen && s.thumb)?.thumb;
  const active = phase !== "idle";
  const still = !!frame && (inspect || phase !== "camera");
  const shooting = phase === "ready";
  const processing = phase === "processing";
  const photo = mode === "Photo";

  function stop() {
    session.current?.abort();
    session.current = null;
    stream.current?.abort();
    stream.current = null;
    setPhase("idle");
    setProgress("");
    setFrozen("");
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
      stream.current?.abort();
      viewer.current?.dispose();
      viewer.current = null;
    };
  }, []);

  useEffect(() => {
    viewer.current?.display(layer, selected);
  }, [layer, selected, frame?.stage]);

  async function start(sampleUrl?: string, reuseCamera = false) {
    if (session.current && !reuseCamera) return;
    session.current?.abort();
    select("");
    const run = new AbortController();
    session.current = run;
    const { signal } = run;
    setMessage("");
    setInspect(false);
    setFrozen("");
    setProgress("");
    if (!reuseCamera) setPhase(sampleUrl ? "sample" : "opening");
    setFrame(undefined);
    try {
      const input = sampleUrl ? new Image() : video.current!;
      if (input instanceof HTMLImageElement) {
        input.src = sampleUrl!;
        await input.decode();
      } else if (!reuseCamera) {
        stream.current = new AbortController();
        await cameraStream(input, stream.current.signal, photo);
        signal.throwIfAborted();
        if (photo) {
          setPhase("ready");
          return;
        }
        setPhase("camera");
      }
      signal.throwIfAborted();
      if (photo) {
        setPhase("processing");
        setProgress("Capturing photo…");
      }
      await captureLoop(
        input,
        signal,
        async (result) => {
          const { liveViewer } = await import("../viewer/live");
          signal.throwIfAborted();
          try {
            viewer.current ??= liveViewer(canvas.current!);
            return await viewer.current.show(result, signal);
          } catch {
            throw new Error(
              "Could not display the scene. Check WebGL 2 support in your browser.",
            );
          }
        },
        (next) => {
          setMessage("");
          setFrame(next);
          select((id) =>
            (next.sequence === 1 && next.stage === "coarse") ||
            !next.objects.some((o) => o.name === id)
              ? ""
              : id,
          );
        },
        setMessage,
        photo
          ? {
              captured(source) {
                stream.current?.abort();
                stream.current = null;
                setFrozen(source);
                setProgress("Preparing reconstruction models…");
              },
              progress(text) {
                if (!signal.aborted) setProgress(text);
              },
            }
          : undefined,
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
  const sorted = [...byName.values()].sort((a, b) =>
    a.name.localeCompare(b.name),
  );
  const focused = byName.get(selected);
  const chain = [];
  let cursor = focused;
  while (cursor && chain.length < byName.size) {
    chain.unshift(title(cursor));
    if (!byName.has(cursor.parent))
      chain.unshift(
        cursor.parent === "ground" ? "Floor" : "World · support unknown",
      );
    cursor = byName.get(cursor.parent);
  }
  const held = frame?.objects.filter((o) => o.missed).length ?? 0;
  return (
    <div className="camera-demo">
      <div className="title-row">
        <h1>Live camera</h1>
        <div className="group">
          {!active && (
            <Segments<"Photo" | "Live">
              label="Capture mode"
              options={[
                ["Photo", "Photo"],
                ["Live", "Live"],
              ]}
              value={mode}
              onChange={(next) => {
                if (next !== mode) {
                  setMode(next);
                  setFrame(undefined);
                  setMessage("");
                  select("");
                  setLayer("Refined");
                }
              }}
            />
          )}
          {!active && sample && (
            <button className="btn" onClick={() => void start(sample)}>
              <Photo size={17} />
              Try sample
            </button>
          )}
          {phase === "camera" && (
            <button className="btn" onClick={() => void start(undefined, true)}>
              <RotateCcw size={15} />
              Reset world
            </button>
          )}
          {shooting && (
            <button
              className="btn primary"
              onClick={() => void start(undefined, true)}
            >
              <Camera size={18} /> Take photo
            </button>
          )}
          {active ? (
            <button className="btn" onClick={stop}>
              <Square size={15} />
              {phase === "sample" || processing ? "Cancel" : "Stop camera"}
            </button>
          ) : (
            <button className="btn primary" onClick={() => void start()}>
              <Camera size={18} />
              {photo && frame ? "Retake photo" : "Start camera"}
            </button>
          )}
        </div>
      </div>
      <p>
        {photo
          ? "Frame the floor and counters, then take one photo. The camera closes while Studio fits the room and checks asset placements."
          : "Keep the camera fixed with the floor and counters visible. Reset the world after moving the camera."}{" "}
        Images stay local and aren’t saved.
      </p>
      {(!photo || frame) && (
        <div className="camera-layers">
          <Segments<Layer>
            label="3D representation"
            value={layer}
            options={(Object.keys(layers) as Layer[])
              .filter((l) => !photo || l !== "Assets")
              .map((l) => [l, l])}
            onChange={setLayer}
          />
          <span>
            {photo && layer === "Refined"
              ? "Fitted assets from the selected photo layout. Drag to orbit or choose an object below."
              : layers[layer]}
          </span>
        </div>
      )}
      <div className="camera-pair">
        <section className="panel">
          <header>
            <strong>
              {photo && (still || frozen)
                ? "Source photo"
                : still
                  ? "Source frame"
                  : "Camera"}
            </strong>
            {(phase === "camera" || photo) && frame ? (
              <button
                className="quiet"
                aria-pressed={inspect}
                onClick={() => setInspect(!inspect)}
              >
                {inspect
                  ? photo
                    ? "Show photo"
                    : "Show live video"
                  : "Show detections"}
              </button>
            ) : (
              <span>
                {processing
                  ? "Captured"
                  : shooting
                    ? "Preview"
                    : phase === "camera"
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
              hidden={
                phase !== "camera" && phase !== "ready" && phase !== "opening"
              }
            />
            {photo && (frozen || frame) && !inspect ? (
              <img
                className="camera-still"
                src={frozen || frame?.source}
                alt="Captured kitchen"
              />
            ) : still ? (
              <Detections frame={frame} selected={selected} />
            ) : (
              phase !== "camera" &&
              !shooting && (
                <div className="camera-placeholder">
                  <Camera size={36} />
                  {processing
                    ? progress
                    : phase === "opening"
                      ? "Waiting for camera access"
                      : phase === "sample"
                        ? "Loading kitchen sample"
                        : "Camera off"}
                </div>
              )
            )}
          </div>
          <footer>
            {photo && !inspect && (frozen || frame) ? (
              "Single photo · camera off"
            ) : shooting ? (
              "Preview only · select Take photo when ready"
            ) : still ? (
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
            <strong>
              3D kitchen
              {frame?.stage === "coarse"
                ? active
                  ? " · Loading assets…"
                  : " · Boxes only"
                : ""}
            </strong>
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
                {active && !shooting ? (
                  <LoaderCircle size={36} className="spin" />
                ) : (
                  <Box size={36} />
                )}
                {processing
                  ? progress
                  : shooting
                    ? "Take a photo to reconstruct this view"
                    : active
                      ? "Preparing first reconstruction…"
                      : "Your 3D scene will appear here"}
              </div>
            )}
          </div>
          <footer>
            {frame ? (
              <>
                <span>
                  {frame.photo
                    ? "Photo"
                    : (active && !message ? "Update " : "Last frame ") +
                      frame.sequence}{" "}
                  · {frame.elapsed.toFixed(2)} s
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
            {held > 0 && " · " + held + " held from earlier frames"}
          </h2>
          <p>
            {frame.photo && (
              <>
                Depth Anything V2 {frame.photo.depth} · {frame.photo.fits}{" "}
                {frame.photo.fits === 1 ? "layout" : "layouts compared"} ·
                Grounding DINO + SlimSAM
                {frame.photo.hybrid ? " + Mask R-CNN" : ""}
                {frame.photo.clip ? " · CLIP matching" : ""} ·{" "}
              </>
            )}
            {frame.seconds.toFixed(2)} s reconstruction · Estimated scale ·{" "}
            {frame.stage === "coarse"
              ? active
                ? "Checking contacts…"
                : "Contact checks incomplete"
              : frame.issues?.length
                ? "Review scene for " +
                  frame.issues.join(", ").replaceAll("_", " ")
                : "Static contact checks passed"}{" "}
            · Physics simulation off
          </p>
          <div className="camera-inspect">
            <label>
              Inspect anchor
              <select
                value={selected}
                onChange={(e) => {
                  select(e.target.value);
                  if (e.target.value) setInspect(true);
                }}
              >
                <option value="">All objects</option>
                {sorted.map((o) => (
                  <option value={o.name} key={o.name}>
                    {title(o)}
                    {o.missed ? " · held" : ""}
                  </option>
                ))}
              </select>
            </label>
            {focused ? (
              <div>
                <strong>{chain.join(" → ")}</strong>
                <div>
                  {(layer === "Assets"
                    ? focused.observed?.design
                    : focused.design
                  )?.replaceAll("_", " ") || focused.label}{" "}
                  {!photo && <> · Seen {focused.hits}×</>}
                  {focused.role !== "wall" &&
                    " · " +
                      Math.round(focused.confidence * 100) +
                      "% detector confidence"}
                  {focused.missed > 0 && " · Missed updates " + focused.missed}
                </div>
                <div>
                  Anchor offset (
                  {focused.local.map((n) => n.toFixed(2)).join(", ")}) m · Yaw{" "}
                  {Math.round((focused.localYaw * 180) / Math.PI)}°
                </div>
              </div>
            ) : (
              <div>
                Choose an object to highlight it and trace its support chain.
              </div>
            )}
          </div>
          <div className="camera-items">
            {sorted.map((o) => (
              <button
                key={o.name}
                aria-pressed={selected === o.name}
                data-held={!!o.missed}
                onClick={() => {
                  select(selected === o.name ? "" : o.name);
                  setInspect(true);
                }}
              >
                {title(o)}
                {o.missed ? " · held" : ""}
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}

import { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Box,
  Camera,
  ChevronLeft,
  ChevronRight,
  Film,
  Download,
  ImagePlus,
  LoaderCircle,
  RotateCcw,
  Upload,
} from "lucide-react";
import { videoMime, videoLimit, photoLimit } from "../gaussian-input";
import type { SplatInfo } from "../viewer/splat-data";
import type { showSplats } from "../viewer/splat-renderer";

type Demo = "office" | "attic";
type Status = {
  videoReady: boolean;
  office: boolean;
  ready: boolean;
  example: boolean;
  reference: boolean;
};
type Scene = { file: Blob; name: string };
const endpoint = "/api/gaussian";
function useUrl(blob?: Blob) {
  const [url, setUrl] = useState<{ blob: Blob; src: string }>();
  useEffect(() => {
    if (!blob) {
      setUrl(undefined);
      return;
    }
    const src = URL.createObjectURL(blob);
    setUrl({ blob, src });
    return () => URL.revokeObjectURL(src);
  }, [blob]);
  return url && url.blob === blob ? url.src : undefined;
}

export function Splats() {
  const [status, setStatus] = useState<Status>();
  const [media, setMedia] = useState<File>();
  const [example, setExample] = useState<Demo>();
  const [camera, setCamera] = useState(0);
  const [scene, setScene] = useState<Scene>();
  const [info, setInfo] = useState<SplatInfo>();
  const [pending, setPending] = useState("");
  const [error, setError] = useState("");
  const [original, setOriginal] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const host = useRef<HTMLDivElement>(null);
  const viewer = useRef<ReturnType<typeof showSplats>>(null);
  const task = useRef<AbortController | null>(null);
  const download = useUrl(scene?.file);
  const mediaURL = useUrl(media);
  const video = media && videoMime(media);
  const path = info?.path;
  const pose = path?.[camera];
  const canGenerate = video ? status?.videoReady : status?.ready;
  const source =
    example === "attic" && status?.reference
      ? "/.local/attic/reference.png"
      : mediaURL;
  const busy = !!pending || (!!scene && !info && !error);
  function clear() {
    task.current?.abort();
    setPending("");
    setError("");
    setScene(undefined);
    setInfo(undefined);
    setCamera(0);
    setOriginal(false);
  }
  async function generate(file?: File, demo: Demo = "attic") {
    clear();
    setExample(file ? undefined : demo);
    const mime = file && videoMime(file);
    setMedia(file);
    const controller = new AbortController();
    task.current = controller;
    setPending(
      mime
        ? "Fitting the video in 3D. This may take a few minutes…"
        : file
          ? "Predicting depth and appearance…"
          : "Loading " + demo + " scene…",
    );
    try {
      const response = await fetch(
        file ? endpoint : endpoint + "?example=" + demo,
        {
          method: file ? "POST" : "GET",
          body: file,
          headers: mime ? { "Content-Type": mime } : undefined,
          signal: controller.signal,
        },
      );
      if (!response.ok)
        throw new Error(
          (await response.json()).error || "Unable to open this scene.",
        );
      const blob = await response.blob();
      if (!controller.signal.aborted)
        setScene({
          file: blob,
          name: file?.name.replace(/\.[^.]+$/, "") || demo,
        });
    } catch (error) {
      if (!controller.signal.aborted)
        setError(
          error instanceof Error ? error.message : "Local prediction failed.",
        );
    } finally {
      if (!controller.signal.aborted) setPending("");
    }
  }

  useEffect(() => {
    const controller = new AbortController();
    fetch(endpoint, { signal: controller.signal })
      .then((response) => response.json())
      .then((state: Status) => {
        if (controller.signal.aborted) return;
        setStatus(state);
        const demo = new URLSearchParams(location.search).get("example");
        if (
          (state.office && demo === "office") ||
          (state.example && demo === "attic")
        )
          void generate(undefined, demo);
      })
      .catch(() => {
        if (!controller.signal.aborted)
          setError(
            "Local inference unavailable. You can still open a Gaussian PLY.",
          );
      });
    return () => {
      controller.abort();
      task.current?.abort();
    };
  }, []);
  useEffect(() => {
    if (!scene) return;
    let disposed = false;
    import("../viewer/splat-renderer")
      .then(({ showSplats }) => {
        if (!disposed && host.current)
          viewer.current = showSplats(
            host.current,
            scene.file,
            setInfo,
            setError,
          );
      })
      .catch(() => {
        if (!disposed) setError("Could not load the Gaussian renderer.");
      });
    return () => {
      disposed = true;
      viewer.current?.dispose();
      viewer.current = null;
    };
  }, [scene]);

  function select(file?: File) {
    if (!file || busy) return;
    clear();
    setMedia(undefined);
    setExample(undefined);
    const ply = /\.ply$/i.test(file.name);
    const isClip = videoMime(file);
    if (!ply && !isClip && !/^image\/(jpeg|png|webp)$/.test(file.type))
      return setError("Choose a photo, video or Gaussian PLY.");
    const limit = ply ? 84 : isClip ? videoLimit : photoLimit;
    if (file.size > limit * 1024 * 1024)
      return setError("File exceeds the " + limit + " MiB limit.");
    if (ply) setScene({ file, name: file.name.slice(0, -4) });
    else setMedia(file);
  }
  function move(side: number, index = camera) {
    setOriginal(false);
    setCamera(index);
    viewer.current?.move(side, index);
  }
  return (
    <section
      className="splats"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        select(e.dataTransfer.files[0]);
      }}
    >
      <header>
        <div>
          <h1>Gaussian splats</h1>
          <p>Explore a video or photo in 3D. Hidden surfaces may have gaps.</p>
        </div>
        {info && download && (
          <a
            className="spl-button"
            href={download}
            download={scene?.name + ".ply"}
          >
            <Download size={16} />
            Save PLY
          </a>
        )}
      </header>
      <div className="spl-grid">
        <div className="spl-stage">
          <div
            ref={host}
            className="spl-canvas"
            style={{ visibility: original ? "hidden" : "visible" }}
          />
          {source &&
            (original || !info) &&
            (video ? (
              <video
                className="spl-preview"
                aria-label="Original video"
                controls
                playsInline
                muted
                src={source}
              />
            ) : (
              <img
                className="spl-preview"
                src={source}
                alt="Source photograph"
              />
            ))}
          {!info && !source && !busy && (
            <div className="spl-empty">
              <Box size={38} />
              <h2>Start with a video or photo</h2>
              <p>Drop a clip, photo or Gaussian PLY here</p>
              <button
                className="spl-button"
                onClick={() => input.current?.click()}
              >
                <Upload size={16} />
                Choose file
              </button>
            </div>
          )}
          {busy && (
            <div role="status" className="spl-loading">
              <LoaderCircle className="spin" size={21} />
              {pending || "Preparing Gaussians…"}
              <button
                className="spl-button"
                onClick={() => {
                  clear();
                  setExample(undefined);
                }}
              >
                Cancel
              </button>
            </div>
          )}
          {info && (
            <div className="spl-toolbar" data-original={!!video && original}>
              <button onClick={() => move(-1)} aria-label="View from left">
                <ArrowLeft size={17} />
              </button>
              <button onClick={() => move(0)}>
                <RotateCcw size={15} />
                Reset view
              </button>
              <button onClick={() => move(1)} aria-label="View from right">
                <ArrowRight size={17} />
              </button>
              {source && (
                <button
                  aria-pressed={original}
                  onClick={() => setOriginal(!original)}
                >
                  <Camera size={16} />
                  {original ? "Show 3D" : "Original"}
                </button>
              )}
            </div>
          )}
        </div>
        <aside>
          <h2>Source</h2>
          <input
            ref={input}
            type="file"
            hidden
            aria-label="Choose video, photo or Gaussian PLY"
            accept="image/jpeg,image/png,image/webp,.mp4,.mov,.m4v,.webm,.avi,.ply"
            onChange={(e) => {
              select(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
          {source && !video && (
            <img className="spl-thumb" src={source} alt="" />
          )}
          {(media || scene || example) && (
            <strong>
              {example === "office"
                ? "Office walkthrough"
                : example === "attic"
                  ? "Attic"
                  : media?.name || scene?.name + ".ply"}
            </strong>
          )}
          {path && pose && (
            <div className="spl-path">
              <div>
                <b>Camera path</b>
                <span>
                  {camera + 1} / {path.length}
                </span>
              </div>
              <div>
                <button
                  aria-label="Previous camera"
                  disabled={camera === 0}
                  onClick={() => move(0, camera - 1)}
                >
                  <ChevronLeft size={17} />
                </button>
                <input
                  aria-label="Captured camera"
                  type="range"
                  min={0}
                  max={path.length - 1}
                  value={camera}
                  onChange={(e) => move(0, Number(e.target.value))}
                />
                <button
                  aria-label="Next camera"
                  disabled={camera === path.length - 1}
                  onClick={() => move(0, camera + 1)}
                >
                  <ChevronRight size={17} />
                </button>
              </div>
              <small>
                Source frame {pose.frame} · {Math.round(pose.fx)} px focal
                length
              </small>
            </div>
          )}
          <button
            className="spl-button"
            disabled={busy}
            onClick={() => input.current?.click()}
          >
            <ImagePlus size={17} />
            {media || scene ? "Change file" : "Open file"}
          </button>
          {media && !info && (
            <>
              <button
                className="spl-button spl-primary"
                disabled={!canGenerate || busy}
                onClick={() => void generate(media)}
              >
                {video ? "Build 3D scene" : "Generate 3D view"}
              </button>
              {video && (
                <p>
                  Use a slow, overlapping pass around a still scene. Up to 1,800
                  frames and 4K resolution.
                </p>
              )}
              {status && !canGenerate && (
                <p>
                  See docs/gaussian.md to enable local{" "}
                  {video ? "video fitting" : "photo prediction"}.
                </p>
              )}
            </>
          )}
          {status?.office && example !== "office" && (
            <button
              className="spl-button"
              disabled={busy}
              onClick={() => void generate(undefined, "office")}
            >
              <Film size={16} />
              Open office video example
            </button>
          )}
          {status?.example && example !== "attic" && (
            <button
              className="spl-button"
              disabled={busy}
              onClick={() => void generate()}
            >
              Open attic example
            </button>
          )}
          {error && <p role="alert">{error}</p>}
          {info ? (
            <div className="spl-meta">
              <h3>
                {info.count.toLocaleString("en-US")}{" "}
                {info.count === 1 ? "Gaussian" : "Gaussians"}
              </h3>
              <small>
                {info.width} × {info.height} px ·{" "}
                {path
                  ? path.length + " camera views"
                  : Math.round(info.focal) + " px focal length"}
              </small>
              <p>
                Drag to orbit, right-drag to pan and scroll to zoom. On
                touchscreens, use two fingers to pan or pinch.
              </p>
            </div>
          ) : (
            <p>
              MP4, MOV, WebM or AVI up to {videoLimit} MiB. JPEG, PNG or WebP up
              to {photoLimit} MiB. Open a RoboVision or SHARP PLY up to 84 MiB.
            </p>
          )}
          <footer>
            <b>
              {!status
                ? "Checking local models…"
                : status.videoReady && status.ready
                  ? "Local video and photo processing"
                  : status.videoReady
                    ? "Local video processing"
                    : status.ready
                      ? "Local photo processing"
                      : "PLY viewer only"}
            </b>
            <p>
              Static scene without physics.{" "}
              {status?.ready && (
                <>
                  SHARP photo prediction is for{" "}
                  <a
                    href="https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL"
                    target="_blank"
                    rel="noreferrer"
                  >
                    noncommercial research
                  </a>{" "}
                  only.
                </>
              )}
            </p>
          </footer>
        </aside>
      </div>
    </section>
  );
}

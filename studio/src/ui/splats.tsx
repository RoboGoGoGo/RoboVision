import { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Box,
  Camera,
  Download,
  ImagePlus,
  LoaderCircle,
  RotateCcw,
  Upload,
} from "lucide-react";
import type { SplatInfo } from "../viewer/splat-data";
import type { showSplats } from "../viewer/splat-renderer";

type Status = { ready: boolean; example: boolean; reference: boolean };
type Scene = { file: Blob; name: string };
const endpoint = "/api/gaussian";
function useUrl(blob?: Blob) {
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    if (!blob) {
      setUrl(undefined);
      return;
    }
    const src = URL.createObjectURL(blob);
    setUrl(src);
    return () => URL.revokeObjectURL(src);
  }, [blob]);
  return url;
}

export function Splats() {
  const [status, setStatus] = useState<Status>();
  const [photo, setPhoto] = useState<File>();
  const [example, setExample] = useState(false);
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
  const photoURL = useUrl(photo);
  const source =
    example && status?.reference ? "/.local/attic/reference.png" : photoURL;
  const busy = !!pending || (!!scene && !info && !error);
  function clear() {
    task.current?.abort();
    setPending("");
    setError("");
    setScene(undefined);
    setInfo(undefined);
    setOriginal(false);
  }
  async function generate(file?: File) {
    clear();
    setExample(!file);
    setPhoto(file);
    const controller = new AbortController();
    task.current = controller;
    setPending(
      file ? "Predicting depth and appearance…" : "Loading attic scene…",
    );
    try {
      const response = await fetch(
        file ? endpoint : endpoint + "?example=attic",
        {
          method: file ? "POST" : "GET",
          body: file,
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
          name: file?.name.replace(/\.[^.]+$/, "") || "attic",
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
        if (
          state.example &&
          new URLSearchParams(location.search).get("example") === "attic"
        )
          void generate();
      })
      .catch(() => {
        if (!controller.signal.aborted)
          setError(
            "Local inference unavailable. You can still open a SHARP PLY.",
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
    setPhoto(undefined);
    setExample(false);
    const ply = /\.ply$/i.test(file.name);
    if (!ply && !/^image\/(jpeg|png|webp)$/.test(file.type))
      return setError("Choose a JPEG, PNG, WebP or SHARP PLY.");
    if (file.size > (ply ? 84 : 16) * 1024 * 1024)
      return setError("File exceeds the " + (ply ? 84 : 16) + " MiB limit.");
    if (ply) setScene({ file, name: file.name.slice(0, -4) });
    else setPhoto(file);
  }
  function move(side: number) {
    setOriginal(false);
    viewer.current?.move(side);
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
          <p>
            Explore a photo from nearby viewpoints. Hidden surfaces may have
            gaps.
          </p>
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
          {source && (original || !info) && (
            <img className="spl-preview" src={source} alt="Source photograph" />
          )}
          {!info && !source && !busy && (
            <div className="spl-empty">
              <Box size={38} />
              <h2>Start with a photo or a scene</h2>
              <p>Drop a photo or SHARP PLY here</p>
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
                  setExample(false);
                }}
              >
                Cancel
              </button>
            </div>
          )}
          {info && (
            <div className="spl-toolbar">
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
            aria-label="Choose photo or SHARP PLY"
            accept="image/jpeg,image/png,image/webp,.ply"
            onChange={(e) => {
              select(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
          {source && <img className="spl-thumb" src={source} alt="" />}
          {(photo || scene || example) && (
            <strong>
              {example ? "Attic" : photo?.name || scene?.name + ".ply"}
            </strong>
          )}
          <button
            className="spl-button"
            disabled={busy}
            onClick={() => input.current?.click()}
          >
            <ImagePlus size={17} />
            {photo || scene ? "Change file" : "Open file"}
          </button>
          {photo && !info && (
            <button
              className="spl-button spl-primary"
              disabled={!status?.ready || busy}
              onClick={() => void generate(photo)}
            >
              Generate 3D view
            </button>
          )}
          {status?.example && !example && (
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
                {info.width} × {info.height} px · {Math.round(info.focal)} px
                focal length
              </small>
              <p>
                Drag to orbit, right-drag to pan and scroll to zoom. On
                touchscreens, use two fingers to pan or pinch.
              </p>
            </div>
          ) : (
            <p>
              JPEG, PNG or WebP up to 16 MiB. Open a SHARP PLY up to 84 MiB
              directly in your browser.
            </p>
          )}
          <footer>
            <b>
              {status?.ready
                ? "Local SHARP prediction"
                : status
                  ? "PLY viewer only"
                  : "Checking local model…"}
            </b>
            {status && !status.ready && (
              <p>See docs/gaussian.md to enable photo prediction.</p>
            )}
            <p>
              For{" "}
              <a
                href="https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL"
                target="_blank"
                rel="noreferrer"
              >
                noncommercial research
              </a>{" "}
              only. Static scene without physics.
            </p>
          </footer>
        </aside>
      </div>
    </section>
  );
}

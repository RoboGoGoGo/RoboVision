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
import { VideoSurvey } from "./video-survey";
import { videoMime, videoLimit, photoLimit } from "../gaussian-input";
import { openScan, type Scan } from "../viewer/hybrid-data";
import type { Layer } from "../viewer/hybrid-view";
import type { SplatInfo } from "../viewer/splat-data";
import type { showSplats } from "../viewer/splat-renderer";

const localScans = { kitchen: "Kitchen shelves", tabletop: "RGB-D tabletop" };
type Demo = "office" | "attic" | "hybrid" | keyof typeof localScans;
type Status = {
  videoReady: boolean;
  office: boolean;
  hybrid: boolean;
  kitchen: boolean;
  tabletop: boolean;
  ready: boolean;
  example: boolean;
  reference: boolean;
};
type Scene = { file: Blob; name: string; scan?: Scan };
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
  const [preview, setPreview] = useState(false);
  const [moved, setMoved] = useState(false);
  const [original, setOriginal] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const host = useRef<HTMLDivElement>(null);
  const viewer = useRef<ReturnType<typeof showSplats>>(null);
  const task = useRef<AbortController | null>(null);
  const [compare, setCompare] = useState(true);
  const [combined, setCombined] = useState(true);
  const [layer, setLayer] = useState<Layer>("Splats");
  const [selected, setSelected] = useState(0);
  const [simulating, setSimulating] = useState(false);
  const [message, setMessage] = useState("");
  const scan = scene?.scan;
  const obj = scan?.doc.objects[selected - 1];
  const gaps = obj?.next_view;
  const next = gaps?.position ? gaps : undefined;
  const bundle = useUrl(scan?.archive);
  const mesh = useUrl(scan?.glb);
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
    setSelected(0);
    setPreview(false);
    setMoved(false);
    setMessage("");
    setSimulating(false);
    setLayer("Splats");
    setInfo(undefined);
    setCamera(0);
    setOriginal(false);
  }
  async function loadArchive(blob: Blob, name: string) {
    const controller = new AbortController();
    task.current = controller;
    setPending("Checking scene geometry and camera path…");
    try {
      const scan = await openScan(blob);
      if (!controller.signal.aborted) {
        setCompare(true);
        setScene({ file: scan.ply, name, scan });
      }
    } catch {
      if (!controller.signal.aborted)
        setError("Choose an intact RoboVision scene ZIP.");
    } finally {
      if (!controller.signal.aborted) setPending("");
    }
  }
  async function generate(
    file?: File,
    demo: Demo = "attic",
    distance?: number[],
  ) {
    clear();
    setExample(file ? undefined : demo);
    const mime = file && videoMime(file);
    const hybrid = file
      ? !!mime && combined
      : demo === "hybrid" || Object.hasOwn(localScans, demo);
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
        file
          ? endpoint + (hybrid ? "?output=scene" : "")
          : endpoint + "?example=" + demo,
        {
          method: file ? "POST" : "GET",
          body: file,
          headers: mime
            ? {
                "Content-Type": mime,
                ...(distance
                  ? { "x-survey-distance": distance.join(",") }
                  : {}),
              }
            : undefined,
          signal: controller.signal,
        },
      );
      if (!response.ok)
        throw new Error(
          (await response.json()).error || "Unable to open this scene.",
        );
      const blob = await response.blob();
      if (controller.signal.aborted) return;
      const name = file?.name.replace(/\.[^.]+$/, "") || demo;
      if (hybrid) await loadArchive(blob, name);
      else setScene({ file: blob, name });
    } catch (error) {
      if (!controller.signal.aborted)
        setError(
          error instanceof Error ? error.message : "Local prediction failed.",
        );
    } finally {
      if (task.current === controller && !controller.signal.aborted)
        setPending("");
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
          (state.hybrid && demo === "hybrid") ||
          (state.kitchen && demo === "kitchen") ||
          (state.tabletop && demo === "tabletop") ||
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
            scene.scan,
            {
              selected: (id) => {
                viewer.current?.hideHints();
                setPreview(false);
                setSelected(id);
              },
              changed: (edited) => {
                setMoved(edited);
                if (edited) {
                  setPreview(false);
                  viewer.current?.hideHints();
                }
              },
              status: (text, active) => {
                setMessage(text);
                setSimulating(active);
              },
            },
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
    if (/\.zip$/i.test(file.name)) {
      void loadArchive(file, file.name.slice(0, -4));
      return;
    }
    const isClip = videoMime(file);
    if (!ply && !isClip && !/^image\/(jpeg|png|webp)$/.test(file.type))
      return setError("Choose a photo, video, Gaussian PLY or scene ZIP.");
    const limit = ply ? 84 : isClip ? videoLimit : photoLimit;
    if (file.size > limit * 1024 * 1024)
      return setError("File exceeds the " + limit + " MiB limit.");
    if (ply) setScene({ file, name: file.name.slice(0, -4) });
    else setMedia(file);
  }
  function move(side: number, index = camera) {
    setOriginal(false);
    setCamera(index);
    setPreview(false);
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
          <p>
            {scan
              ? "Compare the same camera view across splats, textured triangles and collision boxes."
              : "Explore a video or photo in 3D. Hidden surfaces may have gaps."}
          </p>
        </div>
        <div className="scan-files">
          {info && scan?.review && (
            <button
              className="spl-button"
              aria-pressed={compare}
              onClick={() => setCompare(!compare)}
            >
              {compare ? "Hide survey" : "Show survey"}
            </button>
          )}
          {info && bundle && (
            <a
              className="spl-button"
              href={bundle}
              download={scene?.name + ".zip"}
            >
              <Download size={16} />
              {scan?.review ? "Original ZIP" : "Save scene"}
            </a>
          )}
          {info && mesh && (
            <a
              className="spl-button"
              href={mesh}
              download={scene?.name + ".glb"}
            >
              GLB
            </a>
          )}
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
        </div>
      </header>
      <div
        className="spl-grid"
        data-survey={!!(info && scan?.review && compare)}
      >
        {info && scan?.review && scene && (
          <div hidden={!compare} className="vs-panel">
            <VideoSurvey
              scan={scan}
              review={scan.review}
              camera={camera}
              name={scene.name}
              layers={compare ? viewer.current?.layers : undefined}
              move={(i) => move(0, i)}
              locked={simulating}
              canRefine={!!status?.videoReady}
              rebuild={
                media && video
                  ? (distance) => void generate(media, "hybrid", distance)
                  : undefined
              }
            />
          </div>
        )}
        <div className="spl-stage">
          {scan && info && !original && (
            <div
              className="scan-layers"
              role="group"
              aria-label="Scene display"
            >
              {(["Splats", "Mesh", "Overlay", "Colliders"] as Layer[]).map(
                (mode) => (
                  <button
                    key={mode}
                    aria-pressed={layer === mode}
                    onClick={() => {
                      setLayer(mode);
                      viewer.current?.layers?.layer(mode);
                    }}
                  >
                    {mode}
                  </button>
                ),
              )}
            </div>
          )}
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
              <p>Drop a clip, photo, PLY or scene ZIP here</p>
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
          {preview && !original && (
            <button className="scan-preview-note" onClick={() => move(0)}>
              <span />
              Suggested view · gaps in cyan · return to frame
            </button>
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
            aria-label="Choose video, photo, PLY or scene ZIP"
            accept="image/jpeg,image/png,image/webp,.mp4,.mov,.m4v,.webm,.avi,.ply,.zip"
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
              {example === "office" || example === "hybrid"
                ? "Office walkthrough"
                : example === "attic"
                  ? "Attic"
                  : example
                    ? localScans[example]
                    : media?.name || scene?.name + (scan ? ".zip" : ".ply")}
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
          {scan && info && (
            <div className="scan-controls">
              <strong>{scan.doc.objects.length} tracked objects</strong>
              <small>
                {scan.doc.triangles.toLocaleString("en-US")} triangles ·{" "}
                {scan.doc.scale_source === "anchor"
                  ? "Anchored scale"
                  : "Estimated scale"}
              </small>
              {scan.doc.objects.length > 0 ? (
                <>
                  <select
                    aria-label="Tracked object"
                    value={selected}
                    disabled={simulating}
                    onChange={(e) => {
                      setOriginal(false);
                      viewer.current?.layers?.choose(Number(e.target.value));
                    }}
                  >
                    <option value={0}>Select or drag an object</option>
                    {scan.doc.objects.map((o) => (
                      <option key={o.id} value={o.id}>
                        {o.id} · {o.label} · {o.views} views
                      </option>
                    ))}
                  </select>
                  {obj && (
                    <small>
                      Box ·{" "}
                      {obj.box.half
                        .map((v) => (v * 200).toFixed(1))
                        .join(" × ")}{" "}
                      cm
                    </small>
                  )}
                  {obj?.contact && (
                    <small>
                      {obj.contact.support === null
                        ? "No local support found. Check this object before simulation."
                        : "Capture surface " +
                          (obj.contact.support + 1) +
                          " of " +
                          scan.doc.supports!.length +
                          " · " +
                          obj.contact.faces +
                          " triangles · " +
                          (1000 * Math.abs(obj.contact.gap_m!)).toFixed(1) +
                          " mm " +
                          (obj.contact.gap_m! >= 0
                            ? "base extension"
                            : "base trim")}
                    </small>
                  )}
                  {obj?.contact?.transfer_angles && (
                    <small>
                      {obj.contact.transfer_angles.length
                        ? obj.contact.transfer_angles.length +
                          " possible 18 cm landing directions"
                        : "No clear 18 cm landing observed"}{" "}
                      at capture.{" "}
                      {obj.contact.footprint_extension_m
                        ? "Support extended " +
                          (1000 * obj.contact.footprint_extension_m).toFixed(
                            1,
                          ) +
                          " mm under the object."
                        : ""}
                    </small>
                  )}
                  {gaps && (
                    <section className="scan-guide" aria-label="Next capture">
                      <strong>Next capture</strong>
                      {moved ? (
                        <small>
                          Restore the captured layout to preview suggestions.
                        </small>
                      ) : next ? (
                        <>
                          <small>
                            From frame {scan.doc.input_frames[next.reference]},{" "}
                            {next.turn
                              ? "circle " +
                                Math.abs(next.turn) +
                                "° " +
                                (next.turn > 0 ? "right" : "left")
                              : "stay on the same side"}
                            . Aim down {next.elevation}° at the object from the
                            same distance.
                          </small>
                          <small>
                            Check{" "}
                            {
                              {
                                top: "the top",
                                sides: "the sides",
                                base: "the base and support",
                                landing: "the landing area",
                              }[next.focus]
                            }
                            . This angle may reveal {next.visible} of{" "}
                            {gaps.missing} gaps in {gaps.samples} samples.
                          </small>
                          <div>
                            <button
                              className="spl-button"
                              disabled={simulating}
                              onClick={() => move(0, next.reference)}
                            >
                              Frame {scan.doc.input_frames[next.reference]}
                            </button>
                            <button
                              className="spl-button spl-primary"
                              disabled={simulating}
                              onClick={() => {
                                setOriginal(false);
                                setPreview(true);
                                setCamera(next.reference);
                                viewer.current?.preview(selected);
                              }}
                            >
                              Preview angle
                            </button>
                          </div>
                        </>
                      ) : (
                        <small>
                          {gaps.missing
                            ? "No clear new angle found for " +
                              gaps.missing +
                              " gaps. Try a wider pass."
                            : "All sampled areas have nearby geometry."}
                        </small>
                      )}
                    </section>
                  )}
                  <div>
                    <button
                      className="spl-button"
                      disabled={!obj || simulating || original}
                      onClick={() => viewer.current?.layers?.lift()}
                    >
                      Lift
                    </button>
                    <button
                      className="spl-button"
                      disabled={
                        !obj ||
                        simulating ||
                        original ||
                        !scan.doc.support ||
                        obj.contact?.support === null
                      }
                      onClick={() => void viewer.current?.layers?.drop()}
                    >
                      Drop
                    </button>
                    <button
                      className="spl-button"
                      disabled={simulating || original}
                      onClick={() => viewer.current?.layers?.reset()}
                    >
                      Restore
                    </button>
                  </div>
                  {scan.doc.support &&
                    (scan.doc.supports?.length ?? 1) === 1 && (
                      <label className="scan-check">
                        <input
                          type="checkbox"
                          defaultChecked
                          onChange={(e) =>
                            viewer.current?.layers?.fill(e.target.checked)
                          }
                        />
                        Estimate hidden support
                      </label>
                    )}
                  <p role="status">
                    {message ||
                      (scan.doc.support
                        ? "Drag to move. Drop uses RoboPhysics with fitted boxes. Other objects stay fixed."
                        : "No reliable support found. Manual movement only.")}
                  </p>
                </>
              ) : (
                <p>No objects had enough matching views to move separately.</p>
              )}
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
              {video && (
                <label className="scan-check">
                  <input
                    type="checkbox"
                    checked={combined}
                    disabled={busy}
                    onChange={(e) => setCombined(e.target.checked)}
                  />{" "}
                  Include mesh, objects and survey
                </label>
              )}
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
          {status &&
            !scan &&
            (["kitchen", "tabletop"] as const).map(
              (key) =>
                status[key] && (
                  <button
                    key={key}
                    className="spl-button"
                    disabled={busy}
                    onClick={() => void generate(undefined, key)}
                  >
                    <Film size={16} />
                    Open {localScans[key]}
                  </button>
                ),
            )}
          {status?.hybrid && !scan && (
            <button
              className="spl-button"
              disabled={busy}
              onClick={() => void generate(undefined, "hybrid")}
            >
              <Film size={16} />
              Open combined office
            </button>
          )}
          {status?.office && !status.hybrid && example !== "office" && (
            <button
              className="spl-button"
              disabled={busy}
              onClick={() => void generate(undefined, "office")}
            >
              <Film size={16} />
              Open office video example
            </button>
          )}
          {status?.example && !scan && example !== "attic" && (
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
              to {photoLimit} MiB. Open a scene ZIP or a RoboVision or SHARP
              PLY.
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
              {scan
                ? "Object boundaries are estimates. Moving parts can reveal gaps. GLB and PLY downloads preserve the original scan."
                : "Standalone splats have no physics."}{" "}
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

import { useEffect, useRef, useState } from "react";
import { Download, Plus, Crosshair, Undo2 } from "lucide-react";
import { editedArchive, openScan, type Scan } from "../viewer/hybrid-data";
import type { Evidence, Landmark, Pixel } from "../viewer/video-review";
import type { scanLayers } from "../viewer/hybrid-view";

function usePhoto(file?: Blob) {
  const [url, setUrl] = useState("");
  useEffect(() => {
    if (!file) return;
    const next = URL.createObjectURL(file);
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [file]);
  return url || undefined;
}

function CheckView({ review }: { review: Evidence }) {
  const source = usePhoto(review.comparison?.[0]);
  const render = usePhoto(review.comparison?.[1]);
  const stats = review.report.holdout;
  if (!stats)
    return (
      <p>
        All supplied views contributed to this reconstruction. There is no
        held-out comparison.
      </p>
    );
  return (
    <div className="vs-check">
      <div>
        <figure>
          <img src={source} alt="Withheld frame" />
          <figcaption>Held out · frame {stats.frame}</figcaption>
        </figure>
        <figure>
          <img src={render} alt="Predicted view" />
          <figcaption>Interpolated camera</figcaption>
        </figure>
      </div>
      <p>
        RGB error <b>{stats.rgb_mae.toFixed(3)}</b> · nearest frame{" "}
        {stats.nearest_frame} <b>{stats.nearest_rgb_mae.toFixed(3)}</b>. Lower
        is better.
      </p>
      {stats.rgb_mae >= stats.nearest_rgb_mae && (
        <p className="vs-warning">
          The nearest source frame matched at least as well. Check camera motion
          and overlap before using this scan.
        </p>
      )}
      <small>
        Measured on the original fit. Camera motion is interpolated and can
        affect this score.
      </small>
    </div>
  );
}

type Props = {
  scan: Scan;
  review: Evidence;
  camera: number;
  move: (index: number) => void;
  layers?: ReturnType<typeof scanLayers>;
  locked: boolean;
  canRefine: boolean;
  name: string;
  rebuild?: (distance: number[]) => void;
};

export function VideoSurvey({
  scan,
  review,
  camera,
  move,
  layers,
  locked,
  canRefine,
  name,
  rebuild,
}: Props) {
  const { report } = review;
  const [tracks, setTracks] = useState(report.landmarks);
  const [index, setIndex] = useState(() =>
    Math.max(
      0,
      report.landmarks.findIndex((t) => t.obs[camera]),
    ),
  );
  const [mode, setMode] = useState<"marks" | "check" | "scale">("marks");
  const [placing, setPlacing] = useState(false);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const [endpoints, setEndpoints] = useState<Pixel[]>([]);
  const [length, setLength] = useState("");
  const [other, setOther] = useState(-1);
  const [history, setHistory] = useState<
    { tracks: Landmark[]; index: number }[]
  >([]);
  const photo = usePhoto(review.photos[camera]);
  const [w, h] = report.size;
  const track = tracks[index];
  const pixel = track?.obs[camera];
  const residual = track?.errors?.[camera];
  const prediction = track?.projected?.[camera];
  const checked = tracks.filter((t) => !t.issues.length);
  const target = tracks[other];
  const distance =
    track?.xyz &&
    !track.issues.length &&
    target?.xyz &&
    !target.issues.length &&
    other !== index
      ? Math.hypot(...track.xyz.map((x, j) => x - target.xyz![j]))
      : undefined;
  useEffect(() => {
    layers?.mark(
      mode === "marks" ? track?.xyz : undefined,
      !!track?.issues.length,
    );
    return () => layers?.mark();
  }, [layers, mode, track]);
  function change(next: Landmark[], i: number) {
    setHistory((prev) => [...prev.slice(-24), { tracks, index }]);
    setIndex(i);
    setTracks(next);
  }
  function choose(i: number) {
    setIndex(i);
    setOther(-1);
    setPlacing(false);
    const indices = Object.keys(tracks[i].obs).map(Number);
    if (!tracks[i].obs[camera] && indices.length) move(indices[0]);
  }
  async function correct(p?: Pixel) {
    if (!track || pending) return;
    const obs = { ...track.obs };
    if (p) obs[camera] = p;
    else delete obs[camera];
    setPending(true);
    setError("");
    try {
      const response = await fetch("/api/survey", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ views: report.views, obs }),
      });
      const fit = await response.json();
      if (!response.ok) throw Error(fit.error);
      change(
        tracks.map((t, i) => (i === index ? { obs, ...fit } : t)),
        index,
      );
      setPlacing(false);
    } catch (e) {
      setError(String(e));
    } finally {
      setPending(false);
    }
  }
  const task = useRef<AbortController | null>(null);
  const [resultZip, setResultZip] = useState<Blob>();
  const resultUrl = usePhoto(resultZip);
  const [summary, setSummary] = useState(report.refinement);
  useEffect(() => () => task.current?.abort(), []);
  async function save(refine = false) {
    if (!layers) return;
    setError("");
    const controller = new AbortController();
    if (refine) task.current = controller;
    setPending(true);
    try {
      let zip = await editedArchive(scan, layers.placements(), tracks);
      if (refine) {
        const result = await fetch("/api/gaussian?output=scene", {
          method: "POST",
          body: zip,
          signal: controller.signal,
        });
        if (!result.ok) throw Error((await result.json()).error);
        zip = await result.blob();
        const updated = await openScan(zip);
        if (controller.signal.aborted) return;
        if (!updated.review?.report.refinement)
          throw Error("Missing refinement report");
        setSummary(updated.review.report.refinement);
        setResultZip(zip);
        return;
      }
      const link = document.createElement("a");
      link.href = URL.createObjectURL(zip);
      link.download = name + "-edited.zip";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 10000);
    } catch (e) {
      if (!task.current?.signal.aborted) setError(String(e));
    } finally {
      task.current = null;
      setPending(false);
    }
  }
  const r = Math.max(w, h) / 125;
  const point = (p: Pixel) => p.map((x) => x + 0.5).join(",");
  return (
    <div className="vs">
      <div className="vs-row">
        <div className="segments">
          {(["marks", "check", "scale"] as const).map((m) => (
            <button
              key={m}
              disabled={pending}
              aria-pressed={mode === m}
              onClick={() => {
                setMode(m);
                setPlacing(false);
                if (m === "scale") move(0);
              }}
            >
              {m === "marks"
                ? "Landmarks"
                : m === "check"
                  ? "Held-out view"
                  : "Scale"}
            </button>
          ))}
        </div>
        <button
          className="spl-button"
          disabled={!layers || pending || locked}
          onClick={() => void save()}
        >
          <Download size={15} />
          Save edits
        </button>
      </div>
      {mode === "check" ? (
        <CheckView review={review} />
      ) : (
        <>
          <div className="vs-row">
            <strong>Frame {report.frames[camera]}</strong>
            <small>
              {checked.length} of {tracks.length} landmarks passed
            </small>
          </div>
          <svg
            className="vs-photo"
            viewBox={"0 0 " + w + " " + h}
            aria-label="Survey source frame"
            onClick={(e) => {
              if (pending) return;
              const v = new DOMPoint(e.clientX, e.clientY).matrixTransform(
                e.currentTarget.getScreenCTM()!.inverse(),
              );
              const xy: Pixel = [
                Math.min(w - 1, Math.max(0, Math.floor(v.x))),
                Math.min(h - 1, Math.max(0, Math.floor(v.y))),
              ];
              if (mode === "scale") {
                if (camera === 0)
                  setEndpoints(
                    endpoints.length < 2 ? [...endpoints, xy] : [xy],
                  );
              } else if (placing) void correct(xy);
            }}
          >
            <image href={photo} width={w} height={h} />
            {mode === "scale" ? (
              camera === 0 && (
                <>
                  {endpoints.length === 2 && (
                    <polyline
                      points={endpoints.map(point).join(" ")}
                      stroke="white"
                      style={{ strokeWidth: r * 0.5 }}
                    />
                  )}
                  {endpoints.map((p, i) => (
                    <circle
                      key={i}
                      cx={p[0] + 0.5}
                      cy={p[1] + 0.5}
                      r={r}
                      fill="#ff652b"
                      stroke="white"
                    />
                  ))}
                </>
              )
            ) : (
              <>
                {tracks.map((t, i) => {
                  const p = t.obs[camera];
                  return (
                    p && (
                      <circle
                        key={i}
                        cx={p[0] + 0.5}
                        cy={p[1] + 0.5}
                        r={i === index ? r * 1.45 : r}
                        style={{ strokeWidth: r * 0.27 }}
                        fill={t.issues.length ? "#ffb53e" : "#19ecd0"}
                        stroke="#102238"
                        onClick={() => {
                          if (!placing && !pending) choose(i);
                        }}
                      >
                        <title>Point {i + 1}</title>
                      </circle>
                    )
                  );
                })}
                {prediction && pixel && (
                  <polyline
                    points={[pixel, prediction].map(point).join(" ")}
                    stroke="red"
                    style={{ strokeWidth: r * 0.55 }}
                  />
                )}
                {pixel && (
                  <circle
                    cx={pixel[0] + 0.5}
                    cy={pixel[1] + 0.5}
                    r={r * 2}
                    stroke="white"
                    fill="none"
                    style={{ strokeWidth: r * 0.5, pointerEvents: "none" }}
                  />
                )}
              </>
            )}
          </svg>
          {mode === "scale" ? (
            <>
              {camera !== 0 ? (
                <button className="spl-button" onClick={() => move(0)}>
                  Return to first frame
                </button>
              ) : (
                <>
                  <p>
                    Click both ends of a known length in this view. Choose
                    points away from depth edges.
                  </p>
                  <label className="vs-row">
                    Length in metres{" "}
                    <input
                      type="number"
                      min="0"
                      step="any"
                      placeholder="0.250"
                      value={length}
                      onChange={(e) => setLength(e.target.value)}
                    />
                  </label>
                  {endpoints.length === 2 && Number(length) > 0 && (
                    <code>
                      --distance {endpoints.flat().join(" ")} {Number(length)}
                    </code>
                  )}
                  {rebuild ? (
                    <>
                      <button
                        className="spl-button"
                        disabled={
                          locked ||
                          endpoints.length !== 2 ||
                          !(Number(length) > 0) ||
                          point(endpoints[0]) === point(endpoints[1])
                        }
                        onClick={() =>
                          rebuild([...endpoints.flat(), Number(length)])
                        }
                      >
                        Rebuild at measured scale
                      </button>
                      <small>
                        Save edits first. Rebuilding from the video starts a new
                        fit.
                      </small>
                    </>
                  ) : (
                    <small>
                      Use the distance argument with the original clip and the
                      same view settings.
                    </small>
                  )}
                </>
              )}
            </>
          ) : (
            <>
              <div className="vs-row">
                <select
                  disabled={!track || pending}
                  value={index}
                  aria-label="Survey landmark"
                  onChange={(e) => choose(Number(e.target.value))}
                >
                  {tracks.map((t, i) => (
                    <option key={i} value={i}>
                      Point {i + 1} · {Object.keys(t.obs).length} views
                      {t.issues.length ? " · Check" : ""}
                    </option>
                  ))}
                </select>
                <button
                  className="spl-button"
                  disabled={pending || tracks.length >= 96}
                  onClick={() => {
                    change(
                      [...tracks, { obs: {}, issues: ["Mark in three views"] }],
                      tracks.length,
                    );
                    setPlacing(true);
                  }}
                >
                  <Plus size={14} />
                  New point
                </button>
              </div>
              {track ? (
                <>
                  <div className="vs-frames">
                    {report.frames.map((n, i) => (
                      <button
                        key={n}
                        disabled={pending}
                        aria-pressed={i === camera}
                        data-marked={!!track.obs[i]}
                        onClick={() => move(i)}
                      >
                        {n}
                      </button>
                    ))}
                  </div>
                  <div className="vs-row">
                    <button
                      className="spl-button"
                      aria-pressed={placing}
                      disabled={pending}
                      onClick={() => setPlacing(!placing)}
                    >
                      <Crosshair size={15} />
                      {placing
                        ? "Cancel mark"
                        : pixel
                          ? "Move mark"
                          : "Place mark"}
                    </button>
                    <button
                      disabled={pending || !pixel}
                      onClick={() => void correct()}
                    >
                      Remove mark
                    </button>
                    <button
                      disabled={pending || !history.length}
                      onClick={() => {
                        const last = history.at(-1)!;
                        setIndex(last.index);
                        setTracks(last.tracks);
                        setHistory(history.slice(0, -1));
                        setPlacing(false);
                      }}
                    >
                      <Undo2 size={15} />
                      Undo
                    </button>
                  </div>
                  {pending ? (
                    <p role="status">Processing…</p>
                  ) : placing ? (
                    <p>Click the physical feature in the source frame.</p>
                  ) : (
                    <p>
                      {residual === undefined
                        ? "No fitted mark here"
                        : residual.toFixed(2) + " px residual"}
                      {track.stderr
                        ? " · " +
                          (1000 * Math.max(...track.stderr)).toFixed(1) +
                          " mm estimated uncertainty"
                        : ""}
                    </p>
                  )}
                  {track.issues.length > 0 && (
                    <p className="vs-warning">{track.issues.join(" · ")}</p>
                  )}
                  {!track.issues.length && checked.length > 1 && (
                    <label className="vs-row">
                      Measure to
                      <select
                        aria-label="Measure to"
                        value={other === index ? -1 : other}
                        onChange={(e) => setOther(Number(e.target.value))}
                      >
                        <option value={-1}>Select point</option>
                        {tracks.map(
                          (t, i) =>
                            i !== index &&
                            !t.issues.length && (
                              <option key={i} value={i}>
                                Point {i + 1}
                              </option>
                            ),
                        )}
                      </select>
                      {distance !== undefined && (
                        <b>{(distance * 1000).toFixed(1)} mm</b>
                      )}
                    </label>
                  )}
                </>
              ) : (
                <p>
                  No automatic landmarks survived. Add a point in three
                  overlapping views.
                </p>
              )}
              <small>
                {scan.doc.scale_source === "estimated"
                  ? "Lengths use estimated scale. "
                  : "Check scale against a second length. "}
                Teal points passed the checks. Amber points need review.
                Corrections refit a point against fixed cameras. Marks stay at
                the original scene position.
              </small>
            </>
          )}
        </>
      )}
      {mode === "marks" && (
        <>
          <div className="vs-row">
            <button
              className="spl-button spl-primary"
              disabled={
                !canRefine || locked || !layers || pending || checked.length < 6
              }
              onClick={() => void save(true)}
            >
              Refine geometry
            </button>
            {pending && task.current && (
              <button onClick={() => task.current?.abort()}>
                Cancel refinement
              </button>
            )}
          </div>
          <small>
            {!canRefine
              ? "Set up local video fitting to refine this scan."
              : checked.length < 6
                ? "Refinement needs six screened landmarks."
                : "Rebuild cameras and surfaces from screened marks. The new ZIP starts at capture poses. Save moved objects separately."}
          </small>
          {resultUrl && (
            <a
              className="spl-button"
              href={resultUrl}
              download={name + "-refined.zip"}
            >
              <Download size={15} />
              Download refined ZIP
            </a>
          )}
          {summary && (
            <div aria-label="Refinement result">
              <b>
                {summary === report.refinement ? "This scan" : "Latest rebuild"}{" "}
                · {summary.tracks} tracks
              </b>
              <p>
                Reprojection RMS {summary.before_px.toFixed(2)} →{" "}
                {summary.after_px.toFixed(2)} px
              </p>
              {summary.before_rgb !== undefined &&
                summary.after_rgb !== undefined && (
                  <p
                    className={
                      summary.after_rgb > summary.before_rgb ? "vs-warning" : ""
                    }
                  >
                    Held-out JPEG error {summary.before_rgb.toFixed(4)} →{" "}
                    {summary.after_rgb.toFixed(4)}
                    {summary.after_rgb > summary.before_rgb ? " · worse" : ""}
                  </p>
                )}
            </div>
          )}
        </>
      )}
      {error && <p role="alert">{error}</p>}
    </div>
  );
}

import { useEffect, useRef, useState } from "react";
import {
  Check,
  Download,
  ImagePlus,
  Plus,
  ScanLine,
  Trash2,
  Undo2,
} from "lucide-react";
import { demo, SurveyDemo } from "./survey-demo";

type Pixel = number[];
type Point = { obs: Record<string, Pixel> };
type SurveyData = {
  image_size: number[];
  focal_guess?: number;
  reference: { size_m: number[]; obs: Record<string, (Pixel | null)[]> };
  points: Record<string, Point>;
};
type Photo = { name: string; src: string };
type Mark = { frame: string; error_px: number; projected: Pixel };
type Output = {
  report: {
    solution: {
      median_px: number;
      f: number;
      stderr: Record<string, number[]>;
    };
    landmarks_m?: Record<string, number[]>;
    review: {
      frames: string[];
      blockers: string[];
      rejected_frames: Record<string, string>;
      landmarks: Record<string, { issues: string[]; marks: Mark[] }>;
      grid_marks: Mark[][];
    };
  };
  gltf: unknown;
};
const corners = ["A", "B", "C", "D"];
const examples = Object.keys(demo.reference.obs).map((id) => ({
  name: "View " + id,
  src: "",
}));

function download(name: string, data: unknown) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

function Ruler({ points }: { points: Record<string, number[]> }) {
  const names = Object.keys(points);
  const [from, setFrom] = useState(names[0]),
    [to, setTo] = useState(names[1]);
  const distance = Math.hypot(...points[from].map((v, i) => v - points[to][i]));
  return (
    <section className="sv-measure">
      <h3>3D distance</h3>
      <strong>{(distance * 1000).toFixed(1)} mm</strong>
      <div className="sv-split">
        {[from, to].map((v, i) => (
          <select
            key={i}
            value={v}
            aria-label={i ? "To landmark" : "From landmark"}
            onChange={(e) => (i ? setTo : setFrom)(e.target.value)}
          >
            {names.map((n) => (
              <option key={n}>{n}</option>
            ))}
          </select>
        ))}
      </div>
    </section>
  );
}

export function Survey() {
  const [data, setData] = useState<SurveyData>(demo);
  const [photos, setPhotos] = useState<Photo[]>(examples);
  const [frame, setFrame] = useState(0);
  const [selected, select] = useState(0);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [result, setResult] = useState<Output>();
  const [label, setLabel] = useState("");
  const [zoom, setZoom] = useState(1);
  const [history, setHistory] = useState<SurveyData[]>([]);
  const input = useRef<HTMLInputElement>(null);
  const restore = useRef<HTMLInputElement>(null);

  const id = String(frame + 1);
  const names = Object.keys(data.points);
  const labels = [...corners, ...names];
  const [width, height] = data.image_size;
  const factor = width / 960;
  const sample = photos === examples;
  const points = data.reference.obs[id];
  const pixels = [...points, ...names.map((n) => data.points[n].obs[id])];
  const review = result?.report.review;
  const grid = review?.grid_marks[0].filter((m) => m.frame === id);
  const residuals = labels.map((n, i) =>
    i < 4 ? grid?.[i] : review?.landmarks[n]?.marks.find((m) => m.frame === id),
  );
  const ready =
    photos.every(
      (_, i) => data.reference.obs[i + 1].filter(Boolean).length === 4,
    ) && data.reference.size_m.every((v) => v > 0);
  useEffect(
    () => () => {
      for (const p of photos) if (p.src) URL.revokeObjectURL(p.src);
    },
    [photos],
  );

  function replace(next: SurveyData) {
    setData(next);
    setResult(undefined);
    setMessage("");
  }
  function reset(next: SurveyData, images: Photo[]) {
    replace(next);
    setPhotos(images);
    setFrame(0);
    select(0);
    setHistory([]);
    setZoom(1);
    setLabel("");
  }
  function edit(fn: (copy: SurveyData) => void) {
    const copy = structuredClone(data);
    fn(copy);
    setHistory((h) => [...h.slice(-29), data]);
    replace(copy);
  }
  async function load(files: File[]) {
    const images: Photo[] = [];
    setBusy(true);
    try {
      if (files.length < 2 || files.length > 12)
        throw Error("Choose 2–12 photos.");
      let w = 0,
        h = 0;
      for (const file of files) {
        const image = new Image();
        image.src = URL.createObjectURL(file);
        images.push({ name: file.name, src: image.src });
        await image.decode();
        if (w && (image.naturalWidth !== w || image.naturalHeight !== h))
          throw Error("All photos must have the same dimensions.");
        w = image.naturalWidth;
        h = image.naturalHeight;
      }
      reset(
        {
          image_size: [w, h],
          reference: {
            size_m: [0, 0],
            obs: Object.fromEntries(
              images.map((_, i) => [i + 1, Array(4).fill(null)]),
            ),
          },
          points: {},
        },
        images,
      );
    } catch (err) {
      images.forEach((p) => URL.revokeObjectURL(p.src));
      setMessage(String(err));
    } finally {
      setBusy(false);
    }
  }
  async function resume(file: File) {
    try {
      if (file.size > 65536) throw Error("Choose a Studio marks file.");
      const saved = JSON.parse(await file.text());
      const { files, ...next } = saved;
      if (
        JSON.stringify(files) !== JSON.stringify(photos.map((p) => p.name)) ||
        JSON.stringify(next.image_size) !== JSON.stringify(data.image_size)
      )
        throw Error("Load the original photos in the same order first.");
      function valid(p: unknown) {
        return (
          p === null ||
          (Array.isArray(p) &&
            p.length === 2 &&
            p.every(
              (x, i) => Number.isFinite(x) && x >= 0 && x < data.image_size[i],
            ))
        );
      }
      if (
        (next.focal_guess !== undefined &&
          !Number.isFinite(next.focal_guess)) ||
        !Array.isArray(next.reference.size_m) ||
        next.reference.size_m.length !== 2 ||
        !next.reference.size_m.every(Number.isFinite) ||
        photos.some((_, i) => {
          const a = next.reference.obs[i + 1];
          return !Array.isArray(a) || a.length !== 4 || !a.every(valid);
        }) ||
        Object.values<Point>(next.points).some(
          (p) => !Object.values(p.obs).every(valid),
        )
      )
        throw Error("Invalid survey marks.");
      reset(next, photos);
    } catch (e) {
      setMessage(String(e));
    }
  }
  function mark(p?: Pixel, advance = false) {
    edit((copy) => {
      if (selected < 4) copy.reference.obs[id][selected] = p ?? null;
      else {
        const obs = copy.points[labels[selected]].obs;
        if (p) obs[id] = p;
        else delete obs[id];
      }
    });
    if (advance && !current) {
      const next = pixels.findIndex((v, i) => i > selected && !v);
      if (next >= 0) select(next);
    }
  }
  async function solve() {
    setBusy(true);
    setMessage("");
    setResult(undefined);
    try {
      const response = await fetch("/api/survey", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      });
      const body = await response.json();
      if (!response.ok) throw Error(body.error);
      setResult(body);
    } catch (e) {
      setMessage(String(e));
    } finally {
      setBusy(false);
    }
  }
  const current = pixels[selected];
  const selectedName = labels[selected];
  const xyz =
    selected >= 4 ? result?.report.landmarks_m?.[selectedName] : undefined;
  const worst =
    review &&
    Object.entries(review.landmarks)
      .flatMap(([name, point]) => point.marks.map((m) => ({ ...m, name })))
      .sort((a, b) => b.error_px - a.error_px)[0];
  return (
    <div className="sv">
      <header className="sv-head">
        <div>
          <h1>Scene survey</h1>
          <p>
            Measure a stationary object across photos with a known rectangle.
          </p>
        </div>
        <div className="sv-actions">
          <input
            hidden
            type="file"
            ref={input}
            multiple
            accept="image/jpeg,image/png,image/webp"
            onChange={(e) => {
              if (e.target.files?.length) void load([...e.target.files]);
              e.target.value = "";
            }}
          />
          <input
            hidden
            type="file"
            ref={restore}
            accept=".json"
            onChange={(e) => {
              if (e.target.files?.length) void resume(e.target.files[0]);
              e.target.value = "";
            }}
          />
          <button
            className="btn"
            disabled={busy}
            onClick={() => reset(demo, examples)}
          >
            Reset example
          </button>
          <button
            className="btn primary"
            disabled={busy}
            onClick={() => input.current?.click()}
          >
            <ImagePlus size={16} />
            Open photos
          </button>
        </div>
      </header>
      <fieldset disabled={busy} className="sv-work">
        <div className="sv-left">
          <section className="sv-card">
            <div className="sv-row sv-toolbar">
              <span>{sample ? "Synthetic example" : photos[frame].name}</span>
              <div className="sv-actions">
                <button
                  title="Undo edit"
                  aria-label="Undo edit"
                  disabled={!history.length}
                  onClick={() => {
                    replace(history[history.length - 1]);
                    setHistory(history.slice(0, -1));
                    select(0);
                  }}
                >
                  <Undo2 size={17} />
                </button>
                {[1, 2, 4].map((n) => (
                  <button
                    key={n}
                    aria-pressed={zoom === n}
                    onClick={() => setZoom(n)}
                  >
                    {n}×
                  </button>
                ))}
              </div>
            </div>
            <div className="sv-viewport">
              <svg
                role="application"
                aria-label="Place selected mark with a click. Nudge with arrow keys."
                tabIndex={0}
                style={{ width: zoom * 100 + "%" }}
                viewBox={"0 0 " + width + " " + height}
                onKeyDown={(e) => {
                  if (busy || !current) return;
                  const move: Record<string, number[]> = {
                    ArrowLeft: [-1, 0],
                    ArrowRight: [1, 0],
                    ArrowUp: [0, -1],
                    ArrowDown: [0, 1],
                  };
                  if (move[e.key]) {
                    e.preventDefault();
                    mark(
                      current.map((v, i) =>
                        Math.max(
                          0,
                          Math.min(data.image_size[i] - 1, v + move[e.key][i]),
                        ),
                      ),
                    );
                  }
                }}
                onClick={(e) => {
                  if (busy) return;
                  const svg = e.currentTarget;
                  svg.focus({ preventScroll: true });
                  const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(
                    svg.getScreenCTM()!.inverse(),
                  );
                  if (p.x >= 0 && p.y >= 0 && p.x < width && p.y < height)
                    mark([p.x, p.y], true);
                }}
              >
                {sample ? (
                  <SurveyDemo frame={frame} />
                ) : (
                  <image
                    href={photos[frame].src}
                    width={width}
                    height={height}
                  />
                )}
                {points.every(Boolean) && (
                  <polygon
                    points={points.map((p) => p?.join(",")).join(" ")}
                    fill="none"
                    stroke="#8ffbe1"
                    strokeWidth={2 * factor}
                    strokeDasharray={8 * factor}
                  />
                )}
                {pixels.map((p, i) => {
                  if (!p) return null;
                  const hit = residuals[i];
                  const r = factor / Math.sqrt(zoom);
                  const color =
                    (hit?.error_px ?? 0) > 6
                      ? "#c12b25"
                      : i === selected
                        ? "#c83d04"
                        : i < 4
                          ? "#006858"
                          : "#1e3659";
                  return (
                    <g key={i}>
                      {hit && hit.error_px > 1 && (
                        <line
                          x1={p[0]}
                          y1={p[1]}
                          x2={hit.projected[0]}
                          y2={hit.projected[1]}
                          stroke="#ff392e"
                          style={{ strokeWidth: 3 * r }}
                        />
                      )}
                      <g
                        transform={
                          "translate(" + p.join(" ") + ") scale(" + r + ")"
                        }
                      >
                        <circle
                          r={i === selected ? 9 : 6}
                          stroke="white"
                          fill={color}
                          style={{ strokeWidth: 2 }}
                        />
                        <g
                          transform={
                            "translate(" +
                            (p[0] > width - 40 * r ? -20 : 20) +
                            " " +
                            (p[1] < 40 * r ? 20 : -20) +
                            ")"
                          }
                        >
                          <circle r="14" fill={color} stroke="white" />
                          <text
                            textAnchor="middle"
                            y="5"
                            fill="white"
                            fontSize={15}
                            fontWeight={700}
                          >
                            {i < 4 ? corners[i] : i - 3}
                          </text>
                        </g>
                      </g>
                    </g>
                  );
                })}
              </svg>
            </div>
            <div className="sv-row sv-caption">
              <span>
                Placing <b>{labels[selected]}</b> · Click to set, arrow keys to
                adjust
              </span>
              <button onClick={() => mark()} disabled={!current}>
                Clear mark
              </button>
            </div>
            {xyz && result && (
              <div className="sv-row sv-details">
                <span>
                  XYZ · {xyz.map((x) => (1000 * x).toFixed(1)).join(" / ")} mm
                </span>
                <span>
                  Max axis standard error ·{" "}
                  {(
                    1000 *
                    Math.max(...result.report.solution.stderr[selectedName])
                  ).toFixed(1)}{" "}
                  mm
                </span>
              </div>
            )}
          </section>
          <div className="sv-thumbs">
            {photos.map((p, i) => (
              <button
                key={i}
                aria-pressed={i === frame}
                onClick={() => {
                  setFrame(i);
                  const missing = data.reference.obs[i + 1].findIndex(
                    (v) => !v,
                  );
                  if (missing >= 0) select(missing);
                }}
              >
                {sample ? (
                  <svg viewBox="0 0 960 640">
                    <SurveyDemo frame={i} />
                  </svg>
                ) : (
                  <img alt="" src={p.src} />
                )}
                View {i + 1}{" "}
                {review?.rejected_frames[i + 1]
                  ? " · Check"
                  : data.reference.obs[i + 1].every(Boolean) && (
                      <Check size={13} />
                    )}
              </button>
            ))}
          </div>
          <div className="sv-row sv-save">
            <small>Photos stay in this tab. Save marks before leaving.</small>
            <div className="sv-actions">
              <button onClick={() => restore.current?.click()}>
                Restore marks
              </button>
              <button
                onClick={() =>
                  download("marks.json", {
                    ...data,
                    files: photos.map((p) => p.name),
                  })
                }
              >
                <Download size={15} />
                Save marks
              </button>
            </div>
          </div>
        </div>
        <aside className="sv-card">
          <section>
            <h2>Reference rectangle</h2>
            <p>
              Mark the same corners counterclockwise in every view. Start at A
              on the support plane.
            </p>
            <div className="sv-split">
              {["AB", "BC"].map((name, i) => (
                <label key={name}>
                  {name} · metres
                  <input
                    type="number"
                    placeholder="Length"
                    min={0}
                    step="any"
                    value={data.reference.size_m[i] || ""}
                    onChange={(e) =>
                      edit((d) => {
                        d.reference.size_m[i] = Number(e.target.value);
                      })
                    }
                  />
                </label>
              ))}
            </div>
            <label>
              Focal length · px
              <input
                type="number"
                min={1}
                placeholder={
                  "Estimate · " + Math.round(0.72 * Math.max(width, height))
                }
                value={data.focal_guess ?? ""}
                onChange={(e) =>
                  edit((d) => {
                    d.focal_guess = Number(e.target.value) || undefined;
                  })
                }
              />
            </label>
            <div className="sv-corners">
              {corners.map((n, i) => (
                <button
                  key={i}
                  aria-pressed={i === selected}
                  onClick={() => select(i)}
                >
                  {n}
                  {pixels[i] && <Check size={15} />}
                </button>
              ))}
            </div>
          </section>
          <section>
            <h2>Landmarks</h2>
            <p>Choose a feature and mark it in at least two views.</p>
            {names.map((n, i) => {
              const issue = review?.landmarks[n]?.issues.join(", ");
              const hit = residuals[i + 4];
              return (
                <div key={n} className="sv-point">
                  <button
                    aria-pressed={selected === i + 4}
                    onClick={() => select(i + 4)}
                  >
                    <b>{i + 1}</b>
                    <span>
                      {n}
                      {issue && <small>{issue}</small>}
                    </span>
                    <small>
                      {hit
                        ? hit.error_px.toFixed(1) + " px"
                        : Object.keys(data.points[n].obs).length +
                          "/" +
                          photos.length}
                    </small>
                  </button>
                  <button
                    aria-label={"Delete " + n}
                    onClick={() => {
                      edit((d) => {
                        delete d.points[n];
                      });
                      select(0);
                    }}
                  >
                    <Trash2 size={15} />
                  </button>
                </div>
              );
            })}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                const name = label.trim();
                if (!name || name in data.points || corners.includes(name))
                  return setMessage("Choose a unique landmark name.");
                edit((d) => {
                  d.points[name] = { obs: {} };
                });
                select(
                  4 + Object.keys({ ...data.points, [name]: {} }).indexOf(name),
                );
                setLabel("");
              }}
            >
              <input
                maxLength={60}
                placeholder="New landmark"
                aria-label="New landmark"
                value={label}
                onChange={(e) => setLabel(e.target.value)}
              />
              <button
                className="btn"
                disabled={!label.trim() || names.length >= 32}
                aria-label="Add landmark"
              >
                <Plus size={17} />
              </button>
            </form>
          </section>
          <section aria-live="polite">
            <button
              className="btn primary sv-fit"
              disabled={!ready}
              onClick={solve}
            >
              <ScanLine size={18} />
              {busy ? "Working…" : "Solve survey"}
            </button>
            {!ready && <p>Enter two lengths and mark four corners per view.</p>}
            {result && review && (
              <>
                <div className="sv-row sv-stats">
                  <b>
                    {review.frames.length}/{photos.length} views
                  </b>
                  <span>
                    {result.report.solution.median_px.toFixed(2)} px median
                  </span>
                </div>
                {worst && worst.error_px > 1 && (
                  <button
                    className="sv-worst"
                    onClick={() => {
                      setFrame(Number(worst.frame) - 1);
                      select(labels.indexOf(worst.name));
                    }}
                  >
                    Check {worst.name} · view {worst.frame} ·{" "}
                    {worst.error_px.toFixed(1)} px
                  </button>
                )}
                {review.blockers.map((x) => (
                  <p className="sv-error" key={x}>
                    {x}
                  </p>
                ))}
                {Object.entries(review.rejected_frames).map(([f, why]) => (
                  <p className="sv-error" key={f}>
                    View {f} · {why}
                  </p>
                ))}
                {result.report.landmarks_m &&
                  Object.keys(result.report.landmarks_m).length >= 2 && (
                    <Ruler points={result.report.landmarks_m} />
                  )}
                <div className="sv-actions sv-export">
                  <button
                    onClick={() => download("survey.json", result.report)}
                  >
                    <Download size={15} />
                    Report
                  </button>
                  {Boolean(result.gltf) && (
                    <button
                      onClick={() => download("survey.gltf", result.gltf)}
                    >
                      <Download size={15} />
                      Blender glTF
                    </button>
                  )}
                </div>
              </>
            )}
          </section>
        </aside>
      </fieldset>
      {message && (
        <div className="alert" role="alert">
          {message}
          <button onClick={() => setMessage("")}>Dismiss</button>
        </div>
      )}
    </div>
  );
}

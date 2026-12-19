import { useMemo, useState, type ReactNode } from "react";
import {
  ArrowUpRight,
  Box,
  Boxes,
  Camera,
  ChevronRight,
  ChevronLeft,
  Download,
  FileJson,
  GitCompareArrows,
  Image as Picture,
  Layers3,
  Video,
} from "lucide-react";
import {
  bytes,
  changeLabel,
  collisionLabel,
  labelStatus,
  median,
  modeNames,
  percent,
  pretty,
  quality,
  type Scan,
  type ScanDetails,
  type Target,
  type Triple,
} from "../types";
import { Viewer } from "../viewer/viewer";
import { direction, type Asset } from "../viewer/geometry";
import {
  BookmarkButton,
  Busy,
  DataError,
  Dialog,
  InspectorNav,
  plural,
  Score,
  Segments,
  useDetails,
  type PageProps,
} from "./shared";
import { Footage } from "./footage";
import { Thumb } from "./thumb";

export function dimensions(size: Triple) {
  return size.map((n) => (n * 100).toFixed(1)).join(" × ") + " cm";
}
export function Specs({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="specs">
      {rows
        .filter(([, value]) => value != null && value !== "")
        .map(([title, value]) => (
          <div key={title}>
            <dt>{title}</dt>
            <dd>{value}</dd>
          </div>
        ))}
    </dl>
  );
}
export function DownloadRow({
  name,
  desc,
  href,
  filename,
  icon,
}: {
  name: string;
  desc: string;
  href: string;
  filename: string;
  icon: ReactNode;
}) {
  return (
    <a className="file-row" href={href} download={filename}>
      {icon}
      <div>
        <strong>{name}</strong>
        <small>{desc}</small>
      </div>
      <Download size={17} />
    </a>
  );
}

function ExportScan({ s, close }: { s: Scan; close: () => void }) {
  return (
    <Dialog title={s.preview ? "Preview files" : "Download scan"} close={close}>
      <p>
        {s.preview
          ? "The compact example uses a simplified mesh with vertex colors. The measurements below refer to the original reconstruction."
          : "These files belong together. Keep their original names in the same folder when reloading the scan."}
      </p>
      <div className="files">
        <DownloadRow
          href={s.model}
          filename={s.preview ? s.key + "-preview.glb" : "model.glb"}
          icon={<Box size={21} />}
          name={s.preview ? "Preview GLB" : "Visual mesh · GLB"}
          desc={
            s.preview ? "Simplified geometry" : "Y-up geometry and appearance"
          }
        />
        {s.native && (
          <DownloadRow
            href={s.native}
            filename="model.ggg"
            icon={<Boxes size={21} />}
            name="Simulation asset · GGG"
            desc="RoboAssets geometry and physical properties"
          />
        )}
        {s.json && (
          <DownloadRow
            href={s.json}
            filename="scan.json"
            icon={<FileJson size={21} />}
            name="Scan report · JSON"
            desc="Dimensions, evidence and checksums"
          />
        )}
        {s.video && (
          <DownloadRow
            href={s.video}
            filename={s.key + ".mp4"}
            icon={<Video size={21} />}
            name="Source video · MP4"
            desc="Original local clip"
          />
        )}
      </div>
    </Dialog>
  );
}
export function MatchImage({ target: t }: { target: Target }) {
  return t.overlay ? (
    t.tile === undefined ? (
      <img src={t.overlay} alt="Projected silhouette comparison" />
    ) : (
      <span
        className="match-image"
        role="img"
        aria-label="Projected silhouette comparison"
        style={{
          backgroundImage: "url(" + t.overlay + ")",
          backgroundSize: (t.tiles ?? 4) * 100 + "% 100%",
          backgroundPosition: (t.tile * 100) / ((t.tiles ?? 4) - 1) + "% 50%",
        }}
      />
    )
  ) : (
    <span className="bar-meter">
      <i style={{ width: percent(t.iou) }} />
    </span>
  );
}
function Evidence({ s, show }: { s: Scan; show: (i: number) => void }) {
  const [expanded, setExpanded] = useState(false);
  const overlays = s.targets.some((t) => t.overlay);
  const errors = s.targets.flatMap((t) => (t.error == null ? [] : [t.error]));
  return (
    <section className="evidence">
      <div className="section-line">
        <h2>Held-out frames</h2>
        {overlays && (
          <div className="legend">
            <span>Overlap</span>
            <span>Extra</span>
            <span>Missing</span>
          </div>
        )}
      </div>
      <div className="check-grid">
        {(expanded ? s.targets : s.targets.slice(0, 4)).map((t, i) => (
          <button
            key={i}
            onClick={() => show(i)}
            title={"Inspect frame " + t.frame}
          >
            <div className="match">
              <MatchImage target={t} />
            </div>
            <div className="check-label">
              Frame {t.frame}
              <strong>{percent(t.iou, 1)}</strong>
            </div>
          </button>
        ))}
      </div>
      {s.targets.length > 4 && (
        <button
          type="button"
          className="panel-link"
          aria-expanded={expanded}
          onClick={() => setExpanded(!expanded)}
        >
          {expanded
            ? "Show fewer frames"
            : "Show all " + s.targets.length + " frames"}
        </button>
      )}
      <p>
        Each frame was excluded from reconstruction. The percentage measures
        overlap between the projected model and the reference silhouette.
        {errors.length > 0 && (
          <>
            {" "}
            Median RGB error is{" "}
            <strong>{median(errors)?.toFixed(1)} / 255</strong>. Select a frame
            to check the texture.
          </>
        )}
      </p>
    </section>
  );
}
function ColorPair({ target: t }: { target: Target }) {
  return (
    <>
      {[
        { label: "Held-out photo", url: t.colors, row: 0 },
        ...(t.baseline
          ? [{ label: "Local selection", url: t.baseline.colors, row: 1 }]
          : []),
        {
          label: t.baseline ? "Texture patches" : "GLB texture",
          url: t.colors,
          row: 1,
        },
      ].map(({ label, url, row }) => (
        <figure key={label}>
          <span className="review-photo">
            <img
              src={url}
              alt={label + " of the reconstructed object"}
              style={{
                width: (t.tiles ?? 4) * 100 + "%",
                left: -(t.tile ?? 0) * 100 + "%",
                top: -row * 100 + "%",
              }}
            />
          </span>
          <figcaption>{label}</figcaption>
        </figure>
      ))}
    </>
  );
}

function CheckDialog({
  s,
  index,
  change,
  close,
  openSource,
}: {
  s: Scan;
  index: number;
  change: (i: number) => void;
  close: () => void;
  openSource: () => void;
}) {
  const t = s.targets[index];
  return (
    <Dialog
      title={"Frame " + t.frame + " · " + percent(t.iou, 1) + " IoU"}
      close={close}
    >
      {!t.colors && s.playback && s.fps && (
        <img
          className="validation-source"
          alt={"Source frame " + t.frame}
          src={s.playback + "?still=1&start=" + (t.frame / s.fps).toFixed(6)}
        />
      )}
      <div
        className={t.colors ? "review-frames" : undefined}
        data-paired={!!t.baseline}
      >
        {t.colors && <ColorPair target={t} />}
        <figure>
          <div className="match enlarged">
            <MatchImage target={t} />
          </div>
          {t.colors && <figcaption>Silhouette</figcaption>}
        </figure>
      </div>
      {t.error !== undefined && (
        <p className="review-error">
          {t.error === null ? (
            "No overlapping pixels for a color comparison."
          ) : (
            <>
              <strong>
                RGB error{" "}
                {t.baseline ? t.baseline.error.toFixed(1) + " → " : ""}
                {t.error.toFixed(1)} / 255
              </strong>
              {" · "}Mean absolute difference across{" "}
              {t.pixels?.toLocaleString("en-US")} overlapping pixels. Lower is
              better.
            </>
          )}
        </p>
      )}
      {t.overlay && (
        <p>
          Dark areas overlap. Orange shows projections outside the reference
          mask. Blue marks parts of the reference that the model missed.
        </p>
      )}
      <div className="dialog-actions">
        <div className="review-nav">
          <button
            className="icon"
            aria-label="Previous test frame"
            onClick={() =>
              change((index + s.targets.length - 1) % s.targets.length)
            }
          >
            <ChevronLeft size={18} />
          </button>
          <span aria-live="polite">
            {index + 1} of {s.targets.length}
          </span>
          <button
            className="icon"
            aria-label="Next test frame"
            onClick={() => change((index + 1) % s.targets.length)}
          >
            <ChevronRight size={18} />
          </button>
        </div>
        {s.video && (
          <button className="btn" onClick={openSource}>
            <Video size={17} />
            View in source video
          </button>
        )}
      </div>
    </Dialog>
  );
}
type Props = PageProps & { scan: Scan; neighbors: Scan[] };
function Compare({ scan: s, data, go }: Props) {
  const options = data.scans.filter(
    (a) =>
      a.id === s.id ||
      (s.sequence && a.key === s.key && a.sequence === s.sequence),
  );
  const pair = options.filter((a) => a.rgbId === s.id || a.id === s.rgbId);
  const related = pair.length === 1 ? pair[0] : undefined;
  const refined = s.rgbId ? s : related;
  const rgb = related && (s.rgbId ? related : s);
  const alternatives = options.map((a) => ({
    id: a.id,
    run: a.run,
    name: data.runs.find((r) => r.id === a.run)?.name ?? "",
    median: a.median,
    original: a.original,
    thumb: a.thumb,
  }));
  for (const b of data.benchmarks) {
    if (
      s.sequence &&
      b.scores[s.key] &&
      !data.runs.some((r) => r.mode === b.mode)
    )
      alternatives.push({
        id: "",
        run: "",
        name: modeNames[b.mode],
        median: median(b.scores[s.key]),
        original: undefined,
        thumb: undefined,
      });
  }
  return (
    <div className="compare-scans">
      <div className="compared" data-pair={!!rgb}>
        {s.original && (
          <figure>
            <div>
              <Thumb scan={s} source />
            </div>
            <figcaption>
              {s.input
                ? s.input.frame !== undefined
                  ? `Input frame ${s.input.frame}`
                  : `Input photo ${s.input.index + 1}`
                : "Source crop"}
            </figcaption>
          </figure>
        )}
        {rgb && refined ? (
          [rgb, refined].map((item, i) => (
            <figure key={item.id}>
              <div>
                <Thumb scan={item} />
              </div>
              <figcaption>
                {i ? "Refined RGB" : "RGB video"} · {percent(item.median, 1)}
              </figcaption>
            </figure>
          ))
        ) : (
          <figure>
            <div>
              <Thumb scan={s} />
            </div>
            <figcaption>
              {s.input
                ? "Textured GLB"
                : s.preview
                  ? "Reconstruction render"
                  : "Reconstruction"}
            </figcaption>
          </figure>
        )}
      </div>
      {s.input && (
        <div className="compare-results">
          <h2>
            Input silhouette overlap
            {s.input.iou !== null && ` · ${percent(s.input.iou, 1)}`}
          </h2>
          <p>
            This masked photo helped build the model. The GLB uses the same
            camera and crop. The overlap compares their silhouettes on this
            input view.
          </p>
        </div>
      )}
      {s.median !== null && (
        <div className="compare-results">
          <h2>
            Median held-out IoU
            {rgb && refined?.change !== undefined && (
              <small
                className="iou-delta"
                data-trend={
                  refined.change > 0
                    ? "up"
                    : refined.change < 0
                      ? "down"
                      : "same"
                }
                title="Refined RGB minus RGB video in percentage points"
              >
                {changeLabel(refined.change)}
              </small>
            )}
          </h2>
          {alternatives.map((a, i) => (
            <button
              key={i}
              className="compare-row"
              disabled={!a.id || a.id === s.id}
              data-selected={a.id === s.id}
              onClick={() =>
                go(
                  { run: a.run, scan: a.id, tab: "compare", grade: null },
                  { replace: true },
                )
              }
            >
              <span>
                {a.name}
                {!a.id && <small> · Report only</small>}
              </span>
              <span className="bar-meter">
                <i style={{ width: percent(a.median) }} />
              </span>
              <Score value={a.median} digits={1} />
              {a.id && a.id !== s.id ? <ChevronRight size={15} /> : <span />}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

const decisionNotes: Record<string, string> = {
  accepted: "The leading name passed the similarity, margin and voting checks.",
  ambiguous: "The two leading names scored too closely to choose.",
  weak_similarity: "The best match fell below the similarity threshold.",
  disagreement: "The leading name did not win a majority of views.",
  outside_vocabulary:
    "An object outside your list scored too close to or above the leading name.",
};

function ReviewName({
  result,
  digest,
}: {
  result: NonNullable<ScanDetails["recognition"]>;
  digest: string;
}) {
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const label = name.trim();
  const valid = !!label && !/[\p{C}\p{Z}]/u.test(label.replaceAll(" ", ""));
  const download = () => {
    if (!valid) return;
    const file = document.createElement("a");
    file.href =
      "data:application/json;charset=utf-8," +
      encodeURIComponent(
        JSON.stringify(
          {
            schema: "robovision/label-review/1",
            scan_sha256: digest,
            label,
          },
          null,
          2,
        ) + "\n",
      );
    file.download = "review-" + digest.slice(0, 12) + ".json";
    file.click();
  };
  return (
    <>
      <button className="btn review-name" onClick={() => setOpen(true)}>
        Review catalog name
      </button>
      {open && (
        <Dialog title="Review catalog name" close={() => setOpen(false)}>
          <p>
            Choose a suggestion or enter a name. Pass the downloaded JSON to{" "}
            <code>--review</code> when exporting to RoboAssets. The original
            scan and its physics stay unchanged.
          </p>
          <div className="review-choices">
            {result.candidates.map(({ label }) => (
              <button
                className="btn"
                key={label}
                onClick={() => setName(label.replaceAll("_", " "))}
              >
                {pretty(label)}
              </button>
            ))}
          </div>
          <label className="review-field">
            Catalog name
            <input
              value={name}
              maxLength={80}
              onChange={(e) => setName(e.target.value)}
              placeholder="Enter a name"
            />
          </label>
          {label && !valid && (
            <p role="alert">Use printable characters and ordinary spaces.</p>
          )}
          <div className="dialog-actions">
            <button className="quiet" onClick={() => setOpen(false)}>
              Close
            </button>
            <button
              className="btn primary"
              disabled={!valid}
              onClick={download}
            >
              <Download size={16} />
              Download review
            </button>
          </div>
        </Dialog>
      )}
    </>
  );
}

function Recognition({ d }: { d: ScanDetails }) {
  const result = d.recognition;
  if (!result) return null;
  const top = result.candidates[0];
  const count = result.votes.filter((v) => v.label === top.label).length;
  return (
    <section className="spec-block recognition">
      <h2>Object recognition</h2>
      <Specs
        rows={[
          ["Decision", labelStatus[result.source]],
          ["Top match", pretty(top.label)],
          [
            "Winning views",
            result.votes.length ? `${count} of ${result.votes.length}` : null,
          ],
          ["Cosine margin", result.margin?.toFixed(3)],
        ]}
      />
      <p>
        {result.source === "supplied"
          ? "Your label takes priority over the visual prediction. "
          : ""}
        {decisionNotes[result.decision] ?? ""}
      </p>
      <details>
        <summary>Ranked names and votes</summary>
        <p>{result.count ?? "–"} names · Mean cosine similarity</p>
        <Specs
          rows={result.candidates.map(({ label, cosine }) => [
            pretty(label),
            cosine.toFixed(3),
          ])}
        />
        {result.alternative && (
          <p>
            Best outside the list · {pretty(result.alternative.label)} (
            {result.alternative.cosine.toFixed(3)})
          </p>
        )}
        <p>{d.samples.length ? "Video frame" : "Input photo"} · Winning name</p>
        <Specs
          rows={result.votes.map((v) => [
            String(d.samples[v.index] ?? v.index + 1),
            pretty(v.label),
          ])}
        />
        <p>
          {result.model === "custom" ? "Custom model" : result.model}. Cosines
          measure similarity. They do not give a probability.
        </p>
      </details>
      {d.reportDigest && (
        <ReviewName
          key={d.reportDigest}
          result={result}
          digest={d.reportDigest}
        />
      )}
    </section>
  );
}

function ProductDetails({
  title,
  product: p,
}: {
  title: string;
  product: NonNullable<ScanDetails["product"]>;
}) {
  const chosen = p.candidates.find((row) => row.reference === p.reference);
  const pct = (n?: number | null) => (n == null ? null : percent(n, 1));
  const independent = p.pose === "independent_profile_fits";
  const assumptions = [
    p.reference && "Product identity is unverified.",
    p.warnings.includes("catalog_scale") &&
      "Size comes from the reference design.",
    p.warnings.includes("fixed_closure") && "The cap is fixed.",
    p.warnings.includes("approximated_hidden_volume") &&
      "Hidden volume is estimated.",
    p.warnings.includes("assumed_closed") && "The body is closed.",
    independent && "Each view was fitted separately.",
  ].filter(Boolean);
  return (
    <section className="spec-block recognition">
      <h2>{title}</h2>
      <Specs
        rows={[
          ["Prompt", p.prompt],
          ["RoboAssets design", p.reference],
          ["Profile match", pct(chosen?.profile)],
          ["Color agreement", pct(chosen?.color)],
          ["Before adaptation", pct(p.original)],
          ["Input mask IoU", pct(p.overlap)],
          ["Source box IoU", pct(p.sourceOverlap)],
          ["Palette", pretty(p.palette)],
          ["Metal finish kept", p.preserved.join(", ")],
          [
            "Cap diameter",
            p.stopper == null ? null : (p.stopper * 1000).toFixed(1) + " mm",
          ],
          [
            "Camera sweep",
            p.parallax == null ? null : p.parallax.toFixed(1) + "°",
          ],
          ["Heading", pretty(p.heading)],
        ]}
      />
      {!!assumptions.length && <p>{assumptions.join(" ")}</p>}
      {!!p.candidates.length && (
        <details>
          <summary>Compared designs ({p.candidates.length})</summary>
          <p>
            Ranking scores use the original designs. Projection IoU, where
            available, checks the fit in the input views. Scores do not verify
            identity.
          </p>
          <Specs
            rows={p.candidates.map((c) => [
              c.reference,
              [
                c.reference === p.reference ? "Used" : "",
                c.compatible === false ? "Size mismatch" : "",
                c.score?.toFixed(3),
                c.projection == null ? "" : pct(c.projection) + " IoU",
              ]
                .filter(Boolean)
                .join(" · "),
            ])}
          />
        </details>
      )}
    </section>
  );
}

function ScanFacts({ s, d }: { s: Scan; d: ScanDetails }) {
  const mass =
    d.mass != null
      ? d.mass >= 1
        ? d.mass.toFixed(2) + " kg"
        : (d.mass * 1000).toFixed(1) + " g"
      : null;
  return (
    <>
      {s.product && d.product && (
        <ProductDetails title={s.product} product={d.product} />
      )}
      <Recognition d={d} />
      <section className="spec-block">
        <h2>Geometry</h2>
        <Specs
          rows={[
            ["Dimensions", dimensions(s.size)],
            ["Scale", pretty(s.source)],
            ["Triangles", s.faces.toLocaleString("en-US")],
            [
              "Projected area",
              s.coverage === null ? null : percent(s.coverage, 1),
            ],
            ["Collision", collisionLabel(d.boxes)],
          ]}
        />
      </section>
      {d.texture && (
        <section className="spec-block">
          <h2>Texture</h2>
          <Specs
            rows={[
              ["Source selection", pretty(d.texture.selection)],
              ["Measured edges", d.texture.measured?.toLocaleString("en-US")],
              [
                "Camera seams",
                d.texture.before != null && d.texture.after != null
                  ? d.texture.before.toLocaleString("en-US") +
                    " → " +
                    d.texture.after.toLocaleString("en-US")
                  : null,
              ],
              [
                "Reassigned triangles",
                d.texture.changed?.toLocaleString("en-US"),
              ],
              [
                "Fallback",
                d.texture.fallback ? pretty(d.texture.fallback) : null,
              ],
            ]}
          />
        </section>
      )}
      <section className="spec-block">
        <h2>Physics</h2>
        <Specs
          rows={[
            ["Surface", pretty(d.finish)],
            ["Mass", mass],
            ["Friction", d.friction?.toFixed(2)],
            ["Mass source", mass ? pretty(d.massSource) : null],
          ]}
        />
      </section>
      <section className="spec-block">
        <h2>Capture</h2>
        <Specs
          rows={[
            ["Sequence", s.sequence],
            [
              "Input views",
              d.samples.length ? s.views + " of " + d.samples.length : s.views,
            ],
            ["Camera model", d.method?.toUpperCase()],
            [
              "Median rotation error",
              s.rotation != null ? s.rotation.toFixed(2) + "°" : null,
            ],
            ["Cloud within 5%", s.cloud === null ? null : percent(s.cloud, 1)],
            [
              "Surface within 5%",
              s.surface === null ? null : percent(s.surface, 1),
            ],
            ["Mask recovery", d.recovered ? "Used image edges" : null],
            [
              "Flat base",
              d.base ? (d.base.applied ? "Trimmed" : "Kept original") : null,
            ],
            [
              "Base check",
              d.base && !d.base.applied ? pretty(d.base.reason) : null,
            ],
            [
              "Height removed",
              d.base?.height != null
                ? (1000 * d.base.height).toFixed(1) + " mm"
                : null,
            ],
            [
              "Max support loss",
              d.base?.loss != null ? percent(d.base.loss, 2) : null,
            ],
            ["Voxel resolution", d.resolution],
            [s.preview ? "Preview file" : "Export size", bytes(s.bytes)],
          ]}
        />
      </section>
      {d.refinement && (
        <section className="spec-block refinement">
          <h2>Camera refinement</h2>
          <Specs
            rows={[
              ["Decision", d.refinement.accepted ? "Refined" : "Kept original"],
              [
                "Reason",
                d.refinement.accepted ? null : pretty(d.refinement.reason),
              ],
              ["Overlapping windows", d.refinement.windows ? "Used" : null],
              ["Feature tracks", d.refinement.tracks?.toLocaleString("en-US")],
              [
                "Initial error",
                d.refinement.before === null
                  ? null
                  : d.refinement.before.toFixed(2) + " px",
              ],
              [
                "Fit error",
                d.refinement.after === null
                  ? null
                  : d.refinement.after.toFixed(2) + " px",
              ],
              [
                "Inliers",
                d.refinement.inliers === null
                  ? null
                  : percent(d.refinement.inliers, 1),
              ],
              ["Supported views", d.refinement.views],
              [
                "Focal length",
                d.refinement.focal === null
                  ? null
                  : d.refinement.focal.toFixed(1) + " px",
              ],
            ]}
          />
        </section>
      )}
    </>
  );
}

export function ScanInspector(props: Props) {
  const { scan: s, neighbors, query, go, data } = props;
  const datasets = new Map<string, number>();
  const trainingId = s.episodeCount ? s.id : s.previousId;
  if (trainingId)
    for (const ep of data.episodes)
      if (ep.scanId === trainingId)
        datasets.set(ep.source, (datasets.get(ep.source) ?? 0) + 1);
  const { data: d, error, retry } = useDetails<ScanDetails>(s.id, s.updated);
  const [downloads, setDownloads] = useState(false);
  const check = query.test ? Number(query.test) - 1 : undefined;
  const setCheck = (i?: number) =>
    go({ test: i === undefined ? null : i + 1 }, { replace: true });
  const [frame, setFrame] = useState(0);
  const run = data.runs.find((r) => r.id === s.run);
  const index = neighbors.findIndex((n) => n.id === s.id);
  const asset = useMemo<Asset | undefined>(
    () =>
      d
        ? {
            direction: direction(s.key),
            parts: [
              {
                name: s.key,
                model: s.model,
                position: [0, 0, 0],
                yaw: 0,
                boxes: d.boxes,
              },
            ],
            first: d.first,
            cameras: d.cameras,
          }
        : undefined,
    [s.key, s.model, d],
  );
  const tab =
    query.tab === "source" && s.video
      ? "source"
      : query.tab === "compare" && s.original
        ? "compare"
        : "model";
  const tabs: [string, string, ReactNode][] = [
    ["model", "3D model", <Box size={16} key="m" />],
  ];
  if (s.video)
    tabs.push(["source", "Source video", <Video size={16} key="v" />]);
  if (s.original)
    tabs.push(["compare", "Compare", <GitCompareArrows size={16} key="c" />]);
  const fromRuns = query.return === "runs";
  const onBack = () =>
    fromRuns
      ? go(
          {
            view: "runs",
            run: s.run,
            q: query.rq,
            filter: query.rf,
            order: query.ro,
          },
          { reset: true, top: true },
        )
      : go({ scan: null, tab: null }, { top: true });
  const input = (n: number) => {
    setFrame(n);
    go({ tab: "source", test: null }, { replace: true });
  };
  return (
    <>
      <InspectorNav
        back={
          fromRuns
            ? "Run monitor"
            : query.saved
              ? "Saved scans"
              : (s.product && !query.run) ||
                  query.run === "products" ||
                  query.run === "fits"
                ? "Asset library"
                : "Scan library"
        }
        onBack={onBack}
        index={index}
        count={neighbors.length}
        onMove={(x) =>
          go({ scan: neighbors[index + x]?.id }, { replace: true, top: true })
        }
      >
        <BookmarkButton {...props} name={s.name} id={s.id} showLabel />
        <button
          className="btn primary"
          aria-label="Download scan"
          onClick={() => setDownloads(true)}
        >
          <Download size={16} />
          <span>Download</span>
        </button>
      </InspectorNav>
      <div className="detail-heading">
        <div>
          <h1>{s.name}</h1>
          <div className="subtitle">
            {s.product ?? s.category}
            <i />
            {s.product ? pretty(s.source) + " scale" : run?.name}
            {s.assetVersion && (
              <>
                <i />
                RoboAssets {s.assetVersion}
              </>
            )}
            {s.preview && (
              <>
                <i />
                Example preview
              </>
            )}
          </div>
        </div>
        {tabs.length > 1 && (
          <Segments
            options={tabs}
            value={tab}
            label="Scan view"
            onChange={(tab) =>
              go({ tab: tab === "model" ? null : tab }, { replace: true })
            }
          />
        )}
      </div>
      <div className="detail-layout">
        <div className="main-column">
          {error ? (
            <DataError retry={retry} />
          ) : !d || !asset ? (
            <Busy />
          ) : tab === "source" ? (
            <Footage key={frame} scan={s} start={frame} samples={d.samples} />
          ) : tab === "compare" ? (
            <Compare {...props} />
          ) : (
            <Viewer
              asset={asset}
              name={s.name}
              preview={s.preview}
              poster={s.thumb}
            />
          )}
          {s.targets.length > 0 && <Evidence s={s} show={setCheck} />}
          {d && !!d.samples.length && (
            <section className="evidence">
              <div className="section-line">
                <h2>Input frames</h2>
                <small>
                  {d.retained.length} of {d.samples.length} retained
                </small>
              </div>
              <div className="inputs">
                {d.samples.map((n, i) => (
                  <button
                    key={i}
                    data-retained={d.retained.includes(i)}
                    disabled={!s.video}
                    title={
                      "Frame " +
                      n +
                      (d.retained.includes(i) ? " · retained" : " · rejected") +
                      (d.agreement[i] === undefined
                        ? ""
                        : " · mask agreement " + percent(d.agreement[i], 1))
                    }
                    onClick={() => input(n)}
                  >
                    {n}
                    {d.agreement[i] !== undefined && (
                      <span className="agreement" aria-hidden="true">
                        <i style={{ width: percent(d.agreement[i]) }} />
                      </span>
                    )}
                  </button>
                ))}
              </div>
              {d.agreement.length > 0 && (
                <p>
                  Bars show mask agreement across views. Orange marks rejected
                  frames.
                </p>
              )}
            </section>
          )}
        </div>
        <aside className="inspector-panel">
          <section className="score-block">
            <div className="score-value">
              {s.product && s.median === null ? (
                <>
                  <span className="eyebrow">Source views</span>
                  <div>
                    <strong>{s.views}</strong>
                  </div>
                </>
              ) : (
                <>
                  <span className="eyebrow">
                    {s.product
                      ? "Held-out silhouette IoU"
                      : "Median silhouette IoU"}
                  </span>
                  <div>
                    <strong>{percent(s.median, 1)}</strong>
                    <span className="badge" data-grade={quality(s.median)}>
                      <i className="dot" />
                      {quality(s.median)}
                    </span>
                  </div>
                </>
              )}
            </div>
            {s.original ? (
              <button
                className="source-tile"
                aria-label="Compare source crop"
                title="Compare with the source"
                onClick={() => go({ tab: "compare" }, { replace: true })}
              >
                <Thumb scan={s} source />
                <Picture size={13} />
              </button>
            ) : (
              <Camera size={24} />
            )}
          </section>
          {Array.from(datasets, ([dataset, count]) => (
            <button
              key={dataset}
              className="panel-link"
              onClick={() =>
                go(
                  { view: "episodes", dataset, asset: trainingId },
                  { reset: true, top: true },
                )
              }
            >
              <Video size={17} /> View {plural(count, "VLA episode")}
              {trainingId !== s.id && " · earlier fit"}
              {datasets.size > 1 && " · " + pretty(dataset)}
              <ArrowUpRight size={16} />
            </button>
          ))}
          {d && <ScanFacts s={s} d={d} />}
          {!s.product && (
            <button
              className="panel-link"
              onClick={() =>
                go({ view: "runs", run: s.run }, { reset: true, top: true })
              }
            >
              <Layers3 size={17} />
              View run metrics <ArrowUpRight size={16} />
            </button>
          )}
        </aside>
      </div>
      {downloads && <ExportScan s={s} close={() => setDownloads(false)} />}
      {check !== undefined && s.targets[check] && (
        <CheckDialog
          s={s}
          index={check}
          change={setCheck}
          close={() => setCheck(undefined)}
          openSource={() => input(s.targets[check].frame)}
        />
      )}
    </>
  );
}

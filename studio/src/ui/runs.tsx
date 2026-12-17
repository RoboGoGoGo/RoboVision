import {
  ArrowUpRight,
  Box,
  Camera,
  Check,
  ChevronRight,
  Download,
  Focus,
  Layers3,
  ListFilter,
  RefreshCw,
  ScanLine,
  Video,
} from "lucide-react";
import {
  bytes,
  changeLabel,
  grades,
  median,
  modeNames,
  percent,
  pretty,
  quality,
  type Run,
  type Scan,
} from "../types";
import {
  Choice,
  Empty,
  plural,
  QueryInput,
  Score,
  type PageProps,
} from "./shared";

const states: Record<Run["state"], string> = {
  running: "Running",
  complete: "Complete",
  failed: "Failed",
  partial: "Partial",
  interrupted: "No update",
  available: "Available",
};
const icons = {
  rgb: Video,
  refined: ScanLine,
  calibrated: Focus,
  masks: Layers3,
  local: Box,
};
const notes = {
  rgb: "Camera poses and foreground masks estimated from RGB video.",
  refined:
    "RGB with feature tracking, camera refinement and a second check for weak masks.",
  calibrated: "Reference camera poses with estimated foreground masks.",
  masks: "Reference camera poses and reference foreground masks.",
  local: "Local scan exports without a benchmark protocol.",
};
const counts = (scores: number[], limit: number) =>
  scores.filter((s) => s >= limit).length;
function RunTile({
  run: r,
  open,
  selected,
}: {
  run: Run;
  open: () => void;
  selected: boolean;
}) {
  const value = median(r.testScores);
  const Icon = icons[r.mode];
  const tone = ["complete", "available"].includes(r.state)
    ? "ok"
    : r.state === "failed"
      ? "issue"
      : "pending";
  const processed = r.evaluated ?? r.completed + r.failed.length;
  return (
    <button
      className="run-tile"
      onClick={open}
      aria-pressed={selected}
      title={"Monitor " + r.name}
    >
      <span className="tile-title">
        <Icon size={19} />
        {r.name}
        <span className={"badge " + tone}>
          <i className="dot" />
          {states[r.state]}
        </span>
      </span>
      <span className="tile-stats">
        <span>
          <small>{r.example ? "Sample previews" : "Scans"}</small>
          <strong>
            {r.completed}
            {!!r.expected && <span> / {r.expected}</span>}
          </strong>
        </span>
        <span>
          <small>Median IoU</small>
          <strong>{percent(value, 1)}</strong>
        </span>
        <span>
          <small>Frames ≥ 50%</small>
          <strong>
            {r.testScores.length ? counts(r.testScores, 0.5) : "—"}
            {!!r.testScores.length && <span> / {r.testScores.length}</span>}
          </strong>
        </span>
      </span>
      {r.expected !== null && (
        <span className="bar-meter">
          <i
            style={{
              width: percent(Math.min(1, processed / Math.max(1, r.expected))),
            }}
          />
        </span>
      )}
      <span className="tile-caption">
        <span>
          {r.active
            ? pretty(r.active) + (r.state === "failed" ? " · stopped" : "")
            : r.updated
              ? new Date(r.updated).toLocaleString(undefined, {
                  month: "short",
                  day: "numeric",
                  hour: "2-digit",
                  minute: "2-digit",
                })
              : "Published example"}
        </span>
        <span>{bytes(r.bytes)}</span>
      </span>
    </button>
  );
}
function Comparison({
  run,
  data,
  go,
}: Pick<PageProps, "data" | "go"> & { run: Run }) {
  const rows = data.benchmarks.length
    ? data.benchmarks.map((b) => ({
        name: modeNames[b.mode],
        value: median(Object.values(b.scores).flat()),
        id: data.runs.find((r) => r.mode === b.mode)?.id,
      }))
    : data.runs.map((r) => ({
        name: r.name,
        value: median(r.testScores),
        id: r.id,
      }));
  return (
    <section className="panel summary-pane">
      <div className="section-line">
        <h2>Run comparison</h2>
        <small>Median frame IoU</small>
      </div>
      <div className="mini-chart">
        {rows.map((r, i) => (
          <button
            key={i}
            className="measure"
            aria-pressed={r.id === run.id}
            disabled={!r.id}
            onClick={() => go({ run: r.id, filter: null, q: null })}
            title={r.id ? "Open " + r.name : "Published scores only"}
          >
            <span>{r.name}</span>
            <span className="bar-meter">
              <i style={{ width: percent(r.value ?? 0) }} />
            </span>
            <strong>{percent(r.value, 1)}</strong>
          </button>
        ))}
      </div>
      <p>
        {data.benchmarks.length
          ? "The example includes scores for all methods and 3D previews for both RGB runs."
          : notes[run.mode]}
      </p>
    </section>
  );
}
function Distribution({
  scans,
  filter,
  change,
}: {
  scans: Scan[];
  filter: string;
  change: (s: string) => void;
}) {
  const groups = grades.map((g) => ({
    grade: g,
    count: scans.filter((s) => quality(s.median) === g).length,
  }));
  return (
    <section className="panel summary-pane">
      <div className="section-line">
        <h2>Scan quality</h2>
        <small>Median IoU per scan</small>
      </div>
      <div className="dist-meter" aria-hidden="true">
        {groups.map((g) => (
          <span
            key={g.grade}
            style={{ flexGrow: g.count }}
            data-grade={g.grade}
          />
        ))}
      </div>
      <div className="dist-list">
        {groups
          .filter((g) => g.grade !== "Unscored" || g.count)
          .map(({ grade: g, count }) => (
            <button
              key={g}
              data-grade={g}
              aria-pressed={filter === g}
              onClick={() => change(filter === g ? "" : g)}
            >
              <span>
                <i className="dot" />
                {g}
              </span>
              <strong>{count}</strong>
            </button>
          ))}
      </div>
      <p>Strong ≥ 75% · Fair 50% to under 75% · Needs review below 50%</p>
    </section>
  );
}

const byChange = (direction: number) => (a: Scan, b: Scan) => {
  if (a.change === undefined || b.change === undefined)
    return Number(a.change === undefined) - Number(b.change === undefined);
  return direction * (a.change - b.change);
};
const error = (s: Scan) =>
  median(s.targets.flatMap((t) => (t.error == null ? [] : [t.error])));
const sorter: Record<string, (a: Scan, b: Scan) => number> = {
  color: (a, b) => (error(b) ?? -1) - (error(a) ?? -1),
  gains: byChange(-1),
  drops: byChange(1),
  weakest: (a, b) => (a.median ?? 2) - (b.median ?? 2),
  best: (a, b) => (b.median ?? -1) - (a.median ?? -1),
  alpha: (a, b) => a.name.localeCompare(b.name),
  newest: (a, b) => b.updated - a.updated,
};
function Results({
  scans,
  run,
  go,
  query: q,
}: { scans: Scan[]; run: Run } & Pick<PageProps, "go" | "query">) {
  const filter = q.filter ?? "",
    term = (q.q ?? "").toLowerCase().trim();
  const paired = scans.filter((s) => s.change !== undefined);
  const canCompare = paired.length > 0;
  const hasColor = scans.some((s) => error(s) !== null);
  const sort =
    Object.hasOwn(sorter, q.order) &&
    (q.order !== "color" || hasColor) &&
    (canCompare || !["gains", "drops"].includes(q.order))
      ? q.order
      : "weakest";
  const items = scans
    .filter(
      (s) =>
        (!filter || quality(s.median) === filter) &&
        [s.name, s.key, s.category, s.sequence ?? ""]
          .join(" ")
          .toLowerCase()
          .includes(term),
    )
    .sort(sorter[sort]);
  return (
    <section className="panel results">
      <div className="section-line">
        <h2>
          {run.name} <small>· {plural(items.length, "scan")}</small>
        </h2>
        <div className="table-tools">
          <QueryInput
            value={q.q ?? ""}
            label="Search results…"
            onChange={(q) => go({ q }, { replace: true })}
          />
          <Choice
            label="Scan quality"
            value={filter}
            options={[
              ["", "All scores"],
              ...grades.map<[string, string]>((g) => [g, g]),
            ]}
            onChange={(filter) => go({ filter })}
          />
          <Choice
            value={sort}
            label="Sort results"
            options={[
              ["weakest", "Lowest IoU"],
              ["best", "Highest IoU"],
              ...(hasColor
                ? [["color", "Highest RGB error"] as [string, string]]
                : []),
              ...(canCompare
                ? ([
                    ["drops", "Largest drop"],
                    ["gains", "Largest gain"],
                  ] as [string, string][])
                : []),
              ["newest", "Most recent"],
              ["alpha", "Name A–Z"],
            ]}
            onChange={(order) => go({ order })}
            icon={<ListFilter size={16} />}
          />
        </div>
      </div>
      {sort === "color" && (
        <div className="change-legend">
          <span>Median RGB error on overlapping pixels · 0–255</span>
          <span>Lower is better</span>
        </div>
      )}
      {canCompare && sort !== "color" && (
        <div className="change-legend">
          <span>Compared with RGB video</span>
          <b data-trend="up">
            {paired.filter((s) => s.change! > 0).length} improved
          </b>
          <b>{paired.filter((s) => s.change === 0).length} unchanged</b>
          <b data-trend="down">
            {paired.filter((s) => s.change! < 0).length} declined
          </b>
          <span>pp = percentage points</span>
        </div>
      )}
      {run.failed.length > 0 && (
        <div className="failures">
          <b>{plural(run.failed.length, "failed scan")}</b>
          {run.failed.map((s) => pretty(s)).join(", ")}
        </div>
      )}
      {items.length ? (
        <div className="result-table">
          <div className="table-head">
            <span>Scan</span>
            <span>Input views</span>
            <span>Test frames</span>
            <span>Cloud within 5%</span>
            <span>Rotation error</span>
            <span>{sort === "color" ? "RGB error" : "Median IoU"}</span>
            <span />
          </div>
          {items.map((s) => (
            <button
              className="result-row"
              key={s.id}
              onClick={() =>
                go(
                  {
                    scan: s.id,
                    run: s.run,
                    return: "runs",
                    grade: filter,
                    rq: q.q,
                    rf: filter,
                    ro: sort,
                    q: q.q,
                    sort:
                      sort === "weakest"
                        ? "low"
                        : sort === "best"
                          ? "high"
                          : sort === "newest"
                            ? "recent"
                            : "name",
                  },
                  { reset: true, top: true },
                )
              }
            >
              <span className="table-id">
                <span className="tiny-thumb">
                  {s.thumb ? (
                    <img src={s.thumb} alt="" loading="lazy" />
                  ) : (
                    <Camera size={16} />
                  )}
                </span>
                <span>
                  {s.name}
                  <small>{s.sequence ?? s.category}</small>
                </span>
              </span>
              <span>{s.views}</span>
              <span className="test-scores">
                {s.targets.length
                  ? s.targets.map((t) => (
                      <span
                        key={t.frame}
                        data-grade={quality(t.iou)}
                        title={"Frame " + t.frame + " · " + percent(t.iou, 1)}
                      >
                        {percent(t.iou)}
                      </span>
                    ))
                  : "—"}
              </span>
              <span>{percent(s.cloud, 1)}</span>
              <span>
                {s.rotation !== null ? s.rotation.toFixed(2) + "°" : "—"}
              </span>
              <span className="result-value">
                {sort === "color" ? (
                  <>
                    <strong>{error(s)?.toFixed(1) ?? "—"}</strong>
                    <small>{percent(s.median, 1)} IoU</small>
                  </>
                ) : (
                  <Score value={s.median} digits={1} />
                )}
                {sort !== "color" &&
                  s.change !== undefined &&
                  s.change !== 0 && (
                    <small data-trend={s.change > 0 ? "up" : "down"}>
                      {changeLabel(s.change)}
                    </small>
                  )}
              </span>
              <ChevronRight size={16} />
            </button>
          ))}
        </div>
      ) : (
        <Empty
          title={
            term || filter ? "No matching scans" : "Waiting for scan exports"
          }
          caption={
            term || filter
              ? "Try a different filter or search term."
              : "The monitor will show results as local files appear."
          }
          action={term || filter ? "Reset filters" : undefined}
          onClick={() => go({ q: null, filter: null })}
        />
      )}
    </section>
  );
}

export function Runs(props: PageProps) {
  const { data, query: q, go, live, loading, refresh, checked } = props;
  const run =
    data.runs.find((r) => r.id === q.run) ??
    data.runs.find((r) => r.state === "running") ??
    data.runs[0];
  const scans = data.scans.filter((s) => s.run === run?.id);
  return (
    <>
      <div className="title-row">
        <h1>Run monitor</h1>
        <div className="tool-row">
          <small>
            {!live
              ? "Updates paused"
              : checked
                ? "Checked " + checked.toLocaleTimeString()
                : "Checking files"}
          </small>
          <button className="btn" disabled={loading} onClick={refresh}>
            <RefreshCw size={16} className={loading ? "spin" : ""} />
            Refresh
          </button>
        </div>
      </div>
      {run ? (
        <div className="run-layout">
          <div className="run-tiles" data-count={data.runs.length}>
            {data.runs.map((r) => (
              <RunTile
                key={r.id}
                run={r}
                selected={run.id === r.id}
                open={() => go({ run: r.id, filter: null, q: null })}
              />
            ))}
          </div>
          {run.state === "interrupted" && (
            <p className="alert">
              No progress update for over two minutes. The evaluator may still
              be processing a long clip.
            </p>
          )}
          {run.state === "failed" && (
            <p className="alert">
              This run has failures. Check the evaluator output before
              continuing.
            </p>
          )}
          <div className="run-heading">
            <h2>{run.name}</h2>
            <div className="tool-row">
              {run.evaluated !== null && (
                <small>
                  <Check size={15} />
                  {run.evaluated} evaluated
                </small>
              )}
              {run.scores && (
                <a
                  href={run.scores}
                  download={run.example ? "uco3d.json" : "scores.json"}
                  className="btn"
                >
                  <Download size={15} />
                  Scores
                </a>
              )}
              <button
                className="btn"
                onClick={() => go({ run: run.id }, { reset: true, top: true })}
              >
                Open library
                <ArrowUpRight size={16} />
              </button>
            </div>
          </div>
          <div className="run-charts">
            <Distribution
              scans={scans}
              change={(filter) => go({ filter })}
              filter={q.filter}
            />
            <Comparison run={run} data={data} go={go} />
          </div>
          <Results run={run} scans={scans} go={go} query={q} />
        </div>
      ) : (
        <Empty
          title="No runs found"
          caption="Point ROBOVISION_RUNS at an existing local output directory."
        />
      )}
    </>
  );
}

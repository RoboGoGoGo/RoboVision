import { useMemo } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Box,
  CircleCheck,
  Download,
  TriangleAlert,
} from "lucide-react";
import {
  matchModes,
  pretty,
  percent,
  type MatchMode,
  type MatchPair,
  type MatchReport,
  type Triple,
} from "../types";
import { Viewer } from "../viewer/viewer";
import type { Asset } from "../viewer/geometry";
import { Choice, Empty, Segments, href, type PageProps } from "./shared";

const modes = {
  clip_size: "CLIP + size",
  clip: "CLIP",
  track: "Video track + CLIP",
  visual_size: "Visual + size",
  visual: "Visual only",
};
const mm = (size: Triple) =>
  size.map((n) => Math.round(n * 1000)).join(" × ") + " mm";
const defaultMode = (pair: MatchPair) =>
  pair.choices.clip_size ? "clip_size" : "clip";
function Status({ ok }: { ok: boolean }) {
  const Icon = ok ? CircleCheck : TriangleAlert;
  return (
    <span className={"match-status " + (ok ? "correct" : "miss")}>
      <Icon size={14} aria-hidden="true" />
      {ok ? "Type matched" : "Wrong type"}
    </span>
  );
}

type ReviewProps = PageProps & {
  report: MatchReport;
  pair: MatchPair;
  title: string;
};
function Review({ report, pair, title, go, query: q }: ReviewProps) {
  const mode =
    matchModes.find((m) => m === q.mode && pair.choices[m]) ??
    defaultMode(pair);
  const ranked = pair.choices[mode]!;
  const name = ranked.includes(q.design) ? q.design : ranked[0];
  const design = report.assets[name];
  const tested = name === pair.candidate;
  const asset = useMemo<Asset>(
    () => ({
      parts: [
        { name, model: design.model, position: [0, 0, 0], boxes: [], yaw: 0 },
      ],
    }),
    [name, design.model],
  );
  return (
    <>
      <div className="inspect-nav">
        <button
          className="back"
          onClick={() =>
            go(
              {
                match: null,
                design: null,
                mode: q.from || null,
                from: null,
                angle: null,
              },
              { top: true },
            )
          }
        >
          <ArrowLeft size={17} /> All matches
        </button>
        {pair.scanId && (
          <a className="btn" href={href({}, { scan: pair.scanId })}>
            Open fitted asset <ArrowRight size={15} />
          </a>
        )}
      </div>
      <div className="match-heading">
        <h1>{title}</h1>
        <div className="match-tools">
          {tested && (
            <Segments
              label="Candidate view"
              value={q.angle === "nearest" ? "nearest" : "model"}
              options={[
                ["model", "Interactive 3D"],
                ["nearest", "Nearest view"],
              ]}
              onChange={(angle) => go({ angle }, { replace: true })}
            />
          )}

          <Choice
            label="Matching method"
            value={mode}
            options={matchModes
              .filter((m) => pair.choices[m])
              .map((m) => [m, modes[m]])}
            onChange={(mode) =>
              go({ mode, design: null, angle: null }, { replace: true })
            }
          />
        </div>
      </div>
      <div className="match-inspect">
        <div className="match-source">
          <span>Source crop</span>
          <img src={pair.source} alt={"Masked source for " + title} />
          {pair.size && (
            <small>
              Prior fit
              <br />
              {mm(pair.size)}
            </small>
          )}
        </div>
        <div className="match-model">
          {tested && q.angle === "nearest" ? (
            <div className="match-projection">
              <img
                src={pair.projection}
                alt={"Closest indexed view of " + pretty(name)}
              />
            </div>
          ) : (
            <Viewer asset={asset} name={pretty(name)} poster={design.thumb} />
          )}
        </div>
        <aside className="match-options">
          <h2>Ranked candidates</h2>
          {ranked.map((n, i) => (
            <button
              key={n}
              aria-pressed={name === n}
              onClick={() => go({ design: n, angle: null }, { replace: true })}
            >
              <span>{i + 1}</span>
              <img src={report.assets[n].thumb} alt="" />
              <span>
                {pretty(n)}
                <small>{pretty(report.assets[n].family)}</small>
              </span>
            </button>
          ))}
        </aside>
      </div>
      <div className="match-footer">
        <div>
          <h2>
            {pretty(name)} <Status ok={pair.expected.includes(name)} />
          </h2>
          <p>{mm(design.size)} · Catalog dimensions</p>
          {tested && (
            <p>
              Normalized silhouette IoU {percent(pair.overlap, 1)}
              {pair.steps > 0 &&
                " · Stability check " +
                  (pair.stable ? "passed" : "failed") +
                  " over " +
                  pair.steps +
                  " steps"}
            </p>
          )}
          {!tested && (
            <p>Alternative design · No simulation check for this selection</p>
          )}
        </div>
        <div className="match-downloads">
          <a className="btn" href={design.model} download={name + ".glb"}>
            <Download size={15} /> GLB
          </a>
          <a className="btn" href={design.native} download={name + ".ggg"}>
            <Download size={15} /> GGG
          </a>
        </div>
      </div>
      <p className="match-note">
        Type checks use the product categories listed for this evaluation. A
        stable model can still be the wrong product.
      </p>
    </>
  );
}

export function Matches(props: PageProps) {
  const { data, query: q, go } = props;
  const report = q.report
    ? data.matches.find((r) => r.id === q.report)
    : data.matches[0];
  if (!report)
    return (
      <Empty
        title="No match report available"
        caption="Run the catalog evaluation in a local Studio results folder."
        action="Return to Library"
        onClick={() => go({}, { reset: true })}
      />
    );
  const title = (pair: MatchPair) =>
    data.scans.find((s) => s.id === pair.scanId)?.name ?? pretty(pair.key);
  if (q.match) {
    const pair = report.pairs.find((p) => p.key === q.match);
    return pair ? (
      <Review {...props} report={report} pair={pair} title={title(pair)} />
    ) : (
      <Empty
        title="Match unavailable"
        action="Show all matches"
        onClick={() => go({ view: "matches" }, { reset: true })}
      />
    );
  }
  const mode = matchModes.find((m) => m === q.mode);
  const items = report.pairs.flatMap((pair) => {
    const method: MatchMode = mode ?? defaultMode(pair);
    const choices = pair.choices[method];
    if (!choices) return [];
    const rank = choices.findIndex((n) => pair.expected.includes(n));
    return [{ pair, method, rank, design: report.assets[choices[0]] }];
  });
  const correct = items.filter((x) => x.rank === 0).length;
  const inside = items.filter((x) => x.rank >= 0).length;
  const misses = q.filter === "miss";
  return (
    <section className="matches">
      <div className="title-row">
        <div>
          <h1>Asset matches</h1>
          <p>
            {report.designs.toLocaleString("en-US")} designs · {report.families}{" "}
            families · Candidate review
          </p>
        </div>
        <div className="match-tools">
          {data.matches.length > 1 && (
            <Choice
              label="Evaluation"
              options={data.matches.map((r) => [r.id, r.name])}
              value={report.id}
              onChange={(report) =>
                go({ view: "matches", report }, { reset: true })
              }
            />
          )}
          <Choice
            label="Matching method"
            value={mode ?? ""}
            options={[
              ["", "CLIP + size if available"],
              ...matchModes
                .filter((m) => report.pairs.some((p) => p.choices[m]))
                .map((m): [string, string] => [m, modes[m]]),
            ]}
            onChange={(mode) => go({ mode, filter: null })}
          />
        </div>
      </div>
      <div className="match-summary">
        <span role="status">
          <b>
            {correct} of {items.length}
          </b>{" "}
          first choices matched the type · <b>{inside}</b> in the top five
        </span>
        <Segments
          label="Filter matches"
          value={misses ? "miss" : "all"}
          options={[
            ["all", "All " + items.length],
            ["miss", "Wrong type " + (items.length - correct)],
          ]}
          onChange={(filter) => go({ filter })}
        />
      </div>
      <div className="match-grid">
        {items
          .filter((x) => !misses || x.rank !== 0)
          .map(({ pair, method, rank, design }) => {
            const patch = {
              report: report.id,
              match: pair.key,
              from: mode,
              mode: method,
            };
            return (
              <a
                className="match-tile"
                key={pair.key}
                href={href(q, patch)}
                onClick={(e) => {
                  if (e.ctrlKey || e.metaKey || e.shiftKey) return;
                  e.preventDefault();
                  go(patch, { top: true });
                }}
              >
                <div className="match-caption">
                  <h2>{title(pair)}</h2>
                  <Status ok={rank === 0} />
                </div>
                <div className="match-pair">
                  <div>
                    <img
                      src={pair.source}
                      alt={"Source crop of " + title(pair)}
                    />
                    <span>Source</span>
                  </div>
                  <ArrowRight size={26} aria-hidden="true" />
                  <div>
                    <img src={design.thumb} alt={pretty(design.name)} />
                    <span>First choice</span>
                  </div>
                </div>
                <div className="match-caption">
                  <div>
                    <b>{pretty(design.name)}</b>
                    <small>
                      {modes[method]}
                      {rank > 0
                        ? " · Correct type at #" + (rank + 1)
                        : rank < 0
                          ? " · Outside top five"
                          : ""}
                    </small>
                  </div>
                  <span className="match-open">
                    <Box size={16} /> Inspect
                  </span>
                </div>
              </a>
            );
          })}
      </div>
      {misses && correct === items.length && (
        <Empty
          title="No wrong first choices"
          action="Show all"
          onClick={() => go({ filter: null })}
        />
      )}
    </section>
  );
}

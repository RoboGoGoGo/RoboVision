import { useState } from "react";
import {
  Camera,
  CheckCircle2,
  Clock3,
  Download,
  FileWarning,
  Film,
  MessageSquare,
  Play,
  Video,
} from "lucide-react";
import {
  duration,
  episodeSelection,
  pretty,
  type Episode,
  type EpisodeDetails,
} from "../types";
import {
  Busy,
  Choice,
  DataError,
  Empty,
  InspectorNav,
  plural,
  QueryInput,
  Segments,
  useDetails,
  type PageProps,
} from "./shared";
import { Player } from "./episode-player";
import { Signals } from "./signals";
import { Specs } from "./scan";

const sourceName = (s: string) =>
  /^droid_\d+$/i.test(s) ? pretty(s).toUpperCase() : pretty(s);
const windows = (ep: Episode, horizon: number) =>
  ep.controls && ep.instruction.trim()
    ? Math.max(0, ep.stepCount - horizon)
    : 0;
function ClipCard({
  ep,
  asset,
  open,
}: {
  ep: Episode;
  asset?: string;
  open: () => void;
}) {
  return (
    <button
      className="clip-card panel"
      onClick={open}
      title={"Open " + ep.name}
    >
      <div className="clip-photo">
        {ep.thumb ? (
          <img src={ep.thumb} alt="" loading="lazy" />
        ) : (
          <Film size={36} />
        )}
        <span>
          <Play size={11} fill="currentColor" />
          {duration(ep.seconds)}
        </span>
      </div>
      <div className="clip-label">
        <span className="clip-heading">
          <strong>{ep.name}</strong>
          <small>
            <Camera size={14} />
            {ep.cameras}
          </small>
        </span>
        {ep.instruction.trim() ? (
          <span className="instruction" title={ep.instruction}>
            {ep.instruction}
          </span>
        ) : (
          <span className="missing">
            <FileWarning size={15} />
            Missing instruction
          </span>
        )}
        <small>
          {plural(ep.stepCount, "frame")} · {asset ?? sourceName(ep.source)}
        </small>
      </div>
    </button>
  );
}
function Review({
  ep,
  d,
  initialHorizon,
}: {
  ep: Episode;
  d: EpisodeDetails;
  initialHorizon: number;
}) {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [camera, setCamera] = useState(0);
  const [horizon, setHorizon] = useState(initialHorizon);
  const labelled = !!ep.instruction.trim();
  const count = windows(ep, horizon);
  const start = d.times?.[step] ?? step / ep.fps;
  return (
    <>
      <div className="detail-heading">
        <div>
          <h1>{ep.name}</h1>
          <div className="subtitle">
            {sourceName(ep.source)}
            <i />
            {plural(ep.stepCount, "frame")}
            <i />
            {plural(ep.cameras, "camera")}
            {ep.example && (
              <>
                <i />
                Example preview
              </>
            )}
          </div>
        </div>
        <span className={"badge " + (labelled ? "ok" : "pending")}>
          {labelled ? (
            <>
              <CheckCircle2 size={14} />
              Instruction present
            </>
          ) : (
            <>
              <FileWarning size={14} />
              Missing instruction
            </>
          )}
        </span>
      </div>
      <div className="detail-layout episode-layout">
        <div className="main-column">
          <Player
            ep={ep}
            d={d}
            step={step}
            update={setStep}
            camera={camera}
            changeCamera={setCamera}
            playing={playing}
            setPlaying={setPlaying}
          />
          <Signals
            d={d}
            step={step}
            seek={(i) => {
              setPlaying(false);
              setStep(i);
            }}
          />
        </div>
        <aside className="inspector-panel episode-info">
          <section className="instruction-box">
            <h2>
              <MessageSquare size={17} />
              Instruction
            </h2>
            <p>
              {labelled
                ? ep.instruction
                : "No instruction was recorded. This episode is excluded from language-conditioned training windows."}
            </p>
          </section>
          <section className="spec-block">
            <h2>Observation</h2>
            <Specs
              rows={[
                ["Step", step],
                ["Elapsed", start.toFixed(3) + " s"],
                ["Frame rate", Number(ep.fps.toFixed(2)) + " fps"],
                ["State channels", ep.width],
                ["Action channels", ep.controls],
                ["Commands per step", ep.controls ? d.commandsPerStep : null],
                ["Controller", d.controller ? pretty(d.controller) : null],
                [
                  "Next action",
                  !ep.controls
                    ? "Unavailable"
                    : step === ep.stepCount - 1
                      ? "Terminal step"
                      : "Recorded",
                ],
              ]}
            />
          </section>
          <section className="spec-block">
            <div className="section-line">
              <h2>Training windows</h2>
              <Choice
                label="Window horizon"
                value={String(horizon)}
                onChange={(v) => setHorizon(Number(v))}
                options={[1, 2, 4, 8, 16, 32].map((n) => [
                  String(n),
                  plural(n, "interval"),
                ])}
              />
            </div>
            <div className="window-count">
              {count.toLocaleString("en-US")} <small>valid starts</small>
            </div>
            <p>
              {!labelled
                ? "Requires a verified instruction."
                : !ep.controls
                  ? "No action supervision is available."
                  : step < count
                    ? "This window includes " +
                      plural(horizon * d.commandsPerStep, "command") +
                      " between steps " +
                      step +
                      " and " +
                      (step + horizon) +
                      "."
                    : "Too few future observations for a complete window at this step."}
            </p>
          </section>
        </aside>
      </div>
    </>
  );
}
function EpisodeInspector({
  ep,
  items,
  asset,
  go,
  horizon,
}: { ep: Episode; asset?: string; items: Episode[]; horizon: number } & Pick<
  PageProps,
  "go"
>) {
  const { data, error, retry } = useDetails<EpisodeDetails>(ep.id);
  const at = items.indexOf(ep);
  return (
    <>
      <InspectorNav
        back="VLA data"
        index={at}
        count={items.length}
        onBack={() => go({ episode: null, dataset: ep.source }, { top: true })}
        onMove={(delta) =>
          go({ episode: items[at + delta].id }, { replace: true, top: true })
        }
      >
        {asset && (
          <button
            className="btn"
            onClick={() => go({ scan: ep.scanId }, { reset: true, top: true })}
          >
            {asset}
          </button>
        )}
        {ep.json && (
          <a href={ep.json} download="episode.json" className="btn primary">
            <Download size={15} />
            Manifest
          </a>
        )}
      </InspectorNav>
      {data ? (
        <Review ep={ep} d={data} initialHorizon={horizon} />
      ) : error ? (
        <DataError retry={retry} />
      ) : (
        <Busy>Opening episode…</Busy>
      )}
    </>
  );
}

export function Episodes({ data, query: q, go }: PageProps) {
  const {
    sources,
    source,
    assets,
    dataset: subset,
    items,
    episode: ep,
  } = episodeSelection(data, q);
  const linked = assets.size > 0;
  const nLabels = subset.filter((e) => e.instruction.trim()).length;
  const steps = subset.reduce((total, e) => total + e.stepCount, 0);
  const horizon = [1, 2, 4, 8, 16, 32].includes(Number(q.horizon))
    ? Number(q.horizon)
    : 8;
  const total = subset.reduce((sum, ep) => sum + windows(ep, horizon), 0);
  if (q.episode) {
    return ep ? (
      <EpisodeInspector
        horizon={horizon}
        key={ep.id}
        ep={ep}
        asset={ep.scanId && assets.get(ep.scanId)}
        items={items.includes(ep) ? items : subset}
        go={go}
      />
    ) : (
      <Empty
        title="Episode unavailable"
        action="View episodes"
        onClick={() => go({ view: "episodes" }, { reset: true })}
      />
    );
  }
  return (
    <>
      <div className="title-row">
        <h1>VLA data</h1>
        <div className="search-actions">
          <QueryInput
            label={
              linked
                ? "Search assets or instructions…"
                : "Search episodes or instructions…"
            }
            value={q.q ?? ""}
            onChange={(q) => go({ q }, { replace: true })}
          />
          {sources.length > 0 && (
            <Choice
              className="select-outline"
              label="Episode source"
              value={source}
              options={sources.map((v) => [v, sourceName(v)])}
              onChange={(dataset) =>
                go({ dataset, asset: null, q: null, filter: null })
              }
            />
          )}
        </div>
      </div>
      {!linked && (
        <div className="episode-metrics panel">
          <div>
            <span>
              <Film size={16} />
              Episodes
            </span>
            <b>{subset.length.toLocaleString("en-US")}</b>
          </div>
          <div>
            <span>
              <Video size={16} />
              Observations
            </span>
            <b>{steps.toLocaleString("en-US")}</b>
          </div>
          <div>
            <span>
              <MessageSquare size={16} />
              With instructions
            </span>
            <b>
              {nLabels} <small>/ {subset.length}</small>
            </b>
          </div>
          <div>
            <span>
              <Clock3 size={16} />
              Training windows
            </span>
            <div className="inline-count">
              <b>{total.toLocaleString("en-US")}</b>
              <Choice
                label="Window horizon"
                value={String(horizon)}
                options={[1, 2, 4, 8, 16, 32].map((n) => [
                  String(n),
                  "H = " + n,
                ])}
                onChange={(horizon) => go({ horizon })}
              />
            </div>
          </div>
        </div>
      )}
      <div className="library-toolbar">
        <div className="result-count" role="status">
          <strong>
            {plural(items.length, linked ? "simulated episode" : "episode")}
          </strong>
          {linked
            ? " · " +
              plural(
                items.reduce((total, e) => total + windows(e, 1), 0),
                "labeled action",
              )
            : " in " + (source ? sourceName(source) : "local data")}
        </div>
        {linked && (
          <Choice
            label="Training asset"
            className="select-outline"
            value={q.asset ?? ""}
            options={[["", "All assets"], ...assets]}
            onChange={(asset) => go({ asset, dataset: source })}
          />
        )}
        {(!linked || q.filter || nLabels < subset.length) && (
          <Segments
            label="Language instructions"
            value={q.filter ?? "all"}
            options={[
              ["all", "All"],
              ["present", "With instruction"],
              ["missing", "Missing instruction"],
            ]}
            onChange={(filter) =>
              go({ filter: filter === "all" ? null : filter })
            }
          />
        )}
      </div>
      {items.length ? (
        <div className="clip-grid">
          {items.map((ep) => (
            <ClipCard
              ep={ep}
              key={ep.id}
              asset={ep.scanId && assets.get(ep.scanId)}
              open={() =>
                go({ episode: ep.id, dataset: source }, { top: true })
              }
            />
          ))}
        </div>
      ) : (
        <Empty
          title="No matching episodes"
          caption="Search by instruction or choose another source."
          action="Reset filters"
          onClick={() => go({ q: null, asset: null, filter: null })}
        />
      )}
    </>
  );
}

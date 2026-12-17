import { useMemo, useState } from "react";
import type { EpisodeDetails } from "../types";
import { Choice, Segments } from "./shared";

function decimals(n: number) {
  return Math.abs(n) > 1000 ? n.toPrecision(5) : n.toFixed(4);
}
function Plot({
  values,
  index,
  last,
  seek,
  kind,
}: {
  values: number[];
  index: number;
  last: number;
  seek: (value: number) => void;
  kind: string;
}) {
  const series = useMemo(() => {
    let low = Infinity,
      high = -Infinity;
    for (const v of values) {
      low = Math.min(v, low);
      high = Math.max(v, high);
    }
    const delta = high - low;
    const y = (v: number) => (delta ? 109 - ((v - low) * 98) / delta : 60);
    const x = (i: number) => Math.min(i / Math.max(1, last), 1) * 800;
    const points = values
      .map((v, i) => x(i).toFixed(2) + "," + y(v).toFixed(2))
      .join(" ");
    return { low, high, points, x, y };
  }, [values, last]);
  const cursor = series.x(index);
  const current = values[index];
  return (
    <div className={"plot " + kind}>
      <div className="ticks">
        <span>{decimals(series.high)}</span>
        <span>{decimals(series.low)}</span>
      </div>
      <div className="plot-main">
        <svg
          viewBox="0 0 800 120"
          preserveAspectRatio="none"
          role="img"
          aria-label={
            kind +
            " signal from " +
            series.low.toFixed(4) +
            " to " +
            series.high.toFixed(4)
          }
        >
          {[11, 60, 109].map((y) => (
            <line
              key={y}
              x1={0}
              x2={800}
              y1={y}
              y2={y}
              stroke="#e3e8ef"
              strokeDasharray={y === 60 ? "5 4" : undefined}
            />
          ))}
          <polyline
            points={series.points}
            stroke="currentColor"
            strokeWidth="1.9"
            strokeLinejoin="round"
            vectorEffect="non-scaling-stroke"
            fill="none"
          />
          <line
            x1={cursor}
            x2={cursor}
            y1={0}
            y2={120}
            stroke="#22334a"
            strokeWidth="1.3"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
        {current !== undefined && (
          <i
            style={{
              left: cursor / 8 + "%",
              top: series.y(current) / 1.2 + "%",
            }}
          />
        )}
        <input
          type="range"
          aria-label="Signal position"
          min={0}
          max={last}
          value={index}
          step={1}
          onChange={(e) => seek(Number(e.target.value))}
        />
      </div>
    </div>
  );
}

export function Signals({
  d,
  step,
  seek,
}: {
  d: EpisodeDetails;
  step: number;
  seek: (n: number) => void;
}) {
  const [kind, setKind] = useState<"action" | "state">(
    d.actions.length ? "action" : "state",
  );
  const [channel, setChannel] = useState(0);
  const [offset, setOffset] = useState(0);
  const action = kind === "action";
  const names = action ? d.actionNames : d.stateNames;
  const stride = action ? d.commandsPerStep : 1;
  const matrix = action ? d.actions : d.states;
  const index =
    step * stride + (action && step < d.states.length - 1 ? offset : 0);
  const values = useMemo(
    () => matrix.map((row) => row[channel]),
    [matrix, channel],
  );
  if (!names.length)
    return (
      <div className="evidence">
        <h2>Observations only</h2>
        <p>
          This episode has no recorded controls. Studio leaves action and state
          values empty.
        </p>
      </div>
    );
  return (
    <section className="evidence signals" aria-label="Recorded signals">
      <div className="section-line">
        <h2>Signals</h2>
        <Segments
          label="Signal type"
          value={kind}
          options={
            [
              ["action", "Actions"],
              ["state", "State"],
            ] as const
          }
          onChange={(v) => {
            setChannel(0);
            setKind(v);
          }}
        />
      </div>
      <div className="values">
        {names.map((name, i) => (
          <button
            key={i}
            aria-pressed={i === channel}
            onClick={() => setChannel(i)}
            title={name}
          >
            <small>{name}</small>
            <b>
              {matrix[index]?.[i] !== undefined
                ? decimals(matrix[index][i])
                : "—"}
            </b>
          </button>
        ))}
      </div>
      <div className="timeline-heading">
        <span>{names[channel]}</span>
        {action && step === d.states.length - 1 ? (
          <small>Terminal observation · no next action</small>
        ) : stride > 1 ? (
          <Choice
            value={String(offset)}
            label="Command within interval"
            options={Array.from({ length: stride }, (_, i) => [
              String(i),
              "Command " + (i + 1) + " / " + stride,
            ])}
            onChange={(v) => setOffset(Number(v))}
          />
        ) : (
          <small>Step {step}</small>
        )}
      </div>
      <Plot
        values={values}
        index={index}
        last={(d.states.length - 1) * stride}
        seek={(i) => {
          if (action) setOffset(i % stride);
          seek(Math.floor(i / stride));
        }}
        kind={kind}
      />
      <div className="timeline-footer">
        <span>Start</span>
        <span>Drag the graph to seek</span>
        <span>End</span>
      </div>
    </section>
  );
}

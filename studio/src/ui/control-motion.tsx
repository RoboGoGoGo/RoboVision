import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Pause, Play } from "lucide-react";
import type { DiscoveryDetails, Indicator, JointTrack } from "../types";

export function usePlayback(d: DiscoveryDetails) {
  const [frame, setFrame] = useState(0);
  const [playing, play] = useState(false);
  const [speed, setSpeed] = useState(1);
  const current = useRef(frame);
  current.current = frame;
  const end = d.times.length - 1;
  useEffect(() => {
    if (!playing) return;
    let previous = performance.now();
    let at = current.current === end ? 0 : current.current;
    let elapsed = d.times[at];
    let request = 0;
    setFrame(at);
    const run = (t: number) => {
      elapsed += (Math.max(0, t - previous) * speed) / 1000;
      previous = t;
      const before = at;
      while (at < end && d.times[at + 1] <= elapsed) at++;
      if (at !== before) setFrame(at);
      if (at === end) play(false);
      else request = requestAnimationFrame(run);
    };
    request = requestAnimationFrame(run);
    return () => cancelAnimationFrame(request);
  }, [playing, d, end, speed]);
  function seek(t: number) {
    play(false);
    setFrame(Math.min(end, Math.max(0, t)));
  }
  return { frame, end, playing, play, seek, speed, setSpeed };
}

function trace(series: (number | null)[]) {
  const path: string[] = [];
  let draw = false;
  const last = Math.max(1, series.length - 1);
  for (const [i, value] of series.entries()) {
    if (value === null) {
      draw = false;
      continue;
    }
    path.push(
      (draw ? "L" : "M") +
        ((1000 * i) / last).toFixed(2) +
        " " +
        (58 - 52 * value).toFixed(2),
    );
    draw = true;
  }
  return path.join(" ");
}
export function Motion({
  d,
  player,
  control,
  output,
  model,
}: {
  d: DiscoveryDetails;
  player: ReturnType<typeof usePlayback>;
  control: JointTrack;
  output?: Indicator;
  model: Record<string, number>[];
}) {
  const { frame, end, playing, play, seek, speed, setSpeed } = player;
  const [joint, level, prediction] = useMemo(
    () => [
      trace(
        control.positions.map((q) => (q === null ? null : q / control.travel)),
      ),
      output ? trace(output.levels) : "",
      output ? trace(model.map((frame) => frame[output.name])) : "",
    ],
    [control, output, model],
  );
  const fraction = (100 * frame) / Math.max(end, 1);
  const split = output && d.split !== null ? (100 * d.split) / end : undefined;
  const steps = d.events.filter((e) => e.joint === control.name);
  const next = steps.find((e) => e.end > frame)?.end;
  const prev = steps.filter((e) => e.end < frame).at(-1)?.end;
  return (
    <div className="motion-scrub">
      <div className="motion-legend">
        <span className="motion-input">Travel</span>
        {output && (
          <>
            <span className="motion-level">Observed</span>
            <span className="motion-model">Predicted</span>
          </>
        )}
        {split !== undefined && (
          <button
            className="motion-jump"
            onClick={() => seek(d.split!)}
            title="Go to first held-out frame"
          >
            {frame >= d.split! ? "Held out" : "Fit"} <ChevronRight size={13} />
          </button>
        )}
      </div>
      <div className="motion-plot">
        {split !== undefined && (
          <div className="motion-test" style={{ left: split + "%" }} />
        )}
        <svg
          viewBox="0 0 1000 64"
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          <path className="motion-grid" d="M0 6H1000 M0 32H1000 M0 58H1000" />
          <path className="motion-input" d={joint} />
          {output && (
            <>
              <path className="motion-level" d={level} />
              <path className="motion-model" d={prediction} />
            </>
          )}
        </svg>
        <div className="motion-cursor" style={{ left: fraction + "%" }} />
        <input
          aria-label="Recording frame"
          type="range"
          min={0}
          max={end}
          value={frame}
          aria-valuetext={
            "Frame " +
            d.originalFrames[frame] +
            ", " +
            d.times[frame].toFixed(2) +
            " seconds"
          }
          onChange={(e) => seek(e.target.valueAsNumber)}
        />
      </div>
      <div className="motion-transport">
        <button
          disabled={frame === 0}
          onClick={() => seek(frame - 1)}
          aria-label="Previous frame"
          title="Previous frame"
        >
          <ChevronLeft size={19} />
        </button>
        <button
          className="motion-play"
          aria-label={playing ? "Pause recording" : "Play recording"}
          onClick={() => play(!playing)}
        >
          {playing ? (
            <Pause size={15} fill="currentColor" />
          ) : (
            <Play size={15} fill="currentColor" />
          )}
        </button>
        <button
          disabled={frame === end}
          onClick={() => seek(frame + 1)}
          aria-label="Next frame"
          title="Next frame"
        >
          <ChevronRight size={19} />
        </button>
        <span
          className="motion-time"
          title={
            d.timing === "recorded" ? "From source timestamps" : "Playback time"
          }
        >
          {d.times[frame].toFixed(2)}
          <span> / {d.times[end].toFixed(2)} s</span>
        </span>
        <span className="motion-frame">Frame {d.originalFrames[frame]}</span>
        <select
          aria-label="Replay speed"
          value={speed}
          onChange={(e) => setSpeed(Number(e.target.value))}
        >
          {[0.25, 0.5, 1, 2].map((v) => (
            <option key={v} value={v}>
              {v}×
            </option>
          ))}
        </select>
        {steps.length > 0 && (
          <div className="motion-events">
            <button
              aria-label="Previous stop"
              title="Previous stop"
              disabled={prev === undefined}
              onClick={() => seek(prev!)}
            >
              <ChevronLeft size={15} />
            </button>
            Stops
            <button
              aria-label="Next stop"
              title="Next stop"
              disabled={next === undefined}
              onClick={() => seek(next!)}
            >
              <ChevronRight size={15} />
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

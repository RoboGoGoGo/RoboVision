import { useEffect, useRef, useState } from "react";
import { Pause, Play, StepBack, StepForward } from "lucide-react";
import { duration, type Scan } from "../types";
import { Empty } from "./shared";

export function Footage({
  scan,
  start,
  samples,
}: {
  scan: Scan;
  start: number;
  samples: number[];
}) {
  const fps = scan.fps ?? 0;
  const end = samples.at(-1) ?? 0;
  const [frame, setFrame] = useState(start);
  const [origin, setOrigin] = useState(start);
  const [playing, setPlaying] = useState(false);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const native = useRef<HTMLVideoElement>(null);
  const preview = !!scan.playback && fps > 0 && end > 0;
  const seek = (n: number) => {
    setPlaying(false);
    setFrame(Math.max(0, Math.min(n, end)));
  };
  useEffect(() => {
    const t = setTimeout(() => {
      if (!playing) setOrigin(frame);
    }, 90);
    return () => clearTimeout(t);
  }, [frame, playing]);
  const source = scan.playback + "?start=" + (origin / fps).toFixed(6);
  if (failed)
    return (
      <div className="source-fallback">
        {scan.original && (
          <img src={scan.original} alt={"Foreground of " + scan.name} />
        )}
        <Empty
          problem
          title="Video preview unavailable"
          caption="This browser may need a different codec. Configure ROBOVISION_FFMPEG for a local WebM preview or open the MP4 in a video player."
          action="Try again"
          onClick={() => {
            setFailed(false);
            setPlaying(false);
            setAttempt((a) => a + 1);
          }}
        />
      </div>
    );
  if (!preview)
    return (
      <div className="footage">
        <video
          ref={native}
          controls
          preload="metadata"
          playsInline
          aria-label="Source video"
          src={scan.video}
          onLoadedMetadata={() => {
            if (fps && native.current) native.current.currentTime = start / fps;
          }}
          onError={() => setFailed(true)}
        />
      </div>
    );
  return (
    <div className="footage" key={attempt}>
      {playing ? (
        <video
          key={source}
          muted
          autoPlay
          playsInline
          aria-label="Source video"
          src={source}
          onTimeUpdate={(e) =>
            setFrame(
              Math.min(
                end,
                origin + Math.round(e.currentTarget.currentTime * fps),
              ),
            )
          }
          onEnded={() => seek(end)}
          onError={() => setFailed(true)}
        />
      ) : (
        <img
          alt={"Source frame " + origin}
          src={source + "&still=1"}
          onError={() => setFailed(true)}
        />
      )}
      <div className="transport">
        <button
          className="icon"
          aria-label={playing ? "Pause source" : "Play source"}
          onClick={() => {
            if (playing) seek(frame);
            else {
              setOrigin(frame >= end ? 0 : frame);
              setPlaying(true);
            }
          }}
        >
          {playing ? (
            <Pause size={18} />
          ) : (
            <Play size={18} fill="currentColor" />
          )}
        </button>
        <button
          className="icon"
          aria-label="Previous frame"
          disabled={frame <= 0}
          onClick={() => seek(frame - 1)}
        >
          <StepBack size={16} />
        </button>
        <button
          className="icon"
          aria-label="Next frame"
          disabled={frame >= end}
          onClick={() => seek(frame + 1)}
        >
          <StepForward size={16} />
        </button>
        <time>{duration(frame / fps)}</time>
        <input
          type="range"
          aria-label="Source frame"
          value={frame}
          min={0}
          max={end}
          step={1}
          onChange={(e) => seek(Number(e.target.value))}
        />
        <time>{duration(end / fps)}</time>
        <span>Frame {frame}</span>
      </div>
    </div>
  );
}

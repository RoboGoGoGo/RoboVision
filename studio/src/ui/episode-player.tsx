import { useEffect, useRef, useState } from "react";
import {
  Camera,
  Pause,
  Play,
  RotateCcw,
  StepBack,
  StepForward,
} from "lucide-react";
import { duration, pretty, type Episode, type EpisodeDetails } from "../types";
import { Busy, Choice, Empty, editing } from "./shared";

type PlayerProps = {
  ep: Episode;
  d: EpisodeDetails;
  step: number;
  update: (s: number) => void;
  camera: number;
  changeCamera: (i: number) => void;
  playing: boolean;
  setPlaying: (b: boolean) => void;
};
type Clip = EpisodeDetails["streams"][number];
const cameraName = (name: string) =>
  pretty(name.replace("_image", "").replace(/_left$/, ""));
function VideoClip({
  ep,
  clip,
  step,
  playing,
  setPlaying,
  update,
  speed,
}: { clip: Clip; speed: number } & Pick<
  PlayerProps,
  "ep" | "step" | "playing" | "setPlaying" | "update"
>) {
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");
  const [retry, setRetry] = useState(0);
  const current = useRef(step);
  const motion = useRef(playing);
  useEffect(() => {
    const el = video.current!,
      panel = canvas.current!,
      ctx = panel.getContext("2d");
    let callback = 0;
    let first = true;
    const fail = () => {
      setState("error");
      setPlaying(false);
    };
    const draw = (time: number) => {
      if (el.seeking || el.readyState < 2 || !ctx) return;
      const i = Math.round((time - clip.start) * ep.fps);
      // Never paint neighboring episodes from a shared shard, even during seeks.
      if (i < 0 || time < clip.start - 0.5 / ep.fps) return;
      if (i >= ep.stepCount || time >= clip.stop) {
        el.pause();
        setPlaying(false);
        update(ep.stepCount - 1);
        return;
      }
      if (!motion.current && i !== current.current) return;
      if (panel.width !== el.videoWidth || panel.height !== el.videoHeight) {
        panel.width = el.videoWidth;
        panel.height = el.videoHeight;
      }
      ctx.drawImage(el, 0, 0);
      panel.dataset.frame = String(i);
      if (first) {
        first = false;
        setState("ready");
      }
      if (motion.current) {
        current.current = i;
        update(i);
        if (i === ep.stepCount - 1) {
          el.pause();
          setPlaying(false);
        }
      }
    };
    const seek = () => {
      if (
        !Number.isFinite(el.duration) ||
        el.duration + 1 / ep.fps < clip.stop
      ) {
        fail();
        return;
      }
      el.currentTime = clip.start + (current.current + 0.15) / ep.fps;
    };
    const ready = () => {
      draw(el.currentTime);
      if (motion.current) void el.play().catch(() => setPlaying(false));
    };
    const hasFrame = typeof el.requestVideoFrameCallback === "function";
    const frame: VideoFrameRequestCallback = (_, info) => {
      callback = el.requestVideoFrameCallback(frame);
      draw(info.mediaTime);
    };
    const fallback = () => {
      if (!hasFrame && motion.current) draw(el.currentTime);
    };
    const ended = () => setPlaying(false);
    el.addEventListener("loadedmetadata", seek);
    el.addEventListener("seeked", ready);
    el.addEventListener("timeupdate", fallback);
    el.addEventListener("ended", ended);
    el.addEventListener("error", fail);
    setState("loading");
    el.src = clip.url;
    if (hasFrame) callback = el.requestVideoFrameCallback(frame);
    return () => {
      el.removeEventListener("loadedmetadata", seek);
      el.removeEventListener("seeked", ready);
      el.removeEventListener("timeupdate", fallback);
      el.removeEventListener("ended", ended);
      el.removeEventListener("error", fail);
      if (hasFrame) el.cancelVideoFrameCallback(callback);
      el.pause();
      el.removeAttribute("src");
      el.load();
    };
  }, [clip, ep.stepCount, ep.fps, retry, update, setPlaying]);
  useEffect(() => {
    const el = video.current!;
    const previous = motion.current;
    const jumped = step !== current.current;
    current.current = step;
    motion.current = playing;
    el.playbackRate = speed;
    if (!playing) {
      el.pause();
      if (
        el.readyState >= 1 &&
        (previous ||
          Math.round((el.currentTime - clip.start) * ep.fps) !== step)
      )
        el.currentTime = clip.start + (step + 0.15) / ep.fps;
    } else if (!previous && el.readyState >= 1) {
      if (jumped || el.currentTime >= clip.stop)
        el.currentTime = clip.start + (step + 0.15) / ep.fps;
      else if (!el.seeking) void el.play().catch(() => setPlaying(false));
    }
  }, [step, playing, clip, ep.fps, speed, setPlaying]);
  return (
    <>
      <video
        className="clip-decoder"
        ref={video}
        aria-hidden
        muted
        playsInline
        preload="metadata"
      />
      <canvas
        ref={canvas}
        style={{ visibility: state === "ready" ? "visible" : "hidden" }}
        aria-label={"Camera view from " + clip.name}
      />
      {state === "loading" && <Busy>Seeking camera…</Busy>}
      {state === "error" && (
        <Empty
          problem
          title="Camera unavailable"
          caption="Check the local video and browser codec support. The recorded controls remain available."
          action="Retry"
          onClick={() => setRetry((n) => n + 1)}
        />
      )}
    </>
  );
}

function ImageSequence({
  d,
  camera,
  step,
  speed,
  playing,
  setPlaying,
  update,
}: Pick<
  PlayerProps,
  "d" | "step" | "camera" | "playing" | "setPlaying" | "update"
> & {
  speed: number;
}) {
  const [failed, setFailed] = useState(false);
  const sheet = d.streams[camera]?.sheet;
  const side = Math.ceil(Math.sqrt(d.states.length));
  const frame = useRef(step);
  useEffect(() => {
    frame.current = step;
  }, [step]);
  useEffect(() => {
    if (!playing || !d.times) return;
    const times = d.times;
    const start = performance.now();
    const first = times[frame.current];
    let i = frame.current,
      id = 0;
    const tick = (now: number) => {
      const time = first + speed * (now - start) * 0.001;
      while (i + 1 < times.length && times[i + 1] <= time) i++;
      if (i !== frame.current) update(i);
      if (i === times.length - 1) setPlaying(false);
      else id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [d.times, speed, playing, setPlaying, update]);
  return (
    <>
      <div className={sheet ? "episode-sheet" : "episode-image"}>
        <img
          style={
            sheet
              ? {
                  position: "absolute",
                  width: side * 100 + "%",
                  maxWidth: "none",
                  left: -(step % side) * 100 + "%",
                  top: -Math.floor(step / side) * 100 + "%",
                }
              : { width: "100%", height: "100%", objectFit: "contain" }
          }
          src={sheet ?? d.images?.[step]}
          alt={"Observation " + step}
          onLoad={() => setFailed(false)}
          onError={() => {
            setFailed(true);
            setPlaying(false);
          }}
        />
      </div>
      {failed && (
        <span className="image-failure">Missing observation {step}</span>
      )}
    </>
  );
}

export function Player(props: PlayerProps) {
  const { ep, d, step, playing, setPlaying, update, camera, changeCamera } =
    props;
  const [speed, setSpeed] = useState(1);
  const last = ep.stepCount - 1;
  const seek = (n: number) => {
    setPlaying(false);
    update(Math.max(0, Math.min(last, n)));
  };
  const toggle = () => {
    if (!playing && step === last) update(0);
    setPlaying(!playing);
  };
  useEffect(() => {
    const keydown = (e: KeyboardEvent) => {
      if (
        e.altKey ||
        e.ctrlKey ||
        e.metaKey ||
        editing(e.target) ||
        e.target instanceof HTMLButtonElement ||
        e.target instanceof HTMLAnchorElement
      )
        return;
      if (e.code === "Space") {
        e.preventDefault();
        toggle();
      }
      if (e.key === "," || e.key === ".") {
        e.preventDefault();
        seek(step + (e.key === "." ? 1 : -1));
      }
    };
    window.addEventListener("keydown", keydown);
    return () => window.removeEventListener("keydown", keydown);
  });
  const time = d.times?.[step] ?? step / ep.fps;
  return (
    <section className="player" aria-label="Episode player">
      <div className="camera-bar">
        <div>
          <Camera size={17} />
          {d.streams.length > 1 ? (
            <Choice
              label="Camera"
              value={String(camera)}
              options={d.streams.map((c, i) => [String(i), cameraName(c.name)])}
              onChange={(i) => {
                setPlaying(false);
                changeCamera(Number(i));
              }}
            />
          ) : (
            <span>{d.streams[0]?.name ?? "Recorded view"}</span>
          )}
        </div>
        <span>
          Frame {step + 1} / {ep.stepCount}
        </span>
      </div>
      <div className="clip-stage">
        {d.streams.length && !d.streams[camera]?.sheet ? (
          <VideoClip
            {...props}
            key={camera}
            clip={d.streams[camera]}
            speed={speed}
          />
        ) : (
          <ImageSequence {...props} speed={speed} />
        )}
      </div>
      <div className="transport">
        <button
          className="icon"
          aria-label={playing ? "Pause episode" : "Play episode"}
          onClick={toggle}
        >
          {playing ? (
            <Pause size={17} fill="currentColor" />
          ) : step === last ? (
            <RotateCcw size={18} />
          ) : (
            <Play size={17} fill="currentColor" />
          )}
        </button>
        <button
          className="icon"
          aria-label="Previous observation"
          onClick={() => seek(step - 1)}
          disabled={step === 0}
        >
          <StepBack size={16} />
        </button>
        <button
          className="icon"
          aria-label="Next observation"
          onClick={() => seek(step + 1)}
          disabled={step === last}
        >
          <StepForward size={16} />
        </button>
        <time>{duration(time)}</time>
        <input
          aria-label="Episode frame"
          type="range"
          value={step}
          min="0"
          max={last}
          onChange={(e) => seek(Number(e.target.value))}
        />
        <time>{duration(ep.seconds)}</time>
        <Choice
          label="Playback speed"
          options={[0.25, 0.5, 1, 1.5, 2].map((v) => [String(v), v + "×"])}
          value={String(speed)}
          onChange={(v) => setSpeed(Number(v))}
        />
      </div>
    </section>
  );
}

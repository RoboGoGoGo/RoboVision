import { useEffect, useRef, useState } from "react";
import {
  Aperture,
  Camera,
  Focus,
  Maximize2,
  Minimize2,
  Orbit,
  Route,
  Scan,
  ScanLine,
} from "lucide-react";
import { Busy, Segments } from "../ui/shared";
import { collisionLabel } from "../types";
import type { Asset, Layer, Settings, ViewerHandle } from "./geometry";

const modes: [Layer, string][] = [
  ["texture", "Color"],
  ["clay", "Clay"],
  ["wire", "Wireframe"],
  ["proxy", "Collision"],
];
type Props = {
  asset: Asset;
  name: string;
  poster?: string;
  selected?: string;
  pick?: (name: string) => void;
  preview?: boolean;
  roomView?: Settings["roomView"];
  lift?: number;
};
export function Viewer({
  asset,
  name,
  poster,
  selected,
  pick,
  preview,
  roomView,
  lift,
}: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const pane = useRef<HTMLDivElement>(null);
  const handle = useRef<ViewerHandle | null>(null);
  const [state, setState] = useState<"busy" | "ready" | "error">("busy");
  const [layer, setLayer] = useState<Layer>("texture");
  const [full, setFull] = useState(false);
  const [spin, setSpin] = useState(false);
  const [path, setPath] = useState(false);
  const [isolated, setIsolated] = useState(false);
  const [retry, setRetry] = useState(0);
  const options = useRef<Settings>({ layer, path, spin, isolated });
  const choose = useRef(pick);
  useEffect(() => {
    choose.current = pick;
  }, [pick]);
  useEffect(() => {
    options.current = {
      layer,
      path,
      spin,
      roomView,
      lift,
      highlight: selected,
      isolated: isolated && !!selected,
    };
    handle.current?.render(options.current);
  }, [layer, path, spin, selected, isolated, roomView, lift]);
  useEffect(() => {
    const el = canvas.current!;
    const ctrl = new AbortController();
    setState("busy");
    import("./renderer")
      .then(async ({ createViewer }) => {
        if (ctrl.signal.aborted) return;
        const api = await createViewer(
          el,
          asset,
          ctrl.signal,
          options.current,
          (id) => choose.current?.(id),
        );
        if (ctrl.signal.aborted) {
          api.dispose();
          return;
        }
        handle.current = api;
        api.render(options.current);
        setState("ready");
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setState("error");
      });
    const change = () => setFull(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", change);
    return () => {
      ctrl.abort();
      handle.current = null;
      document.removeEventListener("fullscreenchange", change);
    };
  }, [asset, retry]);
  const canOrbit = state === "ready";
  const hasPath = !!asset.first && !!asset.cameras?.length;
  const hasProxy = asset.parts.some((part) => part.boxes.length > 0);
  const button = (
    name: string,
    action: () => void,
    icon: React.ReactNode,
    active?: boolean,
  ) => (
    <button
      disabled={!canOrbit}
      title={name}
      aria-label={name}
      aria-pressed={active}
      className="icon"
      onClick={action}
    >
      {icon}
    </button>
  );
  return (
    <div className="viewer" ref={pane} data-render={state}>
      <canvas
        ref={canvas}
        tabIndex={canOrbit ? 0 : -1}
        aria-label={
          name +
          " in 3D. Drag or use arrow keys to rotate. Scroll or press plus and minus to zoom. Press zero to reset."
        }
      />
      {!canOrbit && (
        <div className="viewer-cover">
          {poster && (
            <img className="object-img" src={poster} alt={name + " preview"} />
          )}
          {state === "busy" ? (
            <Busy>Loading 3D…</Busy>
          ) : (
            <div className="viewer-error">
              3D unavailable. Check WebGL and the local model.{" "}
              <button onClick={() => setRetry((n) => n + 1)}>Retry</button>
            </div>
          )}
        </div>
      )}
      {canOrbit && (
        <>
          <div className="layer-control">
            <Segments<Layer>
              options={modes.filter(([key]) => key !== "proxy" || hasProxy)}
              label="Render style"
              value={layer}
              onChange={setLayer}
            />
          </div>
          <div className="viewer-tools">
            {button(
              "Reset camera",
              () => handle.current?.reset(),
              <Focus size={18} />,
            )}
            {button(
              "Auto rotate",
              () => setSpin((v) => !v),
              <Orbit size={18} />,
              spin,
            )}
            {hasPath &&
              button(
                "Camera path",
                () => setPath((v) => !v),
                <Route size={18} />,
                path,
              )}
            {selected &&
              button(
                "Isolate selected object",
                () => setIsolated((v) => !v),
                isolated ? <ScanLine size={18} /> : <Scan size={18} />,
                isolated,
              )}
            {button(
              "Save view as PNG",
              () => handle.current?.download(name),
              <Camera size={18} />,
            )}
            {typeof document !== "undefined" &&
              document.fullscreenEnabled &&
              button(
                full ? "Exit fullscreen" : "Fullscreen",
                () => {
                  if (full) void document.exitFullscreen();
                  else void pane.current?.requestFullscreen();
                },
                full ? <Minimize2 size={18} /> : <Maximize2 size={18} />,
              )}
          </div>
          <div className="viewer-hint">
            {path ? (
              <>
                <Aperture size={15} />
                {asset.cameras?.length} camera poses
              </>
            ) : layer === "proxy" ? (
              collisionLabel(
                asset.parts
                  .filter((p) => !isolated || !selected || p.name === selected)
                  .flatMap((p) => p.boxes),
              )
            ) : preview ? (
              "Simplified preview"
            ) : (
              "Drag to orbit · Scroll to zoom"
            )}
          </div>
        </>
      )}
    </div>
  );
}

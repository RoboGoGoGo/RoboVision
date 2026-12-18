import { useEffect, useRef, useState } from "react";
import { Box, Boxes, RotateCcw } from "lucide-react";
import type { Discovery, DiscoveryDetails } from "../types";
import type { Pose, mount } from "../viewer/controls";
import { Busy } from "./shared";

export function ControlView({
  item,
  d,
  positions,
  outputs,
  selected,
  pick,
}: Omit<Pose, "collision"> & {
  item: Discovery;
  d: DiscoveryDetails;
  pick: (id: string) => void;
}) {
  const [collision, setCollision] = useState(false);
  const [status, setStatus] = useState<"loading" | "ready" | "error">(
    "loading",
  );
  const canvas = useRef<HTMLCanvasElement>(null);
  const viewer = useRef<Awaited<ReturnType<typeof mount>> | null>(null);
  const pending = useRef({ positions, outputs, selected, collision, pick });
  useEffect(() => {
    pending.current = { positions, outputs, selected, collision, pick };
    viewer.current?.update(pending.current);
  }, [positions, outputs, selected, collision, pick]);
  useEffect(() => {
    const surface = canvas.current!;
    const ctrl = new AbortController();
    setStatus("loading");
    import("../viewer/controls")
      .then(async ({ mount }) => {
        if (ctrl.signal.aborted) return;
        const handle = await mount(surface, item, d, ctrl.signal, (key) =>
          pending.current.pick(key),
        );
        if (ctrl.signal.aborted) return;
        viewer.current = handle;
        handle.update(pending.current);
        setStatus("ready");
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setStatus("error");
      });
    return () => {
      viewer.current = null;
      ctrl.abort();
    };
  }, [item.id, item.preview, item.face, d]);
  const missing = Object.values(positions).filter((q) => q === null).length;
  return (
    <div className="control-viewport" data-render={status}>
      <canvas
        ref={canvas}
        role="img"
        aria-label={
          "Interactive 3D model of " +
          item.name +
          ". Use the joint list to select a moving part."
        }
      />
      {status === "loading" && <Busy>Preparing geometry…</Busy>}
      {status === "error" ? (
        <div className="control-warning" role="status">
          3D view unavailable. Check WebGL and the preview file. The tracks are
          still available.
        </div>
      ) : (
        <>
          <div className="control-view-tools">
            <div className="control-switch">
              <button
                aria-pressed={!collision}
                onClick={() => setCollision(false)}
              >
                <Box size={16} />
                Model
              </button>
              <button
                aria-pressed={collision}
                onClick={() => setCollision(true)}
              >
                <Boxes size={16} />
                Collision
              </button>
            </div>
            <button
              className="control-home"
              aria-label="Reset camera"
              title="Reset camera"
              onClick={() => viewer.current?.reset()}
            >
              <RotateCcw size={16} />
            </button>
          </div>
          <div className="control-caption">
            <span>
              {collision
                ? d.parts.filter((p) => p.collision).length + " colliders"
                : item.textured
                  ? "Captured color"
                  : "Native geometry"}
            </span>
            <span>
              {missing ? missing + " hidden · missing data" : "Drag to orbit"}
            </span>
          </div>
        </>
      )}
    </div>
  );
}

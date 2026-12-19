import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { free, parseModel } from "./renderer.ts";
import type { Triple } from "../types";

export type Preview = {
  objects: {
    name: string;
    label: string;
    position: Triple;
    yaw: number;
    model: string;
    design: string | null;
  }[];
  models: Record<string, string>;
  detections: {
    name: string;
    label: string;
    box: [number, number, number, number] | null;
  }[];
  issues: string[];
  seconds: number;
};

export async function assemble(frame: Preview, signal: AbortSignal) {
  const group = new T.Group();
  group.rotation.x = -Math.PI / 2;
  const unique = new Map<string, T.Group>();
  try {
    for (const part of frame.objects) {
      signal.throwIfAborted();
      let glb = unique.get(part.model);
      if (!glb) {
        const raw = atob(frame.models[part.model]);
        const bytes = new Uint8Array(raw.length);
        for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
        glb = await parseModel(bytes.buffer, signal);
        glb.rotation.x = Math.PI / 2;
        glb.traverse((item) => {
          if (!(item instanceof T.Mesh)) return;
          if (!item.geometry.hasAttribute("normal"))
            item.geometry.computeVertexNormals();
          for (const m of [item.material].flat()) {
            m.side = T.DoubleSide;
            if (m instanceof T.MeshStandardMaterial) m.metalness = 0;
          }
        });
        unique.set(part.model, glb);
      } else glb = glb.clone();
      const holder = new T.Group();
      holder.name = part.name;
      holder.position.fromArray(part.position);
      holder.rotation.z = part.yaw;
      holder.add(glb);
      group.add(holder);
    }
    signal.throwIfAborted();
    return group;
  } catch (err) {
    free(group);
    throw err;
  }
}

// Keep the WebGL context, orbit and zoom while replacing complete snapshots.
export function liveViewer(canvas: HTMLCanvasElement) {
  const renderer = new T.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: true,
  });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(36, 1, 0.001, 100);
  const controls = new OrbitControls(camera, canvas);
  const light = new T.DirectionalLight(0xfffcf4, 2);
  light.position.set(3, 5, 4);
  const grid = new T.GridHelper(1, 20, 0xbec9d4, 0xd3dbe2);
  scene.add(new T.HemisphereLight(0xffffff, 0xe2e6ef, 2), light, grid);
  let world = new T.Group();
  const center = new T.Vector3();
  let distance = 0;
  const draw = () => renderer.render(scene, camera);
  const resize = () => {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    draw();
  };
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  resize();
  controls.addEventListener("change", draw);
  function reset() {
    camera.position.set(0.22, 0.69, 1).setLength(distance).add(center);
    controls.target.copy(center);
    controls.update();
    draw();
  }
  return {
    reset,
    async show(frame: Preview, signal: AbortSignal) {
      const next = await assemble(frame, signal);
      const bounds = new T.Box3().setFromObject(next, true);
      if (signal.aborted || bounds.isEmpty()) {
        free(next);
        throw new Error("No preview geometry");
      }
      scene.remove(world);
      free(world);
      world = next;
      scene.add(world);
      const span = bounds.getSize(new T.Vector3()).length();
      const fit =
        (span * 0.5) / Math.sin(Math.PI / 10) / Math.min(1, camera.aspect);
      bounds.getCenter(center);
      grid.scale.setScalar(span * 1.8);
      grid.position.set(center.x, -0.001, center.z);
      controls.minDistance = fit * 0.08;
      controls.maxDistance = fit * 10;
      camera.near = fit / 1000;
      camera.far = fit * 30;
      camera.updateProjectionMatrix();
      const previous = distance;
      distance = fit;
      if (!previous) return reset();
      camera.position
        .sub(controls.target)
        .multiplyScalar(fit / previous)
        .add(center);
      controls.target.copy(center);
      controls.update();
      draw();
    },
    dispose() {
      observer.disconnect();
      controls.dispose();
      free(scene);
      renderer.dispose();
    },
  };
}

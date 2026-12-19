import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { free, parseModel, sourcePose, floorMesh } from "./renderer.ts";
import type { Triple, SourceCamera } from "../types";

export type Layer = "Anchors" | "Coarse" | "Assets" | "Refined";
type Pose = {
  model: string;
  position: Triple;
  yaw: number;
  design: string | null;
};
export type Part = Pose & {
  name: string;
  label: string;
  role: string;
  parent: string;
  local: Triple;
  localYaw: number;
  size: Triple;
  center: Triple;
  hits: number;
  missed: number;
  confidence: number;
  observed: Pose | null;
};
export type Preview = {
  photo?: { depth: string; fits: number; hybrid: boolean; clip: boolean };
  camera?: SourceCamera;
  stage: "coarse" | "refined";
  sequence: number;
  objects: Part[];
  models?: Record<string, string>;
  detections: {
    name: string;
    label: string;
    box: [number, number, number, number] | null;
  }[];
  issues?: string[];
  seconds: number;
};

const point = (xyz: Triple) => new T.Vector3(...xyz);

function proxies(parts: Part[], anchors: boolean) {
  const group = new T.Group();
  const parents = new Map(parts.map((p) => [p.name, p]));
  for (const p of parts) {
    const fixed = p.role === "support" || p.role === "wall";
    const color = p.missed ? 0xc98221 : fixed ? 0x6689a9 : 0x169678;
    const shape = new T.BoxGeometry(...p.size);
    const block = new T.Mesh(
      shape,
      new T.MeshStandardMaterial({
        color,
        transparent: true,
        opacity: anchors ? 0.17 : p.missed ? 0.36 : 0.87,
        depthWrite: !anchors,
      }),
    );
    block.name = p.name;
    block.position.fromArray(p.center);
    block.rotation.z = p.yaw;
    block.add(
      new T.LineSegments(
        new T.EdgesGeometry(shape),
        new T.LineBasicMaterial({ color }),
      ),
    );
    group.add(block);
    if (!anchors) continue;
    const host = parents.get(p.parent);
    const start = point(p.center);
    const end = host ? point(host.center) : start.clone().setZ(0);
    if (host || p.parent === "ground") {
      const edge = new T.Line(
        new T.BufferGeometry().setFromPoints([start, end]),
        new T.LineBasicMaterial({
          color: 0x284d73,
          depthTest: false,
          transparent: true,
        }),
      );
      edge.renderOrder = 1;
      group.add(edge);
    }
    const dot = new T.Mesh(
      new T.SphereGeometry(0.026, 10, 8),
      new T.MeshBasicMaterial({ color, depthTest: false, transparent: true }),
    );
    dot.position.copy(start);
    dot.renderOrder = 2;
    group.add(dot);
  }
  return group;
}

// All four representations share one world frame and one set of decoded meshes.
export async function assemble(frame: Preview, signal: AbortSignal) {
  const group = new T.Group();
  group.rotation.x = -Math.PI / 2;
  const layers = {
    Anchors: proxies(frame.objects, true),
    Coarse: proxies(frame.objects, false),
    Assets: new T.Group(),
    Refined: new T.Group(),
  };
  group.add(...Object.values(layers));
  const unique = new Map<string, T.Group>();
  async function mesh(p: Part, pose: Pose, layer: T.Group) {
    signal.throwIfAborted();
    let glb = unique.get(pose.model);
    if (!glb) {
      const raw = atob(frame.models![pose.model]);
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
      unique.set(pose.model, glb);
    } else glb = glb.clone();
    const holder = new T.Group();
    holder.name = p.name;
    holder.position.fromArray(pose.position);
    holder.rotation.z = pose.yaw;
    holder.add(glb);
    layer.add(holder);
  }
  try {
    if (frame.models)
      for (const p of frame.objects) {
        await mesh(p, p, layers.Refined);
        if (p.observed) await mesh(p, p.observed, layers.Assets);
      }
    signal.throwIfAborted();
    return { group, layers, source: frame.camera };
  } catch (err) {
    free(group);
    throw err;
  }
}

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
  const floor = floorMesh([180, 170, 150]);
  floor.visible = false;
  scene.add(floor);
  const outline = new T.Box3Helper(new T.Box3(), 0xfa5112);
  outline.visible = false;
  scene.add(new T.HemisphereLight(0xffffff, 0xe2e6ef, 2), light, grid, outline);
  let world: Awaited<ReturnType<typeof assemble>> | undefined;
  let layer: Layer = "Refined",
    selected = "";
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
    if (!world) return;
    world.group.updateMatrixWorld(true);
    const bounds = new T.Box3().setFromObject(world.layers.Coarse, true);
    const span = bounds.getSize(new T.Vector3()).length();
    const distance =
      (span * 0.5) / Math.sin(Math.PI / 10) / Math.min(1, camera.aspect);
    const center = bounds.getCenter(new T.Vector3());
    grid.scale.setScalar(span * 1.8);
    grid.position.set(center.x, -0.001, center.z);
    controls.minDistance = distance * 0.08;
    controls.maxDistance = distance * 10;
    camera.near = distance / 1000;
    camera.far = distance * 30;
    camera.updateProjectionMatrix();
    camera.position.set(0.22, 0.69, 1).setLength(distance).add(center);
    controls.target.copy(center);
    grid.visible = !world.source?.floor;
    floor.visible = !grid.visible;
    if (world.source?.floor) {
      const [r, g, b] = world.source.floor;
      floor.material.color.setRGB(r / 255, g / 255, b / 255, T.SRGBColorSpace);
      floor.scale.setScalar(span * 1.8);
      floor.position.copy(grid.position);
    }
    if (world.source) {
      sourcePose(camera, controls.target, world.source, center);
      controls.minDistance = 0.05;
    }
    controls.update();
    draw();
  }
  function display(mode: Layer, focus: string) {
    layer = mode;
    selected = focus;
    if (!world) return;
    const layers = world.layers;
    const visible = layers[mode].children.length ? layers[mode] : layers.Coarse;
    for (const item of Object.values(layers)) item.visible = item === visible;
    world.group.updateMatrixWorld(true);
    const target = focus && visible.children.find((c) => c.name === focus);
    outline.visible = !!target;
    if (target) outline.box.setFromObject(target, true);
    draw();
  }
  return {
    reset,
    display,
    async show(frame: Preview, signal: AbortSignal) {
      // Hold the previous detailed layer during refresh to avoid flashing boxes.
      if (
        frame.stage === "coarse" &&
        frame.sequence > 1 &&
        world &&
        (layer === "Assets" || layer === "Refined")
      )
        return false;
      const next = await assemble(frame, signal);
      if (signal.aborted) {
        free(next.group);
        signal.throwIfAborted();
      }
      const fit = !world || (frame.sequence === 1 && frame.stage === "coarse");
      if (world) {
        scene.remove(world.group);
        free(world.group);
      }
      world = next;
      scene.add(next.group);
      display(layer, selected);
      if (fit) reset();
      return true;
    },
    dispose() {
      observer.disconnect();
      controls.dispose();
      free(scene);
      renderer.dispose();
    },
  };
}

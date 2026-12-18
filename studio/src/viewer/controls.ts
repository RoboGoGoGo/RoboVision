import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type {
  Discovery,
  DiscoveryDetails,
  FixturePart,
  Triple,
} from "../types";
import { free, loadModel } from "./renderer";

export type Pose = {
  positions: Record<string, number | null>;
  outputs: Record<string, number>;
  selected: string;
  collision: boolean;
};
const vector = (p: Triple) => new T.Vector3(...p);
function color(rgb: Triple) {
  return new T.Color().setRGB(
    rgb[0] / 255,
    rgb[1] / 255,
    rgb[2] / 255,
    T.SRGBColorSpace,
  );
}
function shape(part: FixturePart) {
  if (!part.roundAxis) return new T.BoxGeometry(...part.size);
  const axis = "xyz".indexOf(part.roundAxis);
  const r = part.size[(axis + 1) % 3] / 2;
  const geometry = new T.CylinderGeometry(r, r, part.size[axis], 48);
  if (axis === 0) geometry.rotateZ(-Math.PI / 2);
  if (axis === 2) geometry.rotateX(Math.PI / 2);
  return geometry;
}
function fromNative(data: DiscoveryDetails, collision: boolean) {
  const root = new T.Group();
  root.rotation.x = -Math.PI / 2;
  for (const c of data.controls) {
    const link = new T.Group();
    link.name = "link_" + c.name;
    link.userData.joint = c.name;
    if (c.pivot) link.position.copy(vector(c.pivot));
    root.add(link);
  }
  for (const p of data.parts) {
    if (!(collision ? p.collision : p.visible)) continue;
    const group = root.getObjectByName("link_" + p.link) ?? root;
    const fixed = group === root;
    const glass = collision && fixed;
    const material = new T.MeshStandardMaterial({
      color: collision
        ? new T.Color(fixed ? 0x577797 : 0x208b91)
        : color(p.color),
      roughness: 0.72,
      transparent: glass,
      opacity: glass ? 0.17 : 1,
      depthWrite: !glass,
    });
    const geometry = shape(p);
    const mesh = new T.Mesh(geometry, material);
    mesh.name = p.name;
    mesh.position.copy(vector(p.center)).sub(group.position);
    group.add(mesh);
    if (collision) {
      mesh.add(
        new T.LineSegments(
          new T.EdgesGeometry(geometry),
          new T.LineBasicMaterial({
            color: fixed ? 0x546b88 : 0x075466,
            transparent: true,
            opacity: fixed ? 0.32 : 0.85,
          }),
        ),
      );
    }
  }
  return root;
}

function animate(root: T.Object3D, data: DiscoveryDetails, collision: boolean) {
  const joints = data.controls.map((c) => {
    const link = root.getObjectByName("link_" + c.name);
    if (!link) throw new Error("Missing control link");
    const axis = vector(c.axis);
    const materials: T.MeshStandardMaterial[] = [];
    if (collision)
      link.traverse((child) => {
        if (child instanceof T.Mesh) materials.push(child.material);
      });
    return (pose: Pose) => {
      const q = pose.positions[c.name];
      link.visible = q != null;
      if (q == null) return;
      if (c.pivot) link.quaternion.setFromAxisAngle(axis, q);
      else link.position.copy(axis).multiplyScalar(q);
      for (const m of materials)
        m.color.set(pose.selected === c.name ? 0xef632c : 0x208b91);
    };
  });
  const lights = data.outputs.map((o) => {
    const bar = root.getObjectByName("lit_" + o.name);
    if (bar) bar.visible = false;
    const lamps: T.MeshBasicMaterial[] = [];
    const node = root.getObjectByName(o.name);
    node?.traverse((child) => {
      if (child instanceof T.Mesh) {
        const lamp = new T.MeshBasicMaterial();
        lamps.push(lamp);
        const original = child.material;
        child.material = lamp;
        // Swap the unlit indicator in before any source material reaches the GPU.
        for (const m of [original].flat()) m.dispose();
      }
    });
    return (pose: Pose) => {
      const value = pose.outputs[o.name] ?? 0;
      const rgb = o.initial.map(
        (v, i) => v + (o.active[i] - v) * value,
      ) as Triple;
      for (const lamp of lamps) lamp.color.copy(color(rgb));
    };
  });
  return (value: Pose) => {
    for (const update of joints) update(value);
    for (const update of lights) update(value);
  };
}
function direction(face: string, cabinet: boolean) {
  const v = new T.Vector3();
  const axis = Math.max(0, "xyz".indexOf(face.at(-1) ?? "y"));
  v.setComponent(axis, face.startsWith("-") ? -1 : 1);
  v.applyAxisAngle(new T.Vector3(1, 0, 0), -Math.PI / 2);
  const up =
    axis === 2 ? new T.Vector3(0, 0, -Math.sign(v.y)) : new T.Vector3(0, 1, 0);
  const right = new T.Vector3().crossVectors(up, v).normalize();
  return v
    .addScaledVector(right, cabinet ? 0.72 : 0.26)
    .addScaledVector(up, cabinet ? 0.58 : 0.22)
    .normalize();
}

export async function mount(
  canvas: HTMLCanvasElement,
  item: Discovery,
  d: DiscoveryDetails,
  signal: AbortSignal,
  pick: (id: string) => void,
) {
  const visual = item.preview
    ? await loadModel(item.preview, signal)
    : fromNative(d, false);
  if (signal.aborted) {
    free(visual);
    signal.throwIfAborted();
  }
  const collision = fromNative(d, true);
  const scene = new T.Scene();
  scene.add(visual, collision);
  const cabinet = d.controls.some((c) =>
    ["tray", "slide", "hinge"].includes(c.kind),
  );
  const sun = new T.DirectionalLight(0xfffaf4, cabinet ? 2.3 : 1.75);
  let renderer: T.WebGLRenderer | undefined,
    orbit: OrbitControls | undefined,
    observer: ResizeObserver | undefined;
  function dispose() {
    observer?.disconnect();
    orbit?.dispose();
    sun.dispose();
    free(scene);
    renderer?.dispose();
  }
  signal.addEventListener("abort", dispose, { once: true });
  try {
    const animateVisual = animate(visual, d, false);
    const animateCollision = animate(collision, d, true);
    const bounds = new T.Box3().setFromObject(collision);
    // Fit the workspace to both ends of the recovered strokes. A deep drawer
    // must stay in view when pulled out even if the rest model is very thin.
    const positions: Record<string, number> = {};
    for (const fraction of [0.5, 1]) {
      for (const c of d.controls) positions[c.name] = fraction * c.travel;
      animateCollision({
        positions,
        outputs: {},
        selected: "",
        collision: true,
      });
      bounds.expandByObject(collision);
    }
    const center = bounds.getCenter(new T.Vector3());
    const span = bounds.getSize(new T.Vector3()).length();
    if (!Number.isFinite(span) || !span) throw Error("Invalid bounds");
    const camera = new T.PerspectiveCamera(31, 1, span * 0.02, span * 16);
    renderer = new T.WebGLRenderer({
      canvas,
      alpha: true,
      antialias: true,
      powerPreference: "low-power",
    });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    sun.position.set(3, 5, 4);
    if (cabinet) {
      // A moving drawer or door casts a changing shadow into its housing.
      // Orbiting the camera alone doesn't require recomputing the shadow map.
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = T.PCFShadowMap;
      renderer.shadowMap.autoUpdate = false;
      sun.castShadow = true;
      sun.position
        .normalize()
        .multiplyScalar(2 * span)
        .add(center);
      sun.target.position.copy(center);
      scene.add(sun.target);
      const half = 0.55 * span;
      Object.assign(sun.shadow.camera, {
        near: span,
        far: 3 * span,
        left: -half,
        right: half,
        bottom: -half,
        top: half,
      });
      sun.shadow.camera.updateProjectionMatrix();
      sun.shadow.mapSize.set(1024, 1024);
      sun.shadow.normalBias = span * 0.0008;
      sun.shadow.bias = -0.0002;
      visual.traverse((child) => {
        if (child instanceof T.Mesh)
          child.castShadow = child.receiveShadow = true;
      });
    }
    const fill = new T.DirectionalLight(0xdbeaff, 1.05);
    fill.position.set(-3, 1, -4);
    scene.add(sun, fill, new T.HemisphereLight(0xffffff, 0xd0daee, 1.8));
    const controller = (orbit = new OrbitControls(camera, canvas));
    controller.minDistance = span * 0.12;
    controller.maxDistance = span * 7;
    const render = () => renderer?.render(scene, camera);
    function reset() {
      const look = direction(item.face, cabinet);
      const right = new T.Vector3().crossVectors(camera.up, look).normalize();
      const up = new T.Vector3().crossVectors(look, right).normalize();
      let distance = 0;
      const slope = Math.tan((camera.fov * Math.PI) / 360);
      for (const x of [bounds.min.x, bounds.max.x]) {
        for (const y of [bounds.min.y, bounds.max.y]) {
          for (const z of [bounds.min.z, bounds.max.z]) {
            const p = new T.Vector3(x, y, z).sub(center);
            const edge = Math.max(
              Math.abs(p.dot(right)) / camera.aspect,
              Math.abs(p.dot(up)),
            );
            distance = Math.max(
              distance,
              p.dot(look) +
                (edge * (canvas.clientHeight < 310 ? 1.34 : 1.16)) / slope,
            );
          }
        }
      }
      controller.target.copy(center);
      camera.position.copy(center).addScaledVector(look, distance);
      controller.update();
      render();
    }
    function resize() {
      const w = canvas.clientWidth,
        h = canvas.clientHeight;
      if (!w || !h) return;
      renderer?.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      reset();
    }
    const pointer = new T.Vector2();
    const ray = new T.Raycaster();
    let down: T.Vector2 | undefined;
    const target = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      pointer.set(
        (2 * (e.clientX - rect.left)) / rect.width - 1,
        1 - (2 * (e.clientY - rect.top)) / rect.height,
      );
      ray.setFromCamera(pointer, camera);
      const group = visual.visible ? visual : collision;
      const visible: T.Object3D[] = [];
      group.traverseVisible((m) => {
        if (m instanceof T.Mesh) visible.push(m);
      });
      for (const hit of ray.intersectObjects(visible, false)) {
        let o: T.Object3D | null = hit.object;
        while (o && !o.userData.joint) o = o.parent;
        if (o) return String(o.userData.joint);
        if (group === visual) break;
      }
    };
    canvas.addEventListener(
      "pointerdown",
      (e) => {
        down = new T.Vector2(e.clientX, e.clientY);
      },
      { signal },
    );
    canvas.addEventListener(
      "pointermove",
      (e) => {
        if (!e.buttons) canvas.style.cursor = target(e) ? "pointer" : "grab";
      },
      { signal },
    );
    canvas.addEventListener(
      "pointerup",
      (e) => {
        if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 5) {
          const key = target(e);
          if (key) pick(key);
        }
        down = undefined;
      },
      { signal },
    );
    controller.addEventListener("change", render);
    observer = new ResizeObserver(resize);
    observer.observe(canvas);
    resize();
    return {
      reset,
      update(pose: Pose) {
        if (cabinet && renderer && !pose.collision)
          renderer.shadowMap.needsUpdate = true;
        collision.visible = pose.collision;
        visual.visible = !pose.collision;
        if (pose.collision) animateCollision(pose);
        else animateVisual(pose);
        render();
      },
    };
  } catch (error) {
    signal.removeEventListener("abort", dispose);
    dispose();
    throw error;
  }
}

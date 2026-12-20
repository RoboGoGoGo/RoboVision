import * as T from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import type { Asset, Settings, ViewerHandle } from "./geometry";
import type { Box, Matrix, Triple, SourceCamera } from "../types";

// RoboVision uses Z up. Three uses Y up with the optical axis toward -Z.
// Keep the horizon level for orbit controls and fit the full camera frame.
export function sourcePose(
  camera: T.PerspectiveCamera,
  target: T.Vector3,
  source: SourceCamera,
  center: T.Vector3,
) {
  const pitch = T.MathUtils.clamp(source.up[2], -0.999, 0.999);
  const forward = Math.sqrt(1 - pitch * pitch);
  camera.position.set(0, source.height, 0);
  target
    .set(0, pitch, -forward)
    .multiplyScalar(Math.max(0.5, -center.z))
    .add(camera.position);
  camera.fov = T.MathUtils.radToDeg(
    2 *
      Math.atan(
        Math.max(source.heightPx, source.width / camera.aspect) /
          (2 * source.focal),
      ),
  );
  camera.updateProjectionMatrix();
}
export function floorMesh(rgb: Triple) {
  const color = new T.Color().setRGB(
    rgb[0] / 255,
    rgb[1] / 255,
    rgb[2] / 255,
    T.SRGBColorSpace,
  );
  const floor = new T.Mesh(
    new T.PlaneGeometry(1, 1),
    new T.MeshStandardMaterial({ color }),
  );
  floor.rotation.x = -Math.PI / 2;
  return floor;
}
export function free(scene: T.Object3D) {
  const materials = new Set<T.Material>();
  const geometries = new Set<T.BufferGeometry>();
  const maps = new Set<T.Texture>();
  scene.traverse((child) => {
    if (
      child instanceof T.Mesh ||
      child instanceof T.Line ||
      child instanceof T.Points
    ) {
      geometries.add(child.geometry);
      for (const m of [child.material].flat()) materials.add(m);
    }
  });
  for (const m of materials) {
    for (const value of Object.values(m))
      if (value instanceof T.Texture) maps.add(value);
    m.dispose();
  }
  for (const map of maps) {
    if (typeof ImageBitmap !== "undefined" && map.image instanceof ImageBitmap)
      map.image.close();
    map.dispose();
  }
  for (const geometry of geometries) geometry.dispose();
}

export async function loadModel(path: string, signal: AbortSignal) {
  const res = await fetch(path, { signal });
  if (!res.ok) throw new Error("Cannot read local GLB");
  return parseModel(await res.arrayBuffer(), signal);
}

export async function parseModel(buffer: ArrayBuffer, signal: AbortSignal) {
  if (
    buffer.byteLength > 128 * 1024 * 1024 ||
    new DataView(buffer).getUint32(0, true) !== 0x46546c67
  )
    throw new Error("Invalid GLB");
  const loader = new T.LoadingManager();
  loader.setURLModifier((url) => {
    if (url.startsWith("blob:") || url.startsWith("data:image/")) return url;
    throw new Error("A local model must contain its resources");
  });
  const { scene } = await new GLTFLoader(loader).parseAsync(buffer, "");
  if (signal.aborted) {
    free(scene);
    signal.throwIfAborted();
  }
  return scene;
}

function trajectory(first: Matrix, cameras: Matrix[], unit: number) {
  const group = new T.Group();
  const basis = new T.Matrix4().fromArray(first.flat()).transpose();
  const points: T.Vector3[] = [];
  const material = new T.LineBasicMaterial({ color: 0xd04510 });
  for (const frame of cameras) {
    // world-from-camera = inverse(camera-from-first × first-from-asset)
    const transform = new T.Matrix4()
      .fromArray(frame.flat())
      .transpose()
      .multiply(basis)
      .invert();
    const position = new T.Vector3().setFromMatrixPosition(transform);
    if (!Number.isFinite(position.lengthSq())) continue;
    points.push(position);
    const f = unit * 0.07;
    const corners = [
      [-0.65, -0.43],
      [0.65, -0.43],
      [0.65, 0.43],
      [-0.65, 0.43],
    ].map(([x, y]) => new T.Vector3(f * x, f * y, f).applyMatrix4(transform));
    const lines = corners.flatMap((c, i) => [
      position,
      c,
      c,
      corners[(i + 1) % corners.length],
    ]);
    group.add(
      new T.LineSegments(new T.BufferGeometry().setFromPoints(lines), material),
    );
  }
  if (points.length > 1)
    group.add(
      new T.Line(
        new T.BufferGeometry().setFromPoints(points),
        new T.LineBasicMaterial({ color: 0xef9661 }),
      ),
    );
  return group;
}
function tint(rgb: Triple) {
  return new T.Color().setRGB(
    ...(rgb.map((n) => n / 255) as Triple),
    T.SRGBColorSpace,
  );
}

export function contactGeometry(part: Box) {
  if (!part.radial) return new T.BoxGeometry(...part.size);
  const { foot, sections, sides } = part.radial;
  const point = (r: number, z: number) =>
    new T.Vector2(r, z - part.size[2] / 2);
  const wall = [
    point(0, 0),
    point(foot, 0),
    ...sections.map(([top, outer]) => point(outer, top)),
  ];
  // The base is solid through the first level. Further levels have a bore.
  if (sections.length > 1)
    for (const [top, , inner] of [...sections].reverse())
      wall.push(point(inner, top));
  wall.push(point(0, sections[0][0]));
  return new T.LatheGeometry(wall, sides).rotateX(Math.PI / 2);
}

export async function createViewer(
  canvas: HTMLCanvasElement,
  asset: Asset,
  signal: AbortSignal,
  initial: Settings,
  onPick: (name: string) => void,
): Promise<ViewerHandle> {
  const renderer = new T.WebGLRenderer({
    canvas,
    alpha: true,
    antialias: true,
    powerPreference: "low-power",
  });
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(36, 1, 0.001, 100);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.11;
  controls.autoRotateSpeed = 1.5;
  controls.zoomToCursor = true;
  const world = new T.Group();
  world.rotation.x = -Math.PI / 2;
  scene.add(world);
  const light = new T.DirectionalLight(0xfffcf4, 1.9);
  light.position.set(3, 5, 4);
  const fill = new T.DirectionalLight(0xe9f3ff, 0.85);
  fill.position.set(-4, 2, -3);
  scene.add(new T.HemisphereLight(0xffffff, 0xe2e6ef, 1.75), light, fill);
  const clay = new T.MeshStandardMaterial({
    color: 0xd0d8e0,
    roughness: 0.86,
    side: T.DoubleSide,
  });
  const wire = new T.MeshBasicMaterial({ color: 0x304c68, wireframe: true });
  const originals = new Map<T.Mesh, T.Material | T.Material[]>();
  let lighting: T.WebGLRenderTarget | undefined;
  const parts = asset.parts.map((part) => {
    const holder = new T.Group();
    holder.position.fromArray(part.position);
    holder.rotation.z = part.yaw;
    holder.userData.part = part.name;
    const visual = new T.Group(),
      proxy = new T.Group();
    visual.rotation.x = Math.PI / 2;
    holder.add(visual, proxy);
    world.add(holder);
    for (const box of part.boxes) {
      const geo = contactGeometry(box);
      const block = new T.Mesh(
        geo,
        new T.MeshStandardMaterial({
          color: box.radial ? 0x7dc8bd : tint(box.color),
          roughness: 0.9,
          polygonOffset: true,
          polygonOffsetFactor: 1,
          polygonOffsetUnits: 1,
        }),
      );
      block.position.fromArray(box.center);
      block.add(
        new T.LineSegments(
          new T.EdgesGeometry(geo),
          new T.LineBasicMaterial({
            color: 0x4b5364,
            transparent: true,
            opacity: 0.68,
          }),
        ),
      );
      proxy.add(block);
    }
    return { part, holder, visual, proxy };
  });
  let scheduled = 0,
    disposed = false;
  let observer: ResizeObserver | undefined;
  let last = 0;
  const paint = (time: number) => {
    scheduled = 0;
    if (disposed || signal.aborted) return;
    const changed = controls.update(Math.min(0.05, (time - last) / 1000));
    last = time;
    renderer.render(scene, camera);
    if (changed || controls.autoRotate) request();
  };
  function request() {
    if (!scheduled && !disposed) scheduled = requestAnimationFrame(paint);
  }
  function clear() {
    if (disposed) return;
    disposed = true;
    observer?.disconnect();
    cancelAnimationFrame(scheduled);
    controls.dispose();
    for (const [mesh, material] of originals) mesh.material = material;
    free(scene);
    lighting?.dispose();
    clay.dispose();
    wire.dispose();
    renderer.dispose();
    signal.removeEventListener("abort", clear);
  }
  signal.addEventListener("abort", clear, { once: true });
  try {
    await Promise.all(
      parts.map(async ({ part, visual }) => {
        if (!part.model) return;
        const glb = await loadModel(part.model, signal);
        if (disposed) {
          free(glb);
          return;
        }
        glb.traverse((child) => {
          if (!(child instanceof T.Mesh)) return;
          if (!child.geometry.hasAttribute("normal"))
            child.geometry.computeVertexNormals();
          originals.set(child, child.material);
          for (const m of [child.material].flat()) {
            if (m instanceof T.MeshStandardMaterial && m.metalnessMap) {
              // Native products carry metallic and roughness maps.
              // Give reflective parts an environment without loading remote assets.
              if (!lighting) {
                const pmrem = new T.PMREMGenerator(renderer);
                const room = new RoomEnvironment();
                try {
                  lighting = pmrem.fromScene(room);
                  scene.environment = lighting.texture;
                  scene.environmentIntensity = 0.8;
                } finally {
                  room.dispose();
                  pmrem.dispose();
                }
              }
            } else if (m instanceof T.MeshStandardMaterial) {
              m.metalness = 0;
              m.roughness = 0.88;
            }
            m.side = T.DoubleSide;
          }
        });
        if (part.backgroundTransform) {
          glb.applyMatrix4(
            new T.Matrix4()
              .fromArray(part.backgroundTransform.flat())
              .transpose(),
          );
        }
        visual.add(glb);
      }),
    );
    signal.throwIfAborted();
    const bounds = new T.Box3().setFromObject(world, true);
    if (bounds.isEmpty()) throw new Error("No geometry");
    const size = bounds.getSize(new T.Vector3());
    const span = Math.max(0.0001, size.length());
    const origin = bounds.getCenter(new T.Vector3());
    const path =
      asset.first && asset.cameras?.length
        ? trajectory(asset.first, asset.cameras, span)
        : new T.Group();
    world.add(path);
    const route = new T.Box3().setFromObject(path, true).union(bounds);
    if (asset.source?.floor) {
      const floor = floorMesh(asset.source.floor);
      floor.scale.setScalar(span * 1.8);
      floor.position.set(origin.x, -0.002, origin.z);
      scene.add(floor);
    } else if (asset.floor) {
      const grid = new T.GridHelper(span * 1.8, 18, 0xbec9d4, 0xd3dbe2);
      grid.position.set(origin.x, bounds.min.y - 0.0001, origin.z);
      grid.material.transparent = true;
      grid.material.opacity = 0.65;
      scene.add(grid);
    }
    const [x, y, z] = asset.direction ?? [0.38, -1, 0.65];
    const view = new T.Vector3(x, z, -y).normalize();
    let current = initial;
    const outline = new T.Box3Helper(new T.Box3(), 0xf05c23);
    outline.visible = false;
    scene.add(outline);
    function reset() {
      camera.fov = 36;
      const selected = parts.find((p) => p.part.name === current.highlight);
      const box = current.path
        ? route
        : current.isolated && selected
          ? new T.Box3().setFromObject(selected.holder, true)
          : bounds;
      const center = box.getCenter(new T.Vector3());
      const radius = box.getSize(new T.Vector3()).length() * 0.5;
      const fit =
        Math.max(radius, 0.00001) / Math.sin((camera.fov * Math.PI) / 360);
      const d =
        (fit * (current.path ? 1.12 : asset.floor ? 1 : 0.9)) /
        Math.min(1, camera.aspect);
      camera.position.copy(center).addScaledVector(view, d);
      controls.target.copy(center);
      controls.maxDistance = d * 10;
      controls.minDistance = d * 0.095;
      camera.near = d / 1000;
      camera.far = d * 32;
      if (asset.source && !current.isolated && !current.path) {
        sourcePose(camera, controls.target, asset.source, center);
        controls.minDistance = 0.05;
      }
      camera.updateProjectionMatrix();
      controls.update();
      request();
    }
    const render = (opts: Settings) => {
      const reframe =
        opts.path !== current.path ||
        opts.isolated !== current.isolated ||
        (opts.isolated && opts.highlight !== current.highlight);
      current = opts;
      path.visible = opts.path;
      controls.autoRotate = opts.spin;
      outline.visible = false;
      for (const { part, holder, visual, proxy } of parts) {
        const match = opts.highlight === part.name;
        const background = !!part.backgroundTransform;
        holder.visible =
          opts.roomView === "background"
            ? background
            : !(opts.roomView === "objects" && background) &&
              (!opts.isolated || !opts.highlight || match);
        holder.position.z = part.position[2] + (match ? (opts.lift ?? 0) : 0);
        proxy.visible =
          !part.model || (opts.layer === "proxy" && part.boxes.length > 0);
        visual.visible = !proxy.visible;
        if (match && holder.visible && !opts.isolated) {
          outline.box.setFromObject(holder, true);
          outline.visible = true;
        }
      }
      for (const [mesh, material] of originals)
        mesh.material =
          opts.layer === "clay"
            ? clay
            : opts.layer === "wire"
              ? wire
              : material;
      if (reframe) reset();
      request();
    };
    let first = true;
    const resize = () => {
      const w = canvas.clientWidth,
        h = canvas.clientHeight;
      if (!w || !h) return;
      renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
      renderer.setSize(w, h, false);
      const previous = camera.aspect;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      if (first || Math.abs(camera.aspect - previous) > 0.35) reset();
      first = false;
      request();
    };
    observer = new ResizeObserver(resize);
    observer.observe(canvas);
    resize();
    controls.addEventListener("change", request);
    const keydown = (event: KeyboardEvent) => {
      if (event.altKey || event.metaKey || event.ctrlKey) return;
      const delta = camera.position.clone().sub(controls.target);
      const sphere = new T.Spherical().setFromVector3(delta);
      switch (event.key) {
        case "ArrowLeft":
          sphere.theta -= 0.14;
          break;
        case "ArrowRight":
          sphere.theta += 0.14;
          break;
        case "ArrowUp":
          sphere.phi -= 0.14;
          break;
        case "ArrowDown":
          sphere.phi += 0.14;
          break;
        case "+":
        case "=":
          sphere.radius *= 0.9;
          break;
        case "-":
          sphere.radius *= 1.1;
          break;
        case "0":
          reset();
          return;
        default:
          return;
      }
      event.preventDefault();
      sphere.makeSafe();
      camera.position.copy(controls.target).add(delta.setFromSpherical(sphere));
      controls.update();
      request();
    };
    canvas.addEventListener("keydown", keydown, { signal });
    if (parts.length > 1) {
      let start: T.Vector2 | undefined;
      canvas.addEventListener(
        "pointerdown",
        (e) => {
          start = new T.Vector2(e.clientX, e.clientY);
        },
        { signal },
      );
      canvas.addEventListener(
        "pointerup",
        (e) => {
          if (
            !start ||
            start.distanceTo(new T.Vector2(e.clientX, e.clientY)) > 4
          )
            return;
          const rect = canvas.getBoundingClientRect();
          const ray = new T.Raycaster();
          ray.setFromCamera(
            new T.Vector2(
              ((e.clientX - rect.left) / rect.width) * 2 - 1,
              1 - ((e.clientY - rect.top) / rect.height) * 2,
            ),
            camera,
          );
          const pick = ray.intersectObjects(
            parts
              .filter((p) => p.holder.visible && !p.part.backgroundTransform)
              .map((p) => (p.proxy.visible ? p.proxy : p.visual)),
            true,
          )[0];
          let target: T.Object3D | null = pick?.object;
          while (target && !target.userData.part) target = target.parent;
          if (target) onPick(target.userData.part);
        },
        { signal },
      );
    }
    render(initial);
    return {
      reset,
      render,
      dispose: clear,
      download: (name) => {
        renderer.render(scene, camera);
        canvas.toBlob((blob) => {
          if (!blob) return;
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = name + ".png";
          a.click();
          setTimeout(() => URL.revokeObjectURL(url), 1500);
        });
      },
    };
  } catch (e) {
    clear();
    throw e;
  }
}

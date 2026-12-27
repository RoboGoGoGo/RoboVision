import { supportFill } from "./support-fill";
import * as T from "three";
import { free } from "./renderer";
import type { Scan, ScanBox } from "./hybrid-data";

export type Layer = "Splats" | "Mesh" | "Overlay" | "Colliders";
export type ScanEvents = {
  changed: (moved: boolean) => void;
  selected: (id: number) => void;
  status: (message: string, busy: boolean) => void;
};
type Pose = Pick<ScanBox, "center" | "rotation">;
function matrix(pose: Pose) {
  const rot = new T.Matrix4()
    .fromArray(pose.rotation.flatMap((r) => [...r, 0]).concat([0, 0, 0, 1]))
    .transpose();
  return rot.setPosition(...pose.center);
}
function placed(box: ScanBox, delta: T.Matrix4): ScanBox {
  const a = delta.clone().multiply(matrix(box)).elements;
  return {
    center: [a[12], a[13], a[14]],
    rotation: [
      [a[0], a[4], a[8]],
      [a[1], a[5], a[9]],
      [a[2], a[6], a[10]],
    ],
    half: box.half,
  };
}

export function scanLayers(
  scan: Scan,
  model: T.Group,
  scene: T.Scene,
  splats: T.Mesh,
  canvas: HTMLCanvasElement,
  camera: T.Camera,
  transforms: T.Matrix4[],
  pixels: Float32Array,
  redraw: () => void,
  events: ScanEvents,
) {
  const { objects, support } = scan.doc;
  const surfaces = scan.doc.supports ?? (support ? [support] : []);
  scan.doc.placements?.forEach((m, i) => transforms[i + 1].fromArray(m));
  model.updateMatrixWorld(true);
  const meshes = model.getObjectsByProperty("isMesh", true);
  const source = meshes[0];
  if (
    !(source instanceof T.Mesh) ||
    meshes.length !== 1 ||
    !source.matrixWorld.equals(new T.Matrix4()) ||
    !source.geometry.attributes.uv ||
    !source.geometry.index ||
    source.geometry.index.count !== 3 * scan.faces.length
  )
    throw new Error("Mesh and triangle groups disagree.");
  const groups: number[][] = Array.from(
    { length: objects.length + 1 },
    () => [],
  );
  const indices = source.geometry.index.array;
  scan.faces.forEach((id, i) =>
    groups[id].push(indices[3 * i], indices[3 * i + 1], indices[3 * i + 2]),
  );
  const wire = new T.MeshBasicMaterial({
    color: 0x30f6d1,
    wireframe: true,
    transparent: true,
    opacity: 0.32,
    depthTest: false,
    depthWrite: false,
  });
  const parts = groups.map((ids, id) => {
    const geometry = new T.BufferGeometry();
    geometry.setAttribute("position", source.geometry.attributes.position);
    geometry.setAttribute("uv", source.geometry.attributes.uv);
    geometry.setIndex(ids);
    const part = new T.Mesh(geometry, source.material);
    part.matrixAutoUpdate = false;
    part.matrix = transforms[id];
    part.userData.id = id;
    part.renderOrder = 1;
    scene.add(part);
    return part;
  });
  let fillEnabled = true;
  const fill =
    support && surfaces.length === 1
      ? supportFill(
          scene,
          parts,
          pixels,
          matrix(support).invert(),
          support.half,
        )
      : undefined;
  const outlines = new T.Group();
  scene.add(outlines);
  function outline(box: ScanBox, id: number) {
    const shape = new T.BoxGeometry(...box.half.map((v) => 2 * v));
    const edges = new T.EdgesGeometry(shape);
    shape.dispose();
    const line = new T.LineSegments(
      edges,
      new T.LineBasicMaterial({
        color: id ? 0x36ffed : 0xf9dd75,
        depthTest: false,
        transparent: true,
      }),
    );
    line.renderOrder = 3;
    line.matrixAutoUpdate = false;
    outlines.add(line);
    return { line, id, rest: matrix(box) };
  }
  const boxes = objects.map((o) => outline(o.box, o.id));
  for (const surface of surfaces) boxes.push(outline(surface, 0));
  let mode: Layer = "Splats",
    selected = 0,
    playing = false,
    animation = 0;
  const abort = new AbortController();
  const up = support
    ? new T.Vector3().setFromMatrixColumn(matrix(support), 1)
    : new T.Vector3(0, 1, 0);
  const identity = new T.Matrix4();
  let modified: boolean | undefined;
  const refresh = () => {
    const changed = objects.some((o) => !transforms[o.id].equals(identity));
    if (changed !== modified) {
      modified = changed;
      events.changed(changed);
    }
    fill?.update(fillEnabled);
    for (const part of parts) {
      part.matrixWorldNeedsUpdate = true;
      part.visible = mode === "Mesh" || mode === "Overlay";
      part.material = mode === "Overlay" ? wire : source.material;
    }
    splats.visible = mode !== "Mesh";
    for (const [index, { line, id, rest }] of boxes.entries()) {
      const local =
        selected > 0 &&
        id === 0 &&
        objects[selected - 1].contact?.support === index - objects.length;
      line.visible =
        mode === "Colliders" || (id !== 0 && id === selected) || local;
      line.material.color.setHex(
        id && id === selected
          ? 0xff8b45
          : id
            ? 0x30f6d1
            : local
              ? 0xffbb24
              : 0xf9dd75,
      );
      line.matrix.multiplyMatrices(transforms[id], rest);
      line.matrixWorldNeedsUpdate = true;
    }
    redraw();
  };
  const marker = new T.Points(
    new T.BufferGeometry().setFromPoints([new T.Vector3()]),
    new T.PointsMaterial({
      size: 13,
      sizeAttenuation: false,
      color: 0x26f8d1,
      transparent: true,
      depthTest: false,
      depthWrite: false,
    }),
  );
  marker.visible = false;
  marker.renderOrder = 10;
  scene.add(marker);
  const choose = (id: number) => {
    if (playing) return;
    selected = id;
    events.selected(id);
    events.status("", false);
    refresh();
  };
  const ray = new T.Raycaster();
  const plane = new T.Plane();
  const point = new T.Vector3();
  let drag: number | undefined;
  function cast(e: PointerEvent) {
    const rect = canvas.getBoundingClientRect();
    ray.setFromCamera(
      new T.Vector2(
        (2 * (e.clientX - rect.left)) / rect.width - 1,
        1 - (2 * (e.clientY - rect.top)) / rect.height,
      ),
      camera,
    );
  }
  const capture = { capture: true, signal: abort.signal };
  canvas.addEventListener(
    "pointerdown",
    (e) => {
      if (playing || e.button !== 0 || !e.isPrimary) return;
      cast(e);
      const hit = ray.intersectObjects(parts, false)[0];
      const id = hit?.object.userData.id;
      if (!id) return;
      e.stopImmediatePropagation();
      choose(id);
      plane.setFromNormalAndCoplanarPoint(
        camera.getWorldDirection(new T.Vector3()),
        hit.point,
      );
      point.copy(hit.point);
      drag = e.pointerId;
      canvas.setPointerCapture(drag);
    },
    capture,
  );
  canvas.addEventListener(
    "pointermove",
    (e) => {
      if (drag !== e.pointerId) return;
      e.stopImmediatePropagation();
      cast(e);
      const next = ray.ray.intersectPlane(plane, new T.Vector3());
      if (!next) return;
      const delta = next.clone().sub(point);
      transforms[selected].premultiply(new T.Matrix4().makeTranslation(delta));
      point.copy(next);
      refresh();
    },
    capture,
  );
  for (const event of [
    "pointerup",
    "pointercancel",
    "lostpointercapture",
  ] as const) {
    canvas.addEventListener(
      event,
      (e) => {
        if (e.pointerId !== drag) return;
        drag = undefined;
        e.stopImmediatePropagation();
      },
      capture,
    );
  }

  async function drop() {
    if (
      playing ||
      !selected ||
      !support ||
      objects[selected - 1].contact?.support === null
    )
      return;
    playing = true;
    events.status("Running RoboPhysics…", true);
    const id = selected;
    const rest = matrix(objects[id - 1].box).invert();
    const bodies = objects.map((o) => placed(o.box, transforms[o.id]));
    try {
      const response = await fetch("/api/physics", {
        method: "POST",
        signal: abort.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "release_scan",
          room: "hybrid",
          session: crypto.randomUUID(),
          body: bodies[id - 1],
          fixed: [...surfaces, ...bodies.filter((_, i) => i !== id - 1)],
        }),
      });
      if (!response.ok) throw new Error();
      const {
        frames,
        fps,
        contact,
      }: { frames: Pose[]; fps: number; contact: boolean } =
        await response.json();
      if (!frames?.length || abort.signal.aborted) throw new Error();
      const start = performance.now();
      function tick(time: number) {
        const i = Math.min(
          frames.length - 1,
          Math.max(0, Math.floor(((time - start) * fps) / 1000)),
        );
        transforms[id].multiplyMatrices(matrix(frames[i]), rest);
        refresh();
        if (i < frames.length - 1) animation = requestAnimationFrame(tick);
        else {
          playing = false;
          events.status(
            contact
              ? "Contact detected · 1 s simulated"
              : "No contact in 1 s. Use Restore to return the object.",
            false,
          );
        }
      }
      animation = requestAnimationFrame(tick);
    } catch {
      playing = false;
      if (!abort.signal.aborted)
        events.status(
          "RoboPhysics unavailable. Check the local physics environment.",
          false,
        );
    }
  }
  refresh();
  return {
    placements() {
      return objects.map((o) => transforms[o.id].toArray());
    },
    mark(xyz?: number[], warning = false) {
      marker.visible = !!xyz;
      if (xyz) marker.position.set(xyz[0], -xyz[1], -xyz[2]);
      marker.material.color.setHex(warning ? 0xffad45 : 0x26f8d1);
      redraw();
    },
    fill(enabled: boolean) {
      fillEnabled = enabled;
      refresh();
    },
    layer(next: Layer) {
      mode = next;
      refresh();
    },
    choose,
    lift() {
      if (!selected || playing) return;
      transforms[selected].premultiply(
        new T.Matrix4().makeTranslation(up.clone().multiplyScalar(0.15)),
      );
      events.status("Lifted 15 cm along the estimated up axis.", false);
      refresh();
    },
    drop,
    reset() {
      if (playing) return;
      transforms.forEach((t) => t.identity());
      choose(0);
    },
    dispose() {
      scene.remove(marker);
      free(marker);
      abort.abort();
      fill?.dispose();
      cancelAnimationFrame(animation);
      for (const part of parts) {
        scene.remove(part);
        part.geometry.dispose();
      }
      scene.remove(outlines);
      free(outlines);
      wire.dispose();
      free(model);
    },
  };
}

import { scanLayers, type ScanEvents } from "./hybrid-view";
import type { Scan } from "./hybrid-data";
import { free, parseModel } from "./renderer";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { textureWidth, type SplatInfo, type Direction } from "./splat-data";

// Project each ellipsoid into the camera's image plane, then use the two
// principal axes of its 2D covariance to cover three standard deviations.
const vertexShader = `
uniform highp sampler2D splats;
#ifdef SCAN
uniform mat4 bodies[25];
#endif
uniform vec2 viewport;
uniform highp sampler2D drawOrder;
varying vec2 localCoord;
varying vec4 tint;
vec4 readSplat(int i){
  return texelFetch(splats,ivec2(i % ${textureWidth},i / ${textureWidth}),0);
}
void main(){
  int id=int(texelFetch(drawOrder,ivec2(gl_VertexID/4,gl_InstanceID),0).r);
  if(id<0){gl_Position=vec4(2.,2.,2.,1.);return;}
  int index=id*3;
  vec4 center=readSplat(index);

  vec4 a=readSplat(index+1);
  vec4 b=readSplat(index+2);
  mat4 view=viewMatrix;
  #ifdef SCAN
  view=view*bodies[int(b.w)];
  #endif
  vec3 p=(view*vec4(center.xyz,1.)).xyz;
  if(p.z>=-0.01 || b.z<0.0039){
    gl_Position=vec4(2.,2.,2.,1.);
    return;
  }
  mat3 cov=mat3(a.xyz,vec3(a.y,a.w,b.x),vec3(a.z,b.x,b.y));
  vec2 factor=vec2(projectionMatrix[0][0],projectionMatrix[1][1])*viewport/(-2.*p.z);
  vec3 dx=(vec3(1.,0.,-p.x/p.z)*mat3(view))*factor.x;
  vec3 dy=(vec3(0.,1.,-p.y/p.z)*mat3(view))*factor.y;
  float xx=dot(dx,cov*dx)+0.25;
  float xy=dot(dx,cov*dy);
  float yy=dot(dy,cov*dy)+0.25;
  float mid=(xx+yy)*0.5;
  float radius=length(vec2((xx-yy)*0.5,xy));
  vec2 axis=vec2(xy,mid+radius-xx);
  axis=length(axis)>0.00001?normalize(axis):vec2(1.,0.);
  vec2 sigma=sqrt(clamp(vec2(mid+radius,mid-radius),0.05,65536.));
  localCoord=position.xy*3.;
  vec2 delta=mat2(axis,vec2(-axis.y,axis.x))*(localCoord*sigma);
  gl_Position=projectionMatrix*vec4(p,1.);
  gl_Position.xy+=delta*2./viewport*gl_Position.w;
  int rgb=int(center.w);
  tint=vec4(vec3(rgb & 255,(rgb >> 8) & 255,rgb >> 16)/255.,b.z);
}`;
const fragmentShader = `
varying vec2 localCoord;
varying vec4 tint;
void main(){
  float r2=dot(localCoord,localCoord);
  if(r2>9.)discard;
  gl_FragColor=vec4(tint.rgb,tint.a*exp(-0.5*r2));
}`;

function createView(
  host: HTMLElement,
  worker: Worker,
  pixels: Float32Array<ArrayBuffer>,
  order: Float32Array,
  info: SplatInfo,
  scan?: Scan,
  model?: THREE.Group,
  events?: ScanEvents,
) {
  const renderer = new THREE.WebGLRenderer({ antialias: false });
  renderer.setClearColor(0x101822);
  const canvas = renderer.domElement;
  canvas.setAttribute("aria-label", "3D Gaussian scene");
  const scene = new THREE.Scene();
  const { width, height, depth, focal } = info;
  const camera = new THREE.PerspectiveCamera(
    (2 * Math.atan(height / (2 * focal)) * 180) / Math.PI,
    width / height,
    0.01,
    10000,
  );
  const controls = new OrbitControls(camera, canvas);
  controls.target.set(0, 0, -depth);
  controls.minDistance = depth * 0.02;
  controls.maxDistance = depth * 12;
  controls.rotateSpeed = 0.32;
  controls.zoomSpeed = 0.7;
  // Camera poses are in the first frame's OpenCV coordinate system.
  // Transform both position and orientation to Three.js and preserve roll.
  const hints = new THREE.Points(
    new THREE.BufferGeometry(),
    new THREE.PointsMaterial({
      color: 0x57f6ff,
      size: 7,
      sizeAttenuation: false,
      depthTest: false,
      depthWrite: false,
      transparent: true,
    }),
  );
  hints.visible = false;
  hints.renderOrder = 12;
  scene.add(hints);
  const seek = (index: number, side = 0) => {
    hints.visible = false;
    const v = info.path?.[index];
    const rotation = new THREE.Quaternion();
    camera.position.set(0, 0, 0);
    if (v) {
      rotation.set(v.qx, -v.qy, -v.qz, v.qw).normalize();
      camera.position.set(v.x, -v.y, -v.z);
      camera.fov = (2 * Math.atan(height / (2 * v.fy)) * 180) / Math.PI;
      camera.updateProjectionMatrix();
      const e = camera.projectionMatrix.elements;
      e[0] = (2 * v.fx) / width;
      e[8] = 1 - (2 * (v.cx + 0.5)) / width;
      e[9] = (2 * (v.cy + 0.5)) / height - 1;
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    }
    camera.up.set(0, 1, 0).applyQuaternion(rotation);
    controls.target
      .set(0, 0, -depth)
      .applyQuaternion(rotation)
      .add(camera.position);
    camera.position.add(
      new THREE.Vector3(side * depth * 0.065, 0, 0).applyQuaternion(rotation),
    );
    controls.update();
  };
  seek(0);

  const texture = new THREE.DataTexture(
    pixels,
    textureWidth,
    pixels.length / (4 * textureWidth),
    THREE.RGBAFormat,
    THREE.FloatType,
  );
  texture.needsUpdate = true;
  // Draw a row of quads per instance. A million individual instances
  // cause severe stalls on software WebGL implementations.
  const rows = Math.ceil(order.length / textureWidth);
  const ids = new Float32Array(rows * textureWidth).fill(-1);
  ids.set(order);
  const drawOrder = new THREE.DataTexture(
    ids,
    textureWidth,
    rows,
    THREE.RedFormat,
    THREE.FloatType,
  );
  drawOrder.needsUpdate = true;
  const geometry = new THREE.InstancedBufferGeometry();
  const corners = new Float32Array(textureWidth * 12);
  const triangles = new Uint16Array(textureWidth * 6);
  for (let i = 0; i < textureWidth; i++) {
    corners.set([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 12 * i);
    const k = 4 * i;
    triangles.set([k, k + 1, k + 2, k, k + 2, k + 3], 6 * i);
  }
  geometry.setAttribute("position", new THREE.BufferAttribute(corners, 3));
  geometry.setIndex(new THREE.BufferAttribute(triangles, 1));
  geometry.instanceCount = rows;
  const viewport = new THREE.Vector2();
  const transforms = Array.from({ length: 25 }, () => new THREE.Matrix4());
  const material = new THREE.ShaderMaterial({
    defines: scan ? { SCAN: 1 } : {},
    vertexShader,
    fragmentShader,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    uniforms: {
      bodies: { value: transforms },
      drawOrder: { value: drawOrder },
      splats: { value: texture },
      viewport: { value: viewport },
    },
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  scene.add(mesh);

  let dirty = false;
  let busy = false,
    frame = 0;
  const sorted = new THREE.Vector3(0, 0, -1);
  const direction = new THREE.Vector3();
  const render = () => {
    frame = 0;
    camera.getWorldDirection(direction);
    if (busy) return;
    if (dirty || sorted.distanceToSquared(direction) > 1e-8) {
      dirty = false;
      busy = true;
      sorted.copy(direction);
      // Each transformed object needs a local projection axis and translation
      // offset so the worker can maintain a single global transparency order.
      const axes = scan
        ? transforms.map((transform) => {
            const e = transform.elements;
            return [0, 4, 8, 12].map(
              (j) =>
                direction.x * e[j] +
                direction.y * e[j + 1] +
                direction.z * e[j + 2],
            );
          })
        : undefined;
      worker.postMessage({
        direction: direction.toArray() satisfies Direction,
        axes,
      });
      return;
    }
    renderer.render(scene, camera);
  };
  const requestRender = () => {
    if (!frame) frame = requestAnimationFrame(render);
  };
  const layers =
    scan && model && events
      ? scanLayers(
          scan,
          model,
          scene,
          mesh,
          canvas,
          camera,
          transforms,
          pixels,
          () => {
            dirty = true;
            requestRender();
          },
          events,
        )
      : undefined;
  controls.addEventListener("change", requestRender);
  const resize = () => {
    const scale = Math.min(
      host.clientWidth / width,
      host.clientHeight / height,
    );
    if (!scale) return;
    renderer.setPixelRatio(
      Math.min(devicePixelRatio, 2, 1800 / (scale * Math.max(width, height))),
    );
    renderer.setSize(Math.round(width * scale), Math.round(height * scale));
    renderer.getDrawingBufferSize(viewport);
    requestRender();
  };
  const observer = new ResizeObserver(resize);
  host.appendChild(canvas);
  observer.observe(host);
  resize();
  return {
    layers,
    update(next: Float32Array) {
      ids.set(next);
      drawOrder.needsUpdate = true;
      busy = false;
      renderer.render(scene, camera);
      camera.getWorldDirection(direction);
      if (dirty || sorted.distanceToSquared(direction) > 1e-8) requestRender();
    },
    preview(id: number) {
      const object = scan?.doc.objects[id - 1];
      const next = object?.next_view;
      if (!object || !next?.position) return;
      seek(next.reference);
      controls.target.set(...object.box.center);
      camera.position.set(...next.position);
      camera.up.fromArray(object.box.rotation.map((row) => row[1]));
      controls.update();
      hints.geometry.dispose();
      hints.geometry = new THREE.BufferGeometry().setFromPoints(
        next.markers.map((p) => new THREE.Vector3(...p)),
      );
      hints.visible = true;
      requestRender();
    },
    hideHints() {
      hints.visible = false;
      requestRender();
    },
    move(side: number, index: number) {
      seek(index, side);
      requestRender();
    },
    dispose() {
      hints.geometry.dispose();
      hints.material.dispose();
      layers?.dispose();
      observer.disconnect();
      controls.dispose();
      cancelAnimationFrame(frame);
      drawOrder.dispose();
      texture.dispose();
      material.dispose();
      geometry.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
    },
  };
}

export function showSplats(
  host: HTMLElement,
  file: Blob,
  ready: (info: SplatInfo) => void,
  fail: (message: string) => void,
  scan?: Scan,
  events?: ScanEvents,
) {
  const worker = new Worker(new URL("./splat.worker.ts", import.meta.url), {
    type: "module",
  });
  let view: ReturnType<typeof createView> | undefined;
  const controller = new AbortController();
  let model: THREE.Group | undefined;
  let closed = false;
  worker.onerror = () => fail("Could not start the Gaussian viewer.");
  worker.onmessage = ({ data }) => {
    if (closed) return;
    if (data.error) {
      fail(data.error);
      return;
    }
    if (view) {
      view.update(data.order);
      return;
    }
    try {
      if (
        scan &&
        (!data.info.path ||
          data.info.path.length !== scan.doc.input_frames.length ||
          data.info.path.some(
            (v: { frame: number }, i: number) =>
              v.frame !== scan.doc.input_frames[i],
          ))
      ) {
        fail("The camera path does not match this scan.");
        return;
      }
      view = createView(
        host,
        worker,
        data.pixels,
        data.order,
        data.info,
        scan,
        model,
        events,
      );
      ready(data.info);
    } catch (error) {
      fail(
        error instanceof Error && scan
          ? error.message
          : "The Gaussian viewer requires WebGL 2. Enable hardware acceleration and reload.",
      );
    }
  };
  file
    .arrayBuffer()
    .then(async (buffer) => {
      if (scan)
        model = await parseModel(
          await scan.glb.arrayBuffer(),
          controller.signal,
        );
      if (!closed)
        worker.postMessage({ buffer, labels: scan?.splats }, [buffer]);
    })
    .catch(() => {
      if (!closed) fail("Could not read this file.");
    });
  return {
    get layers() {
      return view?.layers;
    },
    preview: (id: number) => view?.preview(id),
    hideHints: () => view?.hideHints(),
    move: (side: number, index = 0) => view?.move(side, index),
    dispose() {
      closed = true;
      controller.abort();
      if (!view && model) free(model);
      worker.terminate();
      view?.dispose();
    },
  };
}

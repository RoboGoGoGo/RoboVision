import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { textureWidth, type SplatInfo, type Direction } from "./splat-data";

// Project each ellipsoid into the camera's image plane, then use the two
// principal axes of its 2D covariance to cover three standard deviations.
const vertexShader = `
uniform highp sampler2D splats;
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
  vec3 p=(viewMatrix*vec4(center.xyz,1.)).xyz;
  vec4 a=readSplat(index+1);
  vec4 b=readSplat(index+2);
  if(p.z>=-0.01 || b.z<0.0039){
    gl_Position=vec4(2.,2.,2.,1.);
    return;
  }
  mat3 cov=mat3(a.xyz,vec3(a.y,a.w,b.x),vec3(a.z,b.x,b.y));
  vec2 factor=vec2(projectionMatrix[0][0],projectionMatrix[1][1])*viewport/(-2.*p.z);
  vec3 dx=(vec3(1.,0.,-p.x/p.z)*mat3(viewMatrix))*factor.x;
  vec3 dy=(vec3(0.,1.,-p.y/p.z)*mat3(viewMatrix))*factor.y;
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
  const seek = (index: number, side = 0) => {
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
  const material = new THREE.ShaderMaterial({
    vertexShader,
    fragmentShader,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    uniforms: {
      drawOrder: { value: drawOrder },
      splats: { value: texture },
      viewport: { value: viewport },
    },
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  scene.add(mesh);

  let busy = false,
    frame = 0;
  const sorted = new THREE.Vector3(0, 0, -1);
  const direction = new THREE.Vector3();
  const render = () => {
    frame = 0;
    camera.getWorldDirection(direction);
    if (busy) return;
    if (sorted.distanceToSquared(direction) > 1e-8) {
      busy = true;
      sorted.copy(direction);
      worker.postMessage(direction.toArray() satisfies Direction);
      return;
    }
    renderer.render(scene, camera);
  };
  const requestRender = () => {
    if (!frame) frame = requestAnimationFrame(render);
  };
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
    update(next: Float32Array) {
      ids.set(next);
      drawOrder.needsUpdate = true;
      busy = false;
      renderer.render(scene, camera);
      camera.getWorldDirection(direction);
      if (sorted.distanceToSquared(direction) > 1e-8) requestRender();
    },
    move(side: number, index: number) {
      seek(index, side);
      requestRender();
    },
    dispose() {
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
) {
  const worker = new Worker(new URL("./splat.worker.ts", import.meta.url), {
    type: "module",
  });
  let view: ReturnType<typeof createView> | undefined;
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
      view = createView(host, worker, data.pixels, data.order, data.info);
      ready(data.info);
    } catch {
      fail(
        "The Gaussian viewer requires WebGL 2. Enable hardware acceleration and reload.",
      );
    }
  };
  file
    .arrayBuffer()
    .then((buffer) => {
      if (!closed) worker.postMessage(buffer, [buffer]);
    })
    .catch(() => {
      if (!closed) fail("Could not read this file.");
    });
  return {
    move: (side: number, index = 0) => view?.move(side, index),
    dispose() {
      closed = true;
      worker.terminate();
      view?.dispose();
    },
  };
}

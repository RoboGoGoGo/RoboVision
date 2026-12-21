import * as T from "three";

// Project the original silhouette of a moved object onto the support. This
// pass writes only background color. It cannot be picked or make contact.
export function supportFill(
  scene: T.Scene,
  parts: T.Mesh[],
  pixels: Float32Array,
  toPlane: T.Matrix4,
  half: number[],
) {
  const size = 64;
  const rgb = new Float32Array(size * size * 3),
    weights = new Float32Array(size * size);
  const p = new T.Vector3();
  for (let i = 0; i < pixels.length; i += 12) {
    const alpha = pixels[i + 10];
    if (alpha < 0.15 || pixels[i + 11] !== 0) continue;
    p.fromArray(pixels, i).applyMatrix4(toPlane);
    if (Math.abs(p.y - half[1]) > Math.max(half[1] * 4, 0.02)) continue;
    const x = Math.floor(((p.x / half[0] + 1) * size) / 2),
      y = Math.floor(((p.z / half[2] + 1) * size) / 2);
    if (x < 0 || x >= size || y < 0 || y >= size) continue;
    const j = y * size + x;
    weights[j] += alpha;
    for (let c = 0; c < 3; c++)
      rgb[3 * j + c] += ((pixels[i + 3] >> (8 * c)) & 255) * alpha;
  }
  if (weights.filter((w) => w > 0).length < 12) return;
  for (let j = 0; j < weights.length; j++) {
    if (weights[j]) for (let c = 0; c < 3; c++) rgb[j * 3 + c] /= weights[j];
  }
  // Interpolate the masked cells from their nearest ring of observed colors.
  for (let pass = 0; pass < 2 * size; pass++) {
    let changed = false;
    for (let j = 0; j < weights.length; j++) {
      if (weights[j]) continue;
      let count = 0;
      for (const k of [j - size, j + size, j - 1, j + 1]) {
        if (!(weights[k] > 0) || Math.abs((k % size) - (j % size)) > 1)
          continue;
        for (let c = 0; c < 3; c++) rgb[3 * j + c] += rgb[3 * k + c];
        count++;
      }
      if (count) {
        changed = true;
        weights[j] = -1;
        for (let c = 0; c < 3; c++) rgb[3 * j + c] /= count;
      }
    }
    if (!changed) break;
    for (let j = 0; j < weights.length; j++) if (weights[j] < 0) weights[j] = 1;
  }
  // Suppress streaks donated by clutter along the outline of the object.
  const data = new Uint8Array(size * size * 4);
  const neighbours: number[] = [];
  for (let j = 0; j < weights.length; j++) {
    neighbours.length = 0;
    const x = j % size,
      y = Math.floor(j / size);
    for (let v = Math.max(0, y - 3); v <= Math.min(size - 1, y + 3); v++)
      for (let u = Math.max(0, x - 3); u <= Math.min(size - 1, x + 3); u++)
        neighbours.push(3 * (v * size + u));
    neighbours.sort((a, b) => rgb[a + 1] - rgb[b + 1]);
    const trim = Math.floor(neighbours.length / 3);
    for (let c = 0; c < 3; c++) {
      let total = 0;
      for (let k = trim; k < neighbours.length - trim; k++)
        total += rgb[neighbours[k] + c];
      data[4 * j + c] = Math.round(total / (neighbours.length - 2 * trim));
    }
    data[j * 4 + 3] = 255;
  }
  const map = new T.DataTexture(data, size, size);
  map.minFilter = map.magFilter = T.LinearFilter;
  map.needsUpdate = true;
  const material = new T.ShaderMaterial({
    uniforms: {
      supportTexture: { value: map },
      toPlane: { value: toPlane },
      halfSize: { value: new T.Vector3(...half) },
    },
    side: T.DoubleSide,
    depthWrite: false,
    depthTest: false,
    vertexShader: `
    uniform mat4 toPlane;
    varying vec3 localPoint;
    void main(){
      localPoint=(toPlane*vec4(position,1.)).xyz;
      gl_Position=projectionMatrix*viewMatrix*vec4(position,1.);
    }`,
    fragmentShader: `
    uniform sampler2D supportTexture;
    uniform mat4 toPlane;
    uniform vec3 halfSize;
    varying vec3 localPoint;
    void main(){
      vec3 eye=(toPlane*vec4(cameraPosition,1.)).xyz;
      vec3 ray=localPoint-eye;
      if(eye.y<=halfSize.y||ray.y>=-0.00001)discard;
      vec2 point=eye.xz+ray.xz*((halfSize.y-eye.y)/ray.y);
      vec2 uv=0.5+0.5*point/halfSize.xz;
      if(any(lessThan(uv,vec2(0.)))||any(greaterThan(uv,vec2(1.))))discard;
      gl_FragColor=texture2D(supportTexture,uv);
    }`,
  });
  const identity = new T.Matrix4();
  const patches = parts.slice(1).map((part) => {
    const patch = new T.Mesh(part.geometry, material);
    patch.renderOrder = -1;
    patch.visible = false;
    scene.add(patch);
    return patch;
  });
  return {
    update(enabled: boolean) {
      patches.forEach(
        (patch, i) =>
          (patch.visible = enabled && !parts[i + 1].matrix.equals(identity)),
      );
    },
    dispose() {
      for (const patch of patches) scene.remove(patch);
      map.dispose();
      material.dispose();
    },
  };
}

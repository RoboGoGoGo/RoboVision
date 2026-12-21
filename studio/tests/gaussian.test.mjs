import { sharpFixture as scene } from "./gaussian-fixture.mjs";
import assert from "node:assert/strict";
import test from "node:test";
import { getGaussian, postGaussian } from "../src/server/gaussian.ts";
import { decodeSharp, depthSorter } from "../src/viewer/splat-data.ts";

test("Gaussian prediction rejects cross-site, oversized and non-image requests before invoking Python", async () => {
  const url = "http://localhost:3020/api/gaussian";
  assert.equal(
    getGaussian(new Request(url, { headers: { host: "outside" } })).status,
    403,
  );
  for (const [headers, expected] of [
    [{ host: "outside" }, 403],
    [{ origin: "https://outside.test" }, 403],
    [{ "sec-fetch-site": "cross-site" }, 403],
    [{ "content-type": "application/octet-stream" }, 415],
    [{ "content-length": "16777217" }, 413],
    [{ "content-length": "0" }, 413],
  ]) {
    const response = await postGaussian(
      new Request(url, {
        method: "POST",
        headers: {
          host: "localhost:3020",
          "content-type": "image/png",
          ...headers,
        },
        body: "invalid",
      }),
    );
    assert.equal(response.status, expected);
  }
});

test("SHARP decoding transforms coordinates and rotates the anisotropic covariance", () => {
  const { buffer } = scene();
  const { info, pixels, positions } = decodeSharp(buffer);
  assert.deepEqual(info, {
    count: 1,
    width: 256,
    height: 192,
    focal: 202,
    depth: 3,
  });
  assert.deepEqual([...positions], [1, -2, -3]);
  assert.equal(pixels[3], 0x808080);
  assert.equal(pixels[4], 1);
  assert.equal(pixels[7], 4);
  assert.equal(pixels[9], 1);
  assert.equal(pixels[10], 0.5);
});

test("SHARP decoder rejects meshes, bad camera data, nonfinite geometry and truncated files", () => {
  const { buffer, vertex, camera } = scene();
  assert.throws(() => decodeSharp(new ArrayBuffer(200)), /SHARP/);
  assert.throws(() => decodeSharp(buffer.slice(0, -1)), /SHARP/);
  camera.setFloat32(64, 0, true);
  assert.throws(() => decodeSharp(buffer), /camera/);
  camera.setFloat32(64, 202, true);
  vertex.setFloat32(4, NaN, true);
  assert.throws(() => decodeSharp(buffer), /parameters/);
});

test("changing direction reorders splats far to near and preserves ties", () => {
  const sort = depthSorter(new Float32Array([1, 0, -1, 2, 0, -3, 0, 0, -1]));
  assert.deepEqual([...sort([0, 0, -1])], [1, 0, 2]);
  assert.deepEqual([...sort([-1, 0, 0])], [2, 0, 1]);
  assert.deepEqual([...sort([0, 1, 0])], [0, 1, 2]);
});

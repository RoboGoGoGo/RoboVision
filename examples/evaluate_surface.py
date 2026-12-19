"""Predict depth at later YCB-Video cameras from one RGB view. Requires numba."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numba import njit
from PIL import Image

from robovision.camera import Camera
from robovision.monocular import depth_model, estimate_depth
from robovision.surface import anchor_depth, triangulate


@njit
def raster(xy, z, faces, height, width):
    """Render axial depth with perspective-correct interpolation and a z buffer."""
    out = np.full((height, width), np.inf)
    for i, j, k in faces:
        if min(z[i], z[j], z[k]) <= 0:
            continue
        x0, y0 = xy[i]
        x1, y1 = xy[j]
        x2, y2 = xy[k]
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < 1e-10:
            continue
        for y in range(
            max(0, int(np.ceil(min(y0, y1, y2)))), min(height, int(np.floor(max(y0, y1, y2))) + 1)
        ):
            for x in range(
                max(0, int(np.ceil(min(x0, x1, x2)))),
                min(width, int(np.floor(max(x0, x1, x2))) + 1),
            ):
                b = ((x - x0) * (y2 - y0) - (y - y0) * (x2 - x0)) / area
                c = ((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)) / area
                a = 1 - b - c
                if min(a, b, c) >= -1e-8:
                    depth = 1 / (a / z[i] + b / z[j] + c / z[k])
                    out[y, x] = min(depth, out[y, x])
    return out


def camera(row):
    k = np.asarray(row["cam_K"])[[0, 4, 2, 5]]
    rotation = np.asarray(row["cam_R_w2c"]).reshape(3, 3)
    translation = np.asarray(row["cam_t_w2c"]) * 0.001
    return k, rotation, translation


def predict(first, depth, targets):
    intr, r, t = camera(first)
    source = Camera(intr, (0, -1, 0), 1.0)
    vertices, faces, _ = triangulate(source, depth)
    xyz = (vertices - [0, 0, 1]) @ source.basis
    world = (xyz - t) @ r
    for row, reference in targets:
        k, r2, t2 = camera(row)
        points = world @ r2.T + t2
        z = points[:, 2]
        uv = points[:, :2] / np.maximum(z[:, None], 1e-8) * k[:2] + k[2:]
        result = raster(uv, z, faces, *reference.shape)
        valid = reference > 0
        observed = valid & np.isfinite(result)
        error = abs(reference - result)
        yield [
            float(observed.sum() / valid.sum()),
            float((valid & (error <= 0.05)).sum() / valid.sum()),
            float(np.median(error[observed])) if np.any(observed) else None,
        ]


def evaluate(archive, predictors):
    result = {}
    with ZipFile(archive) as z:
        for path in sorted(n for n in z.namelist() if n.endswith("/scene_camera.json")):
            root = path.rsplit("/", 1)[0]
            rows = json.loads(z.read(path))
            ids = sorted(rows, key=int)
            first = ids[0]

            def read(folder, key, root=root):
                raw = z.read(f"{root}/{folder}/{int(key):06d}.png")
                return Image.open(io.BytesIO(raw))

            frame = read("rgb", first).convert("RGB")
            k, _, _ = camera(rows[first])
            estimates = {
                name: estimate_depth(model, frame, k) for name, model in predictors.items()
            }
            # Use one measured depth from the input only for the anchored controls.
            source = np.asarray(read("depth", first)) * rows[first]["depth_scale"] * 0.001
            h, w = source.shape
            patch = np.s_[h // 2 - 5 : h // 2 + 6, w // 2 - 5 : w // 2 + 6]
            sensor = source[patch]
            if not (sensor > 0).any():
                raise ValueError("Missing center depth anchor")
            anchor = np.median(sensor[sensor > 0])
            for name, d in list(estimates.items()):
                estimates[name + "_anchor"] = d * anchor_depth(d, (w // 2, h // 2, anchor))
            estimates["flat_anchor"] = np.full(source.shape, anchor)
            estimates["sensor"] = source
            held = [ids[i] for i in (4, 8, 12)]
            targets = [
                (rows[i], np.asarray(read("depth", i)) * rows[i]["depth_scale"] * 0.001)
                for i in held
            ]
            scores = {name: list(predict(rows[first], d, targets)) for name, d in estimates.items()}
            result[root] = {"input": first, "targets": held, "scores": scores}
    return result


def summarize(result):
    def mean(values):
        return round(float(np.mean(values)), 5)

    summary = {}
    for method in next(iter(result.values()))["scores"]:
        trials = [row for scene in result.values() for row in scene["scores"][method]]
        summary[method] = {
            "coverage": mean([r[0] for r in trials]),
            "within_5cm": mean([r[1] for r in trials]),
            "mean_of_medians_m": mean([r[2] for r in trials if r[2] is not None]),
            "views": len(trials),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--indoor", type=Path, required=True)
    parser.add_argument("--da3", type=Path, required=True)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    predictors = {
        name: depth_model(name, device=args.device, model_dir=getattr(args, name))
        for name in ("indoor", "da3")
    }
    results = evaluate(args.archive, predictors)
    summary = summarize(results)
    with args.o.open("x") as f:
        json.dump({"summary": summary, "scenes": results}, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(summary, indent=2))

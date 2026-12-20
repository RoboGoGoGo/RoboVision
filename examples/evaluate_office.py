"""Estimate a TUM Freiburg 1 room from color frames and test withheld camera views."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from scipy.spatial.transform import Rotation

from robovision.rgbmap import MultiView

K = (517.3, 516.5, 318.6, 255.3)


def compare(root, predict):
    colors = np.loadtxt(root / "rgb.txt", dtype=str)
    times = colors[:, 0].astype(float)
    depths = np.loadtxt(root / "depth.txt", dtype=str)
    stamps = depths[:, 0].astype(float)
    trajectory = np.loadtxt(root / "groundtruth.txt")

    def nearest(ts, i):
        j = int(abs(ts - times[i]).argmin())
        if abs(ts[j] - times[i]) > 0.02:
            raise ValueError(f"No observation near frame {i}")
        return j

    def pose(i):
        row = trajectory[nearest(trajectory[:, 0], i)]
        m = np.eye(4)
        m[:3, 3] = row[1:4]
        m[:3, :3] = Rotation.from_quat(row[4:]).as_matrix()
        return m

    def depth(i):
        return np.asarray(Image.open(root / depths[nearest(stamps, i), 1]), float) / 5000

    scores = []
    for i in range(0, 1300, 120):
        idx = i + 10 * np.arange(8)
        held = i + np.array([15, 45, 75])
        sweep = predict([root / p for p in colors[idx, 1]])
        # Align only the origin at the first frame. Never fit scale or camera
        # motion to the test trajectory.
        first = np.linalg.inv(pose(i))
        source = depth(i)
        # Select by missingness and distance only. Some center pixels have no range.
        y, x = np.nonzero(uniform_filter((source > 0).astype(float), 11, mode="constant") >= 0.80)
        if not len(x):
            raise ValueError("No valid range patch")
        n = np.argmin((y - 240) ** 2 + (x - 320) ** 2)
        u, v = int(x[n]), int(y[n])
        patch = source[v - 5 : v + 6, u - 5 : u + 6]
        anchor = (u, v, float(np.median(patch[patch > 0])))
        row = {"inputs": idx.tolist(), "held": held.tolist(), "anchor": anchor}
        for name, reference in [("rgb", None), ("measured_anchor", anchor)]:
            scale = sweep.scale(reference)
            rel = first @ np.stack([pose(j) for j in idx])
            distance = np.linalg.norm(rel[1:, :3, 3] - scale * sweep.poses[1:, :3, 3], axis=1)
            angle = Rotation.from_matrix(
                rel[1:, :3, :3].transpose(0, 2, 1) @ sweep.poses[1:, :3, :3]
            ).magnitude()
            record = {
                "scale": scale,
                "camera_error_m": float(distance.mean()),
                "camera_error_deg": float(np.rad2deg(angle.mean())),
            }
            for limit in (1, 8):
                world = sweep.integrate(anchor=reference, limit=limit)
                trials = []
                for j in held:
                    truth = depth(j)
                    estimate = world.render(K, first @ pose(j), truth.shape)
                    errors = abs(estimate[truth > 0] - truth[truth > 0])
                    trials.append(
                        [float(np.isfinite(errors).mean()), float((errors <= 0.1).mean())]
                    )
                record[f"map_{limit}"] = trials
            row[name] = record
        scores.append(row)
        print(i, flush=True)
    return scores


def summarize(rows):
    result = {}
    for name in ("rgb", "measured_anchor"):
        report = {
            k: round(float(np.mean([r[name][k] for r in rows])), 5)
            for k in ("camera_error_deg", "camera_error_m")
        }
        for key in ("map_1", "map_8"):
            values = np.vstack([r[name][key] for r in rows])
            report[key] = {
                "views": len(values),
                "coverage": round(float(values[:, 0].mean()), 5),
                "within_10cm": round(float(values[:, 1].mean()), 5),
            }
        result[name] = report
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--calibrated", action="store_true")
    args = parser.parse_args()
    model = MultiView(args.model_dir)
    rows = compare(
        args.root, lambda images: model(images, intrinsics=K if args.calibrated else None)
    )
    summary = summarize(rows)
    with args.output.open("x") as f:
        json.dump({"summary": summary, "sweeps": rows}, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(summary, indent=2))

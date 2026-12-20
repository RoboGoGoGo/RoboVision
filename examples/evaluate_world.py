"""Compare maps from one or four posed input views at three held-out YCB-Video cameras."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from robovision.monocular import depth_model, estimate_depth
from robovision.registration import Frame
from robovision.surface import anchor_depth
from robovision.world import World, refine_depths


def camera(row):
    k = np.asarray(row["cam_K"])[[0, 4, 2, 5]]
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(row["cam_R_w2c"]).reshape(3, 3)
    pose[:3, 3] = np.asarray(row["cam_t_w2c"]) * 0.001
    return k, np.linalg.inv(pose)


def evaluate(archive, predictor):
    results = {}
    with ZipFile(archive) as z:
        for path in sorted(n for n in z.namelist() if n.endswith("/scene_camera.json")):
            root = path.rsplit("/", 1)[0]
            rows = json.loads(z.read(path))
            ids = sorted(rows, key=int)
            inputs = ids[:4]
            held = [ids[i] for i in (4, 8, 12)]

            def read(folder, key, root=root):
                raw = z.read(f"{root}/{folder}/{int(key):06d}.png")
                return np.asarray(Image.open(io.BytesIO(raw)))

            frames, poses = [], []
            for key in inputs:
                k, pose = camera(rows[key])
                rgb = read("rgb", key)
                predicted = estimate_depth(predictor, rgb, k)
                frames.append(Frame(rgb, tuple(k), depth=predicted))
                poses.append(pose)
            guided = refine_depths(frames, poses)
            depths = {
                "da3": [f.depth for f in frames],
                "triangulated_da3": [d for d, _ in guided],
                "sensor": [read("depth", key) * rows[key]["depth_scale"] * 0.001 for key in inputs],
            }
            reference = depths["sensor"][0]
            h, w = reference.shape
            patch = reference[h // 2 - 5 : h // 2 + 6, w // 2 - 5 : w // 2 + 6]
            if not np.any(patch > 0):
                raise ValueError("No anchor on first frame")
            anchor = (w // 2, h // 2, np.median(patch[patch > 0]))
            for name in ("da3", "triangulated_da3"):
                scale = anchor_depth(depths[name][0], anchor)
                depths[name + "_anchor"] = [depth * scale for depth in depths[name]]
            targets = [
                (*camera(rows[i]), read("depth", i) * rows[i]["depth_scale"] * 0.001) for i in held
            ]
            scores = {}
            for name, maps in depths.items():
                world = World()
                for n, (frame, pose, depth) in enumerate(zip(frames, poses, maps, strict=True), 1):
                    world.update(frame.rgb, depth, frame.intrinsics, pose)
                    if n == 1 and name.startswith("triangulated_da3"):
                        continue  # Even its first depth uses all four views.
                    if n not in (1, 4):
                        continue
                    trials = []
                    for k, target_pose, truth in targets:
                        estimated = world.render(k, target_pose, truth.shape)
                        valid = truth > 0
                        error = abs(estimated[valid] - truth[valid])
                        trials.append(
                            [float(np.isfinite(error).mean()), float((error <= 0.05).mean())]
                        )
                    scores[f"{name}_{n}"] = trials
            results[root] = {
                "inputs": inputs,
                "targets": held,
                "scores": scores,
                "matches": [d["samples"] for _, d in guided],
            }
            print(root, flush=True)
    return results


def summarize(results):
    summary = {}
    for method in next(iter(results.values()))["scores"]:
        trials = [v for row in results.values() for v in row["scores"][method]]
        summary[method] = dict(
            zip(("coverage", "within_5cm"), np.mean(trials, axis=0).round(5), strict=True)
        )
        summary[method]["views"] = len(trials)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--da3", type=Path, required=True)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    results = evaluate(args.archive, depth_model("da3", device=args.device, model_dir=args.da3))
    summary = summarize(results)
    with args.o.open("x") as f:
        json.dump({"summary": summary, "scenes": results}, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(summary, indent=2))

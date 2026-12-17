"""Recover the first available frame of each YCB-V scene, then compare object centers."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from evaluate_real import photo
from scipy.optimize import linear_sum_assignment

import robovision as rv


def score(scene, observations, truth):
    objects = [n for n in scene.nodes if n.role == "object" or n.role == "container"]
    masks = [observations[int(n.name.split("_")[1])].mask for n in objects]
    iou = np.zeros((len(masks), len(truth)))
    for i, a in enumerate(masks):
        for j, (b, _) in enumerate(truth):
            iou[i, j] = (a & b).sum() / max(1, (a | b).sum())
    distances = []
    for i, j in zip(*linear_sum_assignment(-iou), strict=True):
        if iou[i, j] < 0.5:
            continue
        # Compare in camera coordinates, independent of support origin and yaw convention.
        center = objects[i].place.bounds.mean(axis=0)
        predicted = (center - [0, 0, scene.camera.height_m]) @ scene.camera.basis
        distances.append(float(np.linalg.norm(predicted - truth[j][1])))
    return distances


def frames(directory, *, middle=False):
    with ZipFile(directory / "ycbv_test_bop19.zip") as data:
        for path in sorted(n for n in data.namelist() if n.endswith("/scene_camera.json")):
            root = path.rsplit("/", 1)[0]
            camera, poses, info = [
                json.loads(data.read(f"{root}/{n}.json"))
                for n in ("scene_camera", "scene_gt", "scene_gt_info")
            ]
            keys = sorted(camera, key=int)
            key = keys[len(keys) // 2 if middle else 0]
            frame = f"{int(key):06d}"
            c = camera[key]
            rgb = photo(data, f"{root}/rgb/{frame}.png")
            depth = np.asarray(photo(data, f"{root}/depth/{frame}.png")) * c["depth_scale"] * 0.001
            k = np.array(c["cam_K"])[[0, 4, 2, 5]]
            up = np.array(c["cam_R_w2c"]).reshape(3, 3)[:, 2]
            truth = []
            for i, p in enumerate(poses[key]):
                if info[key][i]["visib_fract"] < 0.5:
                    continue
                mask = np.asarray(photo(data, f"{root}/mask_visib/{frame}_{i:06d}.png")) > 0
                truth.append((mask, np.array(p["cam_t_m2c"]) * 0.001))
            yield root, frame, rgb, depth, k, up, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--depth-dir", type=Path)
    parser.add_argument("--clip-dir", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model = rv.Segmenter(device=args.device)
    predictor = rv.IndoorDepth(device=args.device, model_dir=args.depth_dir)
    clip = rv.Recognizer(device=args.device, model_dir=args.clip_dir)
    rows = []
    for root, _frame, rgb, depth, k, up, truth in frames(args.directory):
        supplied = [rv.Instance("object", 1.0, mask) for mask, _ in truth]
        automatic = model(rgb)
        for mode, observations, options in (
            ("sensor", supplied, {"intrinsics": k, "up": up, "depth": depth}),
            ("rgb", automatic, {"predictor": predictor, "recognizer": clip}),
        ):
            result = {"scene": root, "mode": mode, "targets": len(truth), "errors_m": []}
            rows.append(result)
            try:
                scene = rv.capture(rgb, instances=observations, **options)
            except ValueError as error:
                result["failure"] = str(error)
                print(root, mode, error, flush=True)
                continue
            scene.save(args.output / mode / root.split("/")[-1])
            result["errors_m"] = score(scene, observations, truth)
            result["findings"] = rv.validate(scene)["issues"]
            result["nodes"] = len(scene.nodes)
            refined = rv.refine(scene)
            result["refined_errors_m"] = score(refined, observations, truth)
            result["refined_findings"] = rv.validate(refined)["issues"]
            print(
                root,
                mode,
                len(scene.nodes),
                "nodes",
                len(result["errors_m"]),
                "matches",
                len(result["findings"]),
                "findings",
                flush=True,
            )
    (args.output / "evaluation.json").write_text(json.dumps(rows, indent=2))
    for mode in ("sensor", "rgb"):
        cohort = [r for r in rows if r["mode"] == mode]
        distances = [err for r in cohort for err in r["errors_m"]]
        refined_distances = [d for r in cohort for d in r.get("refined_errors_m", [])]
        print(
            mode,
            "refined median/p90 mm",
            np.percentile(refined_distances, [50, 90]) * 1000 if refined_distances else None,
            "clean",
            sum(r.get("refined_findings") == [] for r in cohort),
            "findings",
            sum(len(r.get("refined_findings", [])) for r in cohort),
        )
        print(
            mode,
            len(distances),
            "of",
            sum(r["targets"] for r in cohort),
            "matches",
            "median/p90 center distance (mm)",
            np.percentile(distances, [50, 90]) * 1000 if distances else None,
            "clean scenes",
            sum(r.get("findings") == [] for r in cohort),
            "/",
            len(cohort),
        )


if __name__ == "__main__":
    main()

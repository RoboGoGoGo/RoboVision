"""Compare static association methods on the same selected images, poses and masks."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from evaluate_real import photo
from PIL import Image
from real_metrics import assignment, overlap
from scipy.optimize import linear_sum_assignment

import robovision as rv


def inputs(take):
    calibration = take.data["calibration"]
    views, poses, found = [], [], []
    for row in take.data["frames"]:
        rgb = np.asarray(Image.open(BytesIO(take.read(row["rgb"]))).convert("RGB"))
        depth = np.load(BytesIO(take.read(row["depth_m"])), allow_pickle=False)
        frame = rv.Frame(rgb, calibration["intrinsics"], depth=depth)
        views.append(rv.Keyframe(row["frame"], frame, 0.0, 1.0))
        poses.append(np.asarray(row["world_from_camera"]))
        items = []
        for r in row["objects"].values():
            mask = np.asarray(Image.open(BytesIO(take.read(r["mask"])))) > 0
            items.append(rv.Instance(r["label"], r["score"], mask))
        found.append(items)
    relative = tuple(np.linalg.inv(p) @ poses[0] for p in poses)
    return views, found, rv.Registration(relative, (), calibration["scale_source"])


def correspondences(z, row, views, detections):
    root = row["scene"]
    info = json.loads(z.read(root + "/scene_gt_info.json"))
    truth = json.loads(z.read(root + "/scene_gt.json"))
    if len({tuple(x["obj_id"] for x in truth[k]) for k in row["inputs"]}) != 1:
        raise ValueError("Need a consistent object order")
    eligible = 0
    hits = []
    for v, items in zip(views, detections, strict=True):
        k = row["inputs"][v.index]
        targets = [j for j, t in enumerate(info[k]) if t["visib_fract"] >= 0.5]
        eligible += len(targets)
        scores = np.zeros((len(items), len(targets)))
        for j, idx in enumerate(targets):
            mask = np.asarray(photo(z, f"{root}/mask_visib/{int(k):06d}_{idx:06d}.png")) > 0
            scores[:, j] = [overlap(it.mask, mask) for it in items]
        hits.append({id(items[i]): targets[j] for i, j in assignment(scores)})
    return eligible, hits


def continuity(tracks, hits):
    indices = sorted({j for frame in hits for j in frame.values()})
    counts = np.zeros((len(tracks), len(indices)), int)
    history = [[] for _ in indices]
    for t, track in enumerate(tracks):
        for i, item in track.observations.items():
            target = hits[i].get(id(item))
            if target is not None:
                j = indices.index(target)
                counts[t, j] += 1
                history[j].append((i, t))
    a, b = linear_sum_assignment(counts, maximize=True)
    switches = 0
    for sequence in history:
        names = [t for _, t in sorted(sequence)]
        switches += sum(x != y for x, y in zip(names, names[1:], strict=False))
    return {
        "tracks": len(tracks),
        "consistent_matches": int(counts[a, b].sum()),
        "switches": switches,
        "mixed_tracks": int(((counts > 0).sum(axis=1) > 1).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--mode", default="video-depth")
    parser.add_argument(
        "--gap-test",
        type=int,
        default=0,
        help="Hide detections in this many middle views, set the local gap limit one view shorter and test re-identification",
    )
    args = parser.parse_args()
    if args.gap_test < 0:
        parser.error("Choose a nonnegative gap")
    meta = json.loads((args.capture / "capture.json").read_bytes())
    with ZipFile(args.archive) as z:
        results = []
        for row in meta["rows"]:
            if row["mode"] != args.mode:
                continue
            if row.get("error"):
                raise ValueError("All sequences need recordings to compare tracking")
            sid = Path(row["scene"]).name
            take = rv.Recording.load(args.capture / sid / args.mode / "recording")
            views, found, registration = inputs(take)
            gap = 4
            if args.gap_test:
                if len(views) < args.gap_test + 4:
                    raise ValueError("Keep at least two views on both sides of the gap")
                start = (len(views) - args.gap_test) // 2
                found[start : start + args.gap_test] = [[] for _ in range(args.gap_test)]
                gap = args.gap_test - 1
            runs = {
                "flow": rv.associate(views, found, max_gap=gap),
                "surface": rv.associate(views, found, registration=registration, max_gap=gap),
                "revisit": rv.associate(
                    views, found, registration=registration, max_gap=gap, revisit=True
                ),
            }
            eligible, hits = correspondences(z, row, views, found)
            result = {
                "scene": sid,
                "frames": len(views),
                "eligible": eligible,
                "matches": sum(map(len, hits)),
            }
            for name, tracks in runs.items():
                result.update({f"{name}_{k}": v for k, v in continuity(tracks, hits).items()})
            print(sid, result["flow_switches"], result["surface_switches"], flush=True)
            results.append(result)
    if not results:
        raise ValueError("No matching sequences")
    summary = {k: sum(row[k] for row in results) for k in results[0] if k != "scene"}
    print(summary)
    suffix = f"-gap{args.gap_test}" if args.gap_test else ""
    (args.capture / f"{args.mode}-tracking{suffix}.json").write_text(
        json.dumps({"summary": summary, "rows": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

"""Test object naming on local uCO3D sweeps or annotated YCB-Video tracks."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from evaluate_real import photo

import robovision as rv
from robovision.labels import consensus, view_rankings
from robovision.refinement import refine_cameras

# One exact class per item. Names are fixed before scoring. They never enter
# segmentation, camera estimation or the input to the image encoder.
ALIASES = {
    "helicopter": "toy helicopter",
    "pinecone": "pine cone",
    "truck": "toy truck",
    "first-aid_kit": "first aid kit",
    "mouse_computer_equipment": "computer mouse",
    "motor": "electric motor",
    "speaker_stero_equipment": "loudspeaker",
    "motor_vehicle": "toy car",
    "orange_fruit": "orange",
    "cap_headwear": "cap",
    "sharpener": "pencil sharpener",
    "bait": "fishing lure",
    "fireplug": "fire hydrant",
    "hand_towel": "towel",
    "wineglass": "wine glass",
    "perfume": "perfume bottle",
    "cooker": "pressure cooker",
    "pot": "cooking pot",
    "thread": "spool of thread",
}
YCB = (
    "can of coffee",
    "box of crackers",
    "box of sugar",
    "can of tomato soup",
    "mustard bottle",
    "can of tuna",
    "box of pudding mix",
    "box of gelatin",
    "can of meat",
    "banana",
    "pitcher",
    "bottle of cleaning liquid",
    "bowl",
    "mug",
    "cordless drill",
    "block of wood",
    "scissors",
    "marker pen",
    "spring clamp",
    "spring clamp",
    "toy brick",
)


def sweeps(paths, targets, args):
    pose = rv.CameraMotion(device=args.device, model_dir=args.pose_dir)
    masks = rv.ObjectMasker(device=args.device, model_dir=args.sam_dir, recover=True)
    for path, name in zip(paths, targets, strict=True):
        photos, ids = rv.sweep_frames(path)
        frames, track = pose(photos)
        frames, track = refine_cameras(frames, track, motion=pose)
        subject = masks(frames, track)
        views = [replace(frames[i], mask=subject.masks[i]) for i in subject.retained]
        yield path.parent.name, name, views, [ids[i] for i in subject.retained]


def tabletop(path):
    with ZipFile(path) as archive:
        for file in sorted(n for n in archive.namelist() if n.endswith("/scene_gt.json")):
            root = file.rsplit("/", 1)[0]
            truth = json.loads(archive.read(file))
            info = json.loads(archive.read(root + "/scene_gt_info.json"))
            tracks = defaultdict(list)
            for key in sorted(truth, key=int):
                for i, pose in enumerate(truth[key]):
                    if info[key][i]["visib_fract"] >= 0.5:
                        tracks[pose["obj_id"]].append((int(key), i))
            for identifier, frames in sorted(tracks.items()):
                if len(frames) < 3:
                    continue
                use = np.linspace(0, len(frames) - 1, min(8, len(frames))).round().astype(int)
                views = []
                ids = []
                for j in use:
                    frame, idx = frames[j]
                    ids.append(frame)
                    rgb = photo(archive, f"{root}/rgb/{frame:06}.png")
                    mask = photo(archive, f"{root}/mask_visib/{frame:06}_{idx:06}.png")
                    views.append(rv.View.capture(rgb, "front", mask=mask))
                yield f"{Path(root).name}/{identifier}", YCB[identifier - 1], views, ids


def measure(ranks, ids, target, *, allowed=None):
    result = consensus(ranks, ids, labels=allowed)
    # CLIP computes independent cosines. Remove the answer from both the
    # eligible set and all competing prompts without re-encoding the pixels.
    missing = consensus(
        [[p for p in row if p.label != target] for row in ranks],
        ids,
        labels=None if allowed is None else allowed - {target},
    )
    return {
        "first": result["views"][0]["label"] == target,
        "top1": result["candidates"][0]["label"] == target,
        "top5": any(p["label"] == target for p in result["candidates"]),
        "accepted": result["label"] is not None,
        "correct_accepted": result["label"] == target,
        "false_when_missing": missing["label"] is not None,
        "missing_prediction": missing["label"],
        "result": result,
    }


def score(model, items, labels, *, broad):
    reports = []
    for key, target, views, ids in items:
        ranks, inputs = view_rankings(views, model, ids)
        short = [[p for p in row if p.label in labels] for row in ranks]
        scores = {
            "list_only": measure(short, inputs, target),
            "custom": measure(ranks, inputs, target, allowed=labels),
        }
        if broad:
            scores["default"] = measure(ranks, inputs, target)
        reports.append({"id": key, "target": target, "scores": scores})
        print(len(reports), key, scores["custom"]["result"]["decision"], flush=True)
    if not reports:
        raise ValueError("No eligible objects")
    summary = {
        mode: {
            key: sum(r["scores"][mode][key] for r in reports)
            for key in (
                "first",
                "top1",
                "top5",
                "accepted",
                "correct_accepted",
                "false_when_missing",
            )
        }
        for mode in reports[0]["scores"]
    }
    return {"objects": len(reports), "summary": summary, "rows": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("uco3d", "ycb"))
    parser.add_argument("path", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for key in ("clip", "pose", "sam"):
        parser.add_argument("--" + key + "-dir", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    if args.dataset == "uco3d":
        names = rv.sweep_labels()
        paths = sorted(args.path.glob("*/*/*/rgb_video.mp4"))
        targets = [
            ALIASES.get(c, c if c in names else c.replace("_", " "))
            for c in (p.parts[-3] for p in paths)
        ]
        if len(set(targets)) < 3 or not set(targets) <= set(names):
            parser.error("Provide at least three supported uCO3D preview classes")
        labels = set(targets)
        items = sweeps(paths, targets, args)
    else:
        labels = set(YCB)
        names = rv.sweep_labels(tuple(dict.fromkeys(YCB)))
        items = tabletop(args.path)
    model = rv.Recognizer(device=args.device, model_dir=args.clip_dir, object_labels=names)
    report = score(model, items, labels, broad=args.dataset == "uco3d")
    report.update(dataset=args.dataset, labels=sorted(labels))
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()

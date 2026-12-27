"""Score an unedited scan_ycb archive against visible YCB-Video masks after reconstruction."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scan_ycb import sweep_from_zip
from scipy.optimize import linear_sum_assignment

from robovision.hybrid import CV_TO_GL
from robovision.rescan import subset
from robovision.world import _project


def match(counts):
    """One assignment per scene. Row and column zero represent background."""
    intersection = counts[1:, 1:]
    union = counts[1:].sum(axis=1, keepdims=True) + counts[:, 1:].sum(axis=0) - intersection
    iou = intersection / np.maximum(union, 1)
    rows, cols = linear_sum_assignment(-iou)
    scores = np.zeros(len(iou))
    scores[rows] = iou[rows, cols]
    assignment = {
        int(row): int(col) + 1 for row, col in zip(rows, cols, strict=True) if scores[row] > 0
    }
    return scores, assignment


def placements(report, trials):
    """Count each tracked box and arm once, including failed and missing detections."""
    if report["manifest_sha256"] != trials.get("manifest_sha256"):
        raise ValueError("Replay and reconstruction manifests differ")
    outcomes = {
        (t["object_id"], t["arm"]): t["success"] for t in trials["trials"] if t["mode"] == "capture"
    }
    expected = {
        (track, arm) for track in range(1, report["tracks"] + 1) for arm in ("panda", "sawyer")
    }
    if set(outcomes) != expected:
        raise ValueError("Replay all tracks in capture mode with both arms")
    matched = {
        track for obj, track in report["track_by_object"].items() if report["iou"][obj] >= 0.5
    }
    return {
        "tracked_pairs": len(expected),
        "placed": sum(outcomes.values()),
        "annotated_pairs": 2 * len(report["iou"]),
        "placed_iou_at_least_half": sum(
            ok for (track, _), ok in outcomes.items() if track in matched
        ),
    }


def score(archive, scene, scan):
    import trimesh

    sweep, ids = sweep_from_zip(archive, scene)
    with ZipFile(scan) as z:
        raw_manifest = z.read("scene.json")
        doc = json.loads(raw_manifest)
        review = json.loads(z.read("review.json"))
        sweep = subset(sweep, ids, doc["input_frames"])
        ids = doc["input_frames"]
        if (
            review["frames"] != ids
            or "placements" in doc
            or not np.allclose(
                [v["k"] for v in review["views"]], [f.intrinsics for f in sweep.frames]
            )
            or not np.allclose(
                [v["pos"] for v in review["views"]], sweep.poses[:, :3, 3], atol=1e-5
            )
            or not np.allclose(
                [v["R"] for v in review["views"]],
                sweep.poses[:, :3, :3].transpose(0, 2, 1),
                atol=1e-5,
            )
        ):
            raise ValueError("Expected an unedited scan of the specified scene")
        mesh = trimesh.load(
            io.BytesIO(z.read("room.glb")),
            file_type="glb",
            force="mesh",
            process=False,
            skip_materials=True,
        )
        points = mesh.triangles_center * CV_TO_GL
        pred = np.frombuffer(z.read("faces.u8"), np.uint8)
        if len(points) != len(pred) or np.any(pred > len(doc["objects"])):
            raise ValueError("Invalid scan face assignments")
    folder = f"test/{scene:06d}/"
    with ZipFile(archive) as z:
        gt = json.loads(z.read(folder + "scene_gt.json"))
        keys = sorted(map(int, gt))
        objects = sorted({o["obj_id"] for frame in gt.values() for o in frame})
        counts = np.zeros((len(objects) + 1, len(doc["objects"]) + 1), np.int64)
        for i, frame, pose in zip(ids, sweep.frames, sweep.poses, strict=True):
            key = keys[i]
            target = np.zeros(frame.depth.shape, np.uint8)
            for j, obj in enumerate(gt[str(key)]):
                raw = z.read(f"{folder}mask_visib/{key:06d}_{j:06d}.png")
                with Image.open(io.BytesIO(raw)) as mask:
                    target[np.asarray(mask) > 0] = objects.index(obj["obj_id"]) + 1
            idx, (x, y), depth = _project(points, np.array(frame.intrinsics), pose, target.shape)
            measured = frame.depth[y, x]
            valid = (measured > 0) & (abs(measured - depth) <= 2 * doc["cell_m"])
            np.add.at(counts, (target[y[valid], x[valid]], pred[idx[valid]]), 1)
    scores, assignment = match(counts)
    return {
        "scene": scene,
        "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
        "tracks": len(doc["objects"]),
        "track_by_object": {objects[row]: track for row, track in assignment.items()},
        "mean_iou": float(scores.mean()),
        "iou": dict(zip(objects, scores.tolist(), strict=True)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("scan")
    parser.add_argument("--scene", type=int, choices=range(48, 60), required=True)
    parser.add_argument("--trials", type=Path, help="Full capture JSON from evaluate_scan_pick.py")
    args = parser.parse_args()
    report = score(args.archive, args.scene, args.scan)
    if args.trials:
        report["picks"] = placements(report, json.loads(args.trials.read_text()))
    print(json.dumps(report, indent=2))

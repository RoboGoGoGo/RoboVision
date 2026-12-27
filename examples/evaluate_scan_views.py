"""Rank recorded camera poses using only a four-view reconstruction, then reveal depth."""

import argparse
import json

import numpy as np
from PIL import Image
from scan_ycb import sweep_from_zip

from robovision import hybrid, room_mesh
from robovision.rgbmap import Sweep
from robovision.scan_support import fit
from robovision.scan_views import Camera, Gaps
from robovision.segment import Segmenter
from robovision.survey.video import cameras


def reconstruct(sweep, ids, detector):
    views = [
        (np.array(f.intrinsics), p, f.depth, Image.fromarray(f.rgb))
        for f, p in zip(sweep.frames, sweep.poses, strict=True)
    ]
    tracks = hybrid.track(sweep, ids, detector)
    xyz, faces, step = room_mesh.surface(views, 192)
    centers = xyz[faces].mean(axis=1)
    labels = hybrid.label_points(views, centers, tracks, step)
    hybrid.keep_component(centers, labels, step)
    objects = []
    remap = np.zeros(len(tracks) + 1, np.uint8)
    for i, track in enumerate(tracks, 1):
        if (labels == i).sum() >= 24:
            objects.append({"id": len(objects) + 1, "track": track.name})
            remap[i] = len(objects)
    labels = remap[labels]
    doc = {
        "objects": objects,
        "cell_m": step,
        "support": hybrid.support(centers[labels == 0], step, views[0]),
    }
    result = fit(doc, xyz * hybrid.CV_TO_GL, faces, labels, cameras(sweep))
    if result["status"] == "insufficient orientation evidence":
        return []
    return [Gaps(obj, centers * hybrid.CV_TO_GL, labels, step) for obj in objects]


def observed(camera, depth, gaps):
    uv, z = camera.project(gaps.points)
    pixel = np.rint(uv * camera.size)
    valid = (z > 0) & (pixel >= 0).all(axis=1) & (pixel < camera.size).all(axis=1)
    x, y = pixel[valid].astype(int).T
    measured = depth[y, x]
    valid[valid] &= (measured > 0) & (abs(measured - z[valid]) <= gaps.radius)
    return valid


def evaluate(path, scene, detector):
    sweep, ids = sweep_from_zip(path, scene)
    seed = Sweep(sweep.frames[:4], sweep.poses[:4])
    targets = reconstruct(seed, ids[:4], detector)
    poses = [Camera.recorded(v, sweep.frames[0].rgb.shape[1::-1]) for v in cameras(sweep)]
    results = []
    for gaps in targets:
        scores = [gaps.score(c, poses[:4]) for c in poses[4:]]
        if max(scores) <= 0:
            continue
        choice = int(np.argmax(scores))
        measurements = np.stack(
            [observed(c, f.depth, gaps) for c, f in zip(poses, sweep.frames, strict=True)]
        )
        unknown = gaps.missing & ~measurements[:4].any(axis=0)
        gains = (measurements[4:] & unknown).sum(axis=1)
        results.append(
            {
                "frame": ids[4 + choice],
                "missing": int(unknown.sum()),
                "selected": int(gains[choice]),
                "next": int(gains[0]),
                "mean": float(gains.mean()),
                "best": int(gains.max()),
            }
        )
    return {"scene": scene, "targets": len(targets), "ranked": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    detector = Segmenter(device=args.device)
    reports = [evaluate(args.archive, i, detector) for i in range(48, 60)]
    totals = {
        key: sum(r[key] for s in reports for r in s["ranked"])
        for key in ["missing", "selected", "next", "mean", "best"]
    }
    print(json.dumps({"totals": totals, "scenes": reports}, indent=2))


if __name__ == "__main__":
    main()

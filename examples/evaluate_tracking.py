"""Evaluate first-mask tracking on ordered YCB-V frames without redistributing photos."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from evaluate_real import photo

from robovision import keyframes


def evaluate(z, root):
    cameras, info = [
        json.loads(z.read(f"{root}/{n}.json")) for n in ("scene_camera", "scene_gt_info")
    ]
    keys = sorted(cameras, key=int)
    first = keys[0]
    j = max(range(len(info[first])), key=lambda i: info[first][i]["px_count_visib"])

    def mask(key):
        return np.asarray(photo(z, f"{root}/mask_visib/{int(key):06d}_{j:06d}.png")) > 0

    images = (photo(z, f"{root}/rgb/{int(key):06d}.png") for key in keys)
    k = np.asarray(cameras[first]["cam_K"])[[0, 4, 2, 5]]
    row = {"scene": root, "ious": []}
    try:
        frames = keyframes(images, mask(first), intrinsics=k, limit=6, min_motion=0.055)
    except ValueError as exc:
        row["failure"] = str(exc)
        return row
    row["keys"] = [keys[f.index] for f in frames]
    for frame in frames[1:]:
        expected = mask(keys[frame.index])
        predicted = frame.frame.mask
        row["ious"].append(float((predicted & expected).sum() / (predicted | expected).sum()))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with ZipFile(args.directory / "ycbv_test_bop19.zip") as z:
        rows = [
            evaluate(z, k.rsplit("/", 1)[0])
            for k in sorted(z.namelist())
            if k.endswith("/scene_camera.json")
        ]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    ious = [iou for row in rows for iou in row["ious"]]
    print(
        "Complete tracks",
        sum(len(r["ious"]) == 5 for r in rows),
        "of",
        len(rows),
        "tracked masks",
        len(ious),
        "median IoU",
        np.median(ious) if ious else None,
    )


if __name__ == "__main__":
    main()

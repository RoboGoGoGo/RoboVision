"""Measure one-to-one mask recall before scale, support fitting or object export."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from evaluate_real import photo
from PIL import Image
from real_metrics import assignment, overlap
from real_perception import load


def score(z, root, cache):
    info = json.loads(z.read(f"{root}/scene_gt_info.json"))
    key = min(info, key=int)
    frame = f"{int(key):06d}"
    items, depth = load(cache / f"{Path(root).name}.npz", f"{root}/rgb/{frame}.png")
    objects = [i for i, row in enumerate(info[key]) if row["visib_fract"] >= 0.5]
    ious = np.zeros((len(items), len(objects)))
    for j, idx in enumerate(objects):
        mask = photo(z, f"{root}/mask_visib/{frame}_{idx:06d}.png")
        mask = np.asarray(mask.resize(depth.shape[::-1], Image.Resampling.NEAREST)) > 0
        ious[:, j] = [overlap(item.mask, mask) for item in items]
    matches = [
        {"index": i, "instance": objects[j], "label": items[i].label, "iou": float(ious[i, j])}
        for i, j in assignment(ious)
    ]
    return {"scene": root, "targets": objects, "masks": len(items), "matches": matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("perception", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as z:
        rows = [
            score(z, file.rsplit("/", 1)[0], args.perception)
            for file in sorted(z.namelist())
            if file.endswith("/scene_camera.json")
        ]
    matches = [m for row in rows for m in row["matches"]]
    summary = {
        "images": len(rows),
        "targets": sum(len(r["targets"]) for r in rows),
        "masks": sum(r["masks"] for r in rows),
        "matches": len(matches),
        "median_iou": float(np.median([m["iou"] for m in matches])) if matches else None,
    }
    print(summary)
    (args.perception / "detection.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

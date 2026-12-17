"""Evaluate fixed detector settings on all COCO validation images, including negatives."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from evaluate_real import photo
from pycocotools import mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import robovision as rv
from robovision.grounded import SHARED_LABELS as LABELS
from robovision.grounded import combine, consensus


def predictions(index, objects, categories):
    output = []
    for item in objects:
        if item.label not in categories:
            continue
        rle = mask.encode(np.asfortranarray(item.mask.astype(np.uint8)))
        rle["counts"] = rle["counts"].decode("ascii")
        output.append(
            {
                "image_id": index,
                "category_id": categories[item.label],
                "segmentation": rle,
                "score": float(item.score),
            }
        )
    return output


def score(coco, ids, categories, detections):
    evaluation = COCOeval(coco, coco.loadRes(detections), "segm")
    evaluation.params.imgIds = ids
    evaluation.params.catIds = list(categories.values())
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    counts = {key: {"true_positive": 0, "false_positive": 0, "targets": 0} for key in categories}
    names = {code: key for key, code in categories.items()}
    filters = {
        score: {"true_positive": 0, "false_positive": 0, "targets": 0}
        for score in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    }
    for row in evaluation.evalImgs:
        if row is None or row["aRng"] != evaluation.params.areaRng[0]:
            continue
        stats = counts[names[row["category_id"]]]
        keep = ~row["dtIgnore"][0]
        found = row["dtMatches"][0] > 0
        stats["true_positive"] += int((found & keep).sum())
        stats["false_positive"] += int((~found & keep).sum())
        targets = int((row["gtIgnore"] == 0).sum())
        stats["targets"] += targets
        for cutoff, bucket in filters.items():
            valid = keep & (np.array(row["dtScores"]) >= cutoff)
            bucket["true_positive"] += int((found & valid).sum())
            bucket["false_positive"] += int((~found & valid).sum())
            bucket["targets"] += targets
    total = {
        field: sum(obj[field] for obj in counts.values()) for field in next(iter(counts.values()))
    }
    for obj in [total, *counts.values(), *filters.values()]:
        tp = obj["true_positive"]
        obj["precision"] = tp / max(1, tp + obj["false_positive"])
        obj["recall"] = tp / max(1, obj["targets"])
    return {
        "coco_ap": float(evaluation.stats[0]),
        "coco_ap50": float(evaluation.stats[1]),
        "at_iou_50": total,
        "per_category": counts,
        "score_cutoffs": filters,
    }


def agreed(index, rows, categories):
    # Reconstruct candidates from lossless RLE, so a new fusion rule needs no new inference.
    labels = {v: k for k, v in categories.items()}

    def restore(backend):
        return [
            rv.Instance(
                labels[item["category_id"]],
                item["score"],
                mask.decode(item["segmentation"]).astype(bool),
            )
            for item in rows[backend]
        ]

    return predictions(index, consensus(restore("maskrcnn"), restore("grounded")), categories)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--detector-dir", type=Path)
    parser.add_argument("--sam-dir", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.directory / "annotations_trainval2017.zip") as z:
        coco = COCO()
        coco.dataset = json.loads(z.read("annotations/instances_val2017.json"))
        coco.createIndex()
    ids = sorted(coco.imgs)[: args.limit]
    categories = {k: next(i for i, v in coco.cats.items() if v["name"] == k) for k in LABELS}
    known = grounded = None
    with ZipFile(args.directory / "val2017.zip") as archive:
        for i, index in enumerate(ids):
            path = args.output / f"{index:012d}.json"
            if path.exists():
                continue
            if known is None:
                known = rv.Segmenter(device=args.device)
                grounded = rv.Segmenter(
                    "grounded",
                    device=args.device,
                    labels=LABELS,
                    detector_dir=args.detector_dir,
                    sam_dir=args.sam_dir,
                )
            image = photo(archive, "val2017/" + coco.imgs[index]["file_name"]).convert("RGB")
            a, b = known(image), grounded(image)
            rows = {
                name: predictions(index, objects, categories)
                for name, objects in (
                    ("maskrcnn", a),
                    ("grounded", b),
                    ("hybrid", combine(a, b, LABELS)),
                )
            }
            tmp = path.with_suffix(".partial")
            tmp.write_text(json.dumps(rows))
            tmp.replace(path)
            if (i + 1) % 100 == 0:
                print(i + 1, "of", len(ids), flush=True)
    report = {"images": len(ids), "categories": LABELS}
    for name in ("maskrcnn", "grounded", "hybrid", "consensus"):
        results = []
        for index in ids:
            rows = json.loads((args.output / f"{index:012d}.json").read_bytes())
            results.extend(agreed(index, rows, categories) if name == "consensus" else rows[name])
        if results:
            report[name] = score(coco, ids, categories, results)
            print(name, report[name]["at_iou_50"], flush=True)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

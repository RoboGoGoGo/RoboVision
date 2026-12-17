"""Test recognition and overlap on the same individual COCO targets as evaluate_real."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from evaluate_real import KNOWN, NOVEL, photo, sample
from PIL import Image, ImageDraw

import robovision as rv
from robovision.grounded import combine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--detector-dir", type=Path)
    parser.add_argument("--sam-dir", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    detectors = {
        "maskrcnn": rv.Segmenter(device=args.device),
        "grounded": rv.Segmenter(
            "grounded",
            device=args.device,
            labels=(*KNOWN, *NOVEL),
            detector_dir=args.detector_dir,
            sam_dir=args.sam_dir,
        ),
    }
    results = []
    with (
        ZipFile(args.directory / "annotations_trainval2017.zip") as ann,
        ZipFile(args.directory / "val2017.zip") as z,
    ):
        data = json.loads(ann.read("annotations/instances_val2017.json"))
        for category, row, split in sample(data, 12):
            image = photo(z, f"val2017/{row['image_id']:012d}.jpg").convert("RGB")
            mask = Image.new("1", image.size)
            for polygon in row["segmentation"]:
                ImageDraw.Draw(mask).polygon(polygon, fill=1)
            target = np.asarray(mask)
            proposals = {name: detector(image) for name, detector in detectors.items()}
            proposals["hybrid"] = combine(
                proposals["maskrcnn"], proposals["grounded"], (*KNOWN, *NOVEL)
            )
            for backend, objects in proposals.items():
                ious = [
                    float((target & item.mask).sum() / (target | item.mask).sum())
                    for item in objects
                ]
                best = objects[np.argmax(ious)] if objects else None
                results.append(
                    {
                        "image": row["image_id"],
                        "split": split,
                        "backend": backend,
                        "category": category,
                        "predicted": best.label if best else None,
                        "iou": max(ious, default=0.0),
                    }
                )
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for backend in (*detectors, "hybrid"):
        rows = [r for r in results if r["backend"] == backend]
        for threshold in (0.50, 0.75):
            hits = [r for r in rows if r["iou"] >= threshold]
            print(
                backend,
                threshold,
                "mask",
                len(hits),
                "correct label",
                sum(r["category"] == r["predicted"] for r in hits),
                "of",
                len(rows),
            )


if __name__ == "__main__":
    main()

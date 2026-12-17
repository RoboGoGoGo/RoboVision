"""Compare recognition on the same annotated objects as evaluate_real.py."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from evaluate_real import KNOWN, photo, sample
from PIL import Image, ImageDraw

from robovision import Recognizer, isolate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    model = Recognizer(device=args.device, model_dir=args.model_dir)
    with (
        ZipFile(args.directory / "annotations_trainval2017.zip") as ann,
        ZipFile(args.directory / "val2017.zip") as z,
    ):
        data = json.loads(ann.read("annotations/instances_val2017.json"))
        rows = list(sample(data, 12))
        labels = []
        for start in range(0, len(rows), 24):
            subjects = []
            for _, row, _ in rows[start : start + 24]:
                image = photo(z, f"val2017/{row['image_id']:012d}.jpg")
                mask = Image.new("1", image.size)
                for polygon in row["segmentation"]:
                    ImageDraw.Draw(mask).polygon(polygon, fill=1)
                subjects.append(isolate(image, mask))
            labels.extend(model.rank_batch(subjects))
    records = [
        {
            "target": KNOWN.get(c),
            "category": c,
            "split": split,
            "image": row["image_id"],
            "scores": [hit.similarity for hit in hits],
            "labels": [hit.label for hit in hits],
            "ranked": [hit.reference for hit in hits],
        }
        for (c, row, split), hits in zip(rows, labels, strict=True)
    ]
    (args.directory / "clip.json").write_text(json.dumps(records, indent=2))
    for split in ("calibration", "test"):
        known = [r for r in records if r["target"] and r["split"] == split]
        other = [r for r in records if not r["target"] and r["split"] == split]
        print(
            split,
            "known",
            len(known),
            "top 1 and 5",
            [sum(r["target"] in r["ranked"][:n] for r in known) for n in (1, 5)],
            "non-catalog first",
            sum(r["ranked"][0] is None for r in other),
            "/",
            len(other),
        )


if __name__ == "__main__":
    main()

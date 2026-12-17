"""Evaluate real object masks, retrieval and metric sizing directly from public ZIPs."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

import robovision as rv

KNOWN = {
    "laptop": "laptop",
    "keyboard": "keyboard",
    "cell phone": "smartphone",
    "microwave": "microwave",
    "refrigerator": "refrigerator",
    "fork": "dinner_fork",
    "scissors": "scissors",
}
NOVEL = ("banana", "mouse", "clock", "umbrella", "backpack", "apple", "tennis racket")


def photo(z, name):
    with Image.open(io.BytesIO(z.read(name))) as im:
        return im.copy()


def sample(annotations, per_class):
    labels = {c["id"]: c["name"] for c in annotations["categories"]}
    order = sorted(annotations["annotations"], key=lambda a: a["id"])
    seen = set()
    for category in (*KNOWN, *NOVEL):
        count = 0
        for row in order:
            if (
                labels[row["category_id"]] != category
                or row["image_id"] in seen
                or row["iscrowd"]
                or row["area"] < 4096
            ):
                continue
            seen.add(row["image_id"])
            yield category, row, "calibration" if count % 2 == 0 else "test"
            count += 1
            if count == per_class:
                break
        if count != per_class:
            raise ValueError(f"Only {count} examples for {category}")


def coco(root, device, per_class):
    detector = rv.Segmenter(device=device)
    matcher = rv.Matcher("mobilenet", device=device)
    with (
        ZipFile(root / "annotations_trainval2017.zip") as annotations,
        ZipFile(root / "val2017.zip") as images,
    ):
        data = json.loads(annotations.read("annotations/instances_val2017.json"))
        for category, row, split in sample(data, per_class):
            image = photo(images, f"val2017/{row['image_id']:012d}.jpg").convert("RGB")
            mask = Image.new("1", image.size)
            for polygon in row["segmentation"]:
                ImageDraw.Draw(mask).polygon(polygon, fill=1)
            mask = np.asarray(mask)
            hits = matcher.rank(image, mask=mask)
            objects = detector(image)

            def iou(candidate, mask=mask):
                return float((mask & candidate.mask).sum() / (mask | candidate.mask).sum())

            best = max(objects, key=iou, default=None)
            overlap = iou(best) if best else 0.0
            yield {
                "image": row["image_id"],
                "annotation": row["id"],
                "category": category,
                "target": KNOWN.get(category),
                "split": split,
                "ranked": [h.name for h in hits],
                "scores": [h.score for h in hits],
                "iou": overlap,
                "detector": best.label if best else None,
                "confidence": best.score if best else None,
            }


def ycb(root):
    with ZipFile(root / "ycbv_test_bop19.zip") as data, ZipFile(root / "ycbv_models.zip") as models:
        bounds = json.loads(models.read("models/models_info.json"))
        for scene in sorted(
            {name.rsplit("/", 1)[0] for name in data.namelist() if name.endswith("scene_gt.json")}
        ):
            poses, infos, cameras = [
                json.loads(data.read(f"{scene}/{name}.json"))
                for name in ("scene_gt", "scene_gt_info", "scene_camera")
            ]
            for key in sorted(poses, key=int)[::10]:
                frame = f"{int(key):06d}"
                rgb = photo(data, f"{scene}/rgb/{frame}.png")
                depth = np.array(photo(data, f"{scene}/depth/{frame}.png"))
                cam = cameras[key]
                k = np.array(cam["cam_K"])[[0, 4, 2, 5]]
                for i, (pose, info) in enumerate(zip(poses[key], infos[key], strict=True)):
                    if info["visib_fract"] < 0.9:
                        continue
                    mask = photo(data, f"{scene}/mask_visib/{frame}_{i:06d}.png")
                    # Ground truth rotation supplies the model's vertical direction only.
                    up = np.array(pose["cam_R_m2c"]).reshape(3, 3)[:, 2]
                    observation = rv.DepthFrame(
                        depth, k, up=up, scale=cam["depth_scale"] * 0.001, robust=True
                    )
                    row = {
                        "scene": scene,
                        "frame": frame,
                        "object": pose["obj_id"],
                        "truth": bounds[str(pose["obj_id"])]["size_z"] * 0.001,
                    }
                    try:
                        measurement = observation.measure(rv.isolate(rgb, mask))
                        if measurement.underresolved:
                            raise ValueError("underresolved")
                        row["estimate"] = measurement.height_m
                    except ValueError as error:
                        row["rejected"] = str(error)
                    yield row


def evaluate_gate(rows):
    for split in ("calibration", "test"):
        subset = [r for r in rows if r["split"] == split]
        accepted = [
            (r, rv.classify(r["detector"], r["confidence"]).reference)
            for r in subset
            if r["iou"] >= 0.5
        ]
        print(
            split,
            "known",
            sum(r["target"] is not None for r in subset),
            "correct proposals",
            sum(bool(name) and name == r["target"] for r, name in accepted),
            "incorrect proposals",
            sum(bool(name) and name != r["target"] for r, name in accepted),
            "unknown accepted",
            sum(bool(name) and r["target"] is None for r, name in accepted),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--per-class", type=int, default=12)
    parser.add_argument("--dataset", choices=("coco", "ycb", "both"), default="both")
    args = parser.parse_args()
    if args.dataset in ("ycb", "both"):
        rows = list(ycb(args.directory))
        values = [abs(r["estimate"] / r["truth"] - 1) for r in rows if "estimate" in r]
        print(
            "YCB-V",
            len(values),
            "/",
            len(rows),
            "median/p90/max",
            np.percentile(values, [50, 90, 100]),
            flush=True,
        )
        (args.directory / "ycb.json").write_text(json.dumps(rows, indent=2))
    if args.dataset in ("coco", "both"):
        rows = list(coco(args.directory, args.device, args.per_class))
        evaluate_gate(rows)
        known = [r for r in rows if r["target"]]
        print(
            "COCO",
            len(rows),
            "correct label and IoU >= 0.5",
            sum(r["category"] == r["detector"] and r["iou"] >= 0.5 for r in rows),
        )
        print(
            "Known",
            len(known),
            "top 1,5",
            [sum(r["target"] in r["ranked"][:n] for r in known) for n in (1, 5)],
        )
        (args.directory / "coco.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

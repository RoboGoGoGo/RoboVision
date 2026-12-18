"""Build reusable GGG and GLB examples with optional independent simulation checks."""

import argparse
import json
from pathlib import Path

import numpy as np
import roboassets as ra
from PIL import Image, ImageDraw, ImageFont

import robovision as rv
from robovision.preview import render_scan

ROOT = Path(__file__).resolve().parent / "images"
YCB = [
    (49, 1, "depth-sugar", "sugar box", "SUGAR", "pantry_boxes"),
    (49, 4, "tuna", "tuna can", "TUNA", "tins"),
    (50, 3, "crackers", "cracker box", "CRACKERS", "pantry_boxes"),
    (51, 6, "sideways", "soup can", "SOUP", "tins"),
    (52, 4, "mustard", "mustard bottle", None, None),
    (54, 1, "cleaner", "cleaner bottle", None, None),
    (57, 7, "soup", "soup can", "SOUP", "tins"),
    (58, 8, "jelly", "jelly box", "JELLY", "pantry_boxes"),
]


def examples(captures, video):
    views = sorted((ROOT / "twin").glob("view-*.png"))
    # No design name or category is passed to the matcher.
    k = [(224 / np.tan(np.deg2rad(f / 2)),) * 2 + (223.5, 223.5) for f in (36, 34, 24)]
    yield "milk", views, {"intrinsics": k}
    yield "ambiguous", views[-1], {}
    yield (
        "flask",
        sorted((ROOT / "twin").glob("flask-*.png")),
        {
            "family": "flasks",
            "label": "water bottle",
            "intrinsics": (620.65, 620.65, 320, 180),
            "palette": "library",
        },
    )
    yield (
        "sugar",
        ROOT / "box" / "sugar.png",
        {
            "mask": ROOT / "box" / "mask.png",
            "label": "sugar box",
            "mark": "SUGAR",
            "longest": 0.176,
            "intrinsics": (1066.778, 1067.487, 312.9869, 241.3109),
        },
    )
    if captures:
        for scene, index, name, label, marking, family in YCB:
            yield (
                name,
                captures / f"{scene:06d}" / "video-depth" / "recording",
                {
                    "select": f"object_{index:03d}",
                    "label": label,
                    "mark": marking,
                    "family": family,
                    "method": "auto" if family else "blocks",
                },
            )
    if video:
        # Only the first of the five masks is used in this experiment.
        first = Image.open(ROOT / "twin" / "flask-00.png").getchannel("A")
        yield (
            "video-flask",
            video,
            {
                "family": "flasks",
                "label": "water bottle",
                "palette": "library",
                "mask": [first.resize((1920, 1080), Image.Resampling.NEAREST)],
                "intrinsics": (1861.948, 1861.958, 960, 540),
            },
        )


def comparison(root, rows):
    """Place actual masked inputs, fitted projections and independent overhead renders together."""
    names = [
        ("milk", "Milk bottle", "Catalog render"),
        ("flask", "Steel bottle", "Five RGB frames"),
        ("sugar", "Sugar box", "One photo"),
    ]
    if "soup" in rows:
        names.append(("soup", "Soup can", "RGB-D track"))
    margin, label, col = 34, 233, 316
    board = Image.new("RGB", (margin * 2 + label + len(names) * col, 1000), "#f3f6f9")
    draw = ImageDraw.Draw(board)

    def line(x, y, text, px=24, bold=False, fill="#18324a", anchor="lm"):
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", px)
        except OSError:
            font = ImageFont.load_default(size=px)
        draw.text((x, y), text, font=font, fill=fill, anchor=anchor)

    line(margin, 48, "RoboVision    /    Asset matching", 33, True)
    line(
        margin,
        96,
        "Each model uses native geometry. The fit score compares its silhouette with the input masks.",
        21,
        fill="#465b71",
    )
    draw.line((margin, 130, board.width - margin, 130), fill="#ccd6de", width=2)
    for i, (caption, note) in enumerate(
        [("Input", "Masked view"), ("Reprojection", "Same camera"), ("3D asset", "New camera")]
    ):
        line(margin, 310 + i * 225, caption, 25, True)
        line(margin, 344 + i * 225, note, 19, fill="#526980")
    for i, (name, title, source) in enumerate(names):
        x = margin + label + i * col
        row = rows[name]
        line(x + col // 2, 165, title, 25, True, anchor="mm")
        line(x + col // 2, 198, source, 18, anchor="mm", fill="#526980")
        for j, file in enumerate(["source.webp", "preview.webp", "overview.png"]):
            image = Image.open(root / name / file).convert("RGBA")
            image = image.crop(image.getbbox())
            image.thumbnail((258, 190), Image.Resampling.LANCZOS)
            y = 225 + j * 225
            draw.rounded_rectangle(
                (x + 5, y, x + col - 5, y + 213), 12, fill="#e1e9ef" if j < 2 else "#ffffff"
            )
            board.paste(
                image,
                (x + (col - image.width) // 2, y + (213 - image.height) // 2),
                image.getchannel("A"),
            )
        line(x + col // 2, 924, row["reference"] or "Fitted box", 19, True, anchor="mm")
        line(x + col // 2, 960, f"{row['iou']:.1%} median IoU", 19, anchor="mm", fill="#12655b")
    board.save(root / "comparison.webp", quality=94, method=6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--captures", type=Path, help="YCB-Video real_capture.py video-depth output"
    )
    parser.add_argument("--video", type=Path, help="Original uCO3D water bottle clip 70-1164-44120")
    parser.add_argument(
        "--steps", type=int, default=0, help="Number of dynamics steps per built model"
    )
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True)
    assets = []
    rows = {}
    for name, source, options in examples(args.captures, args.video):
        path = root / name
        report = rv.export_twin(source, path, preview=True, **options)
        if report["status"] == "review":
            rows[name] = {"status": "review", "reason": report["reason"]}
        else:
            node = rv.Node.from_scan(path)
            scene = rv.Scene(rv.Camera((500, 500, 223, 223), (0, -1, 0), 0.7), (node,))
            check = rv.validate(scene, steps=args.steps)
            (path / "validation.json").write_text(json.dumps(check, indent=2) + "\n")
            render_scan(path, overview=True).save(path / "overview.png")
            rows[name] = {
                "status": "built",
                "reference": report["reference"],
                "iou": report["metrics"]["mask_iou"],
                "selection": report["selection"],
                "scale_source": report["scale_source"],
                "size_m": report["size_m"],
                "checks_ok": check["ok"],
                "steps": args.steps,
            }
            if check["ok"]:
                assets.append(path)
        print(name, rows[name], flush=True)
    rv.export_assets(assets, root / "library")
    with ra.ObservationLibrary(root / "library") as lib:
        if len(lib) != len(assets) or not all(o.record() and o.visual() for o in lib):
            raise ValueError("Catalog round trip failed")
    (root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    comparison(root, rows)


if __name__ == "__main__":
    main()

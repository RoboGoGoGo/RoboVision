"""Blind image retrieval and model export against independent RoboGraphics renders."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import roboassets as ra
from PIL import Image

import robovision as rv
from robovision.bottle import FAMILIES, _index

# Examples that are outside this index, including the rectangular carton.
DISTRACTORS = ("whole_milk", "cereal", "cordless_drill", "cup", "bowl", "tumbler")


def render(renderer, design, seed, directory):
    """Use native visuals, unrelated to the profile search and projection code."""
    import robographics as rg

    rng = np.random.default_rng(seed)
    model = ra.load(design)
    scale = np.ptp(model.bounds, axis=0).max()
    center = model.bounds.mean(axis=0)
    paths, calibration = [], []
    for i, (azimuth, tilt, fov) in enumerate([(-52, 9, 35), (-95, 28, 36), (110, 49, 28)]):
        light = rg.Light((rng.uniform(-0.6, 0.6), -0.6, 1), tuple(center), scale * 1.8, 3.5)
        scene = ra.Visuals([ra.Place("target", model)], light=light)
        az, el = np.deg2rad([azimuth, tilt] + rng.uniform(-4, 4, 2))
        ratio = np.tan(np.deg2rad(fov * 0.5))
        radius = scale * rng.uniform(0.80, 0.94) / ratio
        eye = center + radius * np.array(
            [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
        )
        camera = rg.Camera(tuple(eye), tuple(center), up=(0.0, 0.0, 1.0), fovy=float(fov))
        frame = renderer.render(scene.scene, camera)
        n = frame.rgb.shape[0]
        calibration.append((n / 2 / ratio,) * 2 + ((n - 1) / 2,) * 2)
        pixels = (frame.rgb * rng.uniform(0.85, 1.10)).clip(0, 255).astype(np.uint8)
        path = directory / f"view-{i}.png"
        Image.fromarray(np.dstack([pixels, (frame.instance > 0).astype(np.uint8) * 255])).save(path)
        paths.append(path)
    return paths, calibration


def scores(directory, names, seed, save):
    import robographics as rg

    renderer = rg.Renderer(320, 320, shadow_size=512)
    for i, name in enumerate(names):
        images, k = render(renderer, name, seed + i, directory)
        single = rv.rank_products(images[0])[0]["reference"]
        top = rv.rank_products(images)
        record = {
            "design": name,
            "side": single,
            "three": [c["reference"] for c in top],
            "gap": top[0]["score"] - top[1]["score"],
        }
        if save:
            report = rv.export_twin(images, directory / f"out-{i}", intrinsics=k)
            record.update(
                status=report["status"],
                reference=report.get("reference"),
                selection=report.get("selection"),
                iou=report.get("metrics", {}).get("mask_iou"),
            )
        yield record


def summary(rows):
    products = [r for r in rows if r["design"] not in DISTRACTORS]
    others = [r for r in rows if r["design"] in DISTRACTORS]
    result = {
        "products": len(products),
        "one_correct": sum(r["design"] == r["side"] for r in products),
        "three_correct": sum(r["design"] == r["three"][0] for r in products),
        "three_top5": sum(r["design"] in r["three"] for r in products),
    }
    if rows and "status" in rows[0]:
        built = [r for r in products if r["status"] == "built"]
        appearance = [r for r in built if r["selection"] == "appearance"]
        result.update(
            built=len(built),
            built_same_design=sum(r["design"] == r["reference"] for r in built),
            appearance=len(appearance),
            appearance_same_design=sum(r["design"] == r["reference"] for r in appearance),
            median_projected_iou=float(np.median([r["iou"] for r in built])) if built else None,
            distractors=len(others),
            distractors_built=sum(r["status"] == "built" for r in others),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSON report file")
    parser.add_argument("--seed", type=int, default=194)
    parser.add_argument("--rank-only", action="store_true")
    args = parser.parse_args()
    names = _index(FAMILIES)[0] + DISTRACTORS
    rows = []
    with TemporaryDirectory() as temp:
        for row in scores(Path(temp), names, args.seed, not args.rank_only):
            rows.append(row)
            if len(rows) % 20 == 0:
                print(len(rows), summary(rows), flush=True)
    result = {"seed": args.seed, "summary": summary(rows), "rows": rows}
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(result["summary"])


if __name__ == "__main__":
    main()

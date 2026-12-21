"""Publish a RoboAssets assembly in Studio with an optional reference photograph."""

import argparse
import json
from pathlib import Path

import numpy as np
import roboassets as ra
from PIL import Image

from .assembly_finishes import apply_finishes
from .room_learning.page import assembly_page


def _preview(scene):
    camera = scene.plan.get("camera")
    if camera is None:
        boxes = np.array([item.bounds for item in scene.objects.values()])
        low, high = boxes[:, 0].min(0), boxes[:, 1].max(0)
        x, y, z = (low + high) / 2
        distance = np.linalg.norm(high - low)
        camera = {
            "eye": [x, y - distance, z + 0.5 * distance],
            "pixels": [960, 640],
            "focal_px": 680,
            "heading_deg": 0,
            "pitch_deg": -np.degrees(np.arctan(0.5)),
        }

    eye = np.asarray(camera["eye"], dtype=float)
    frame = np.asarray([*camera["pixels"], camera["focal_px"]], dtype=float)
    if (
        eye.shape != (3,)
        or frame.shape != (3,)
        or np.min(frame) <= 0
        or not np.isfinite([*eye, *frame, camera["heading_deg"], camera["pitch_deg"]]).all()
    ):
        raise ValueError("Invalid camera")
    return scene.glb_scene(), {**scene.physics(), "camera": camera, "resolved": True}


def assemble(plan):
    return _preview(ra.assembler.build(plan))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--photo", type=Path, help="Optional local reference for side-by-side inspection"
    )
    parser.add_argument(
        "--finishes", type=Path, help="Bake reviewed surface samples from --photo into the GLB"
    )
    parser.add_argument("--strict", action="store_true", help="Reject geometric validation issues")
    parser.add_argument("--three", type=Path, default=Path("studio/node_modules/three"))
    args = parser.parse_args()
    if args.finishes and not args.photo:
        parser.error("--finishes requires --photo")
    layout = ra.assembler.build(args.plan, strict=args.strict)
    scene, spec = _preview(layout)
    if args.photo:
        if "camera" not in layout.plan:
            raise ValueError("Specify camera parameters when comparing with a photo")
        with Image.open(args.photo) as source:
            if list(source.size) != layout.plan["camera"]["pixels"]:
                raise ValueError("Camera dimensions must match the reference")
            photo = source.convert("RGB")
    if args.finishes:
        recipe = json.loads(args.finishes.read_text())
        baseline = scene.export(file_type="glb")
        counts = apply_finishes(scene, photo, recipe)
        spec["finishes"] = {"samples": recipe["samples"], "triangles": counts}
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=True)
    if args.finishes:
        (folder / "catalog.glb").write_bytes(baseline)
    scene.export(folder / "room.glb")
    layout.export(folder / "resolved.json")
    (folder / "plan.json").write_text(json.dumps(layout.plan, indent=2, allow_nan=False))
    if args.photo:
        photo.save(folder / "reference.png")
        spec["reference"] = True
    (folder / "physics.json").write_text(json.dumps(spec, indent=2, allow_nan=False))
    (folder / "index.html").write_text(assembly_page(folder, args.three, native=False))
    print(f"Assembled {len(scene.geometry)} objects in {folder}")
    for issue in layout.validate():
        print("Review", issue)


if __name__ == "__main__":
    main()

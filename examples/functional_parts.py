"""Measure a drawer in an existing local clip and split a closed box into working parts."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import roboassets as ra

import robovision as rv
from robovision.parts import prepare_parts
from robovision.video import decode


def run(clip, root, *, infer=False):
    root.mkdir(parents=True, exist_ok=False)
    # Two manually identified faces in the same first image. This rectangular
    # envelope deliberately assumes the hidden shape and dimensions.
    frame = next(decode(clip))
    corners = [
        ("front", [[646, 186], [820, 145], [815, 384], [651, 526]]),
        ("right", [[385, 150], [630, 153], [650, 526], [432, 476]]),
    ]
    views = []
    for side, xy in corners:
        target = np.float32([[0, 0], [359, 0], [359, 459], [0, 459]])
        matrix = cv2.getPerspectiveTransform(np.float32(xy), target)
        rgb = cv2.warpPerspective(frame, matrix, (360, 460))
        if side == "right":
            rgb = rgb[:, ::-1].copy()
        views.append(rv.View(rgb, np.ones(rgb.shape[:2], bool), side))
    # Include 54 mm for the pull in front of the assumed 380 mm deep case.
    scan = rv.reconstruct(views, size=(0.36, 0.434, 0.46), resolution=64, mass=6)
    scan.save(root / "scan")
    calibration = json.loads(Path(__file__).with_name("drawer.json").read_text())
    del calibration["template"]
    if infer:
        # Reuse the full cabinet face calibration. Leave the control unmarked.
        del calibration["roi_xywh"]
        calibration["face_pixels"] = corners[0][1]
    calibration["video"] = str(clip.resolve())
    # Convert the original case-centered landmarks to the envelope center.
    for point in calibration["plane"]["xyz_m"]:
        point[1] += 0.027
    path = root / "stroke.json"
    path.write_text(json.dumps(calibration, indent=2))
    plan = root / "parts.json"
    if infer:
        report = prepare_parts(
            root / "scan", plan, stroke=path, link="upper", infer=True, tray=True
        )
    else:
        # The opening video cannot measure wall thickness, clearance or mass.
        # Remove the empty space around the pull, side gaps and tray interior.
        report = prepare_parts(
            root / "scan",
            plan,
            stroke=path,
            link="upper",
            mass_kg=0.65,
            bounds_m=[-0.166, -0.22, 0.236, 0.166, 0.19, 0.439],
            void_m=[
                [-0.19, -0.22, 0, -0.058, -0.163, 0.46],
                [0.058, -0.22, 0, 0.19, -0.163, 0.46],
                [-0.058, -0.22, 0, 0.058, -0.163, 0.346],
                [-0.058, -0.22, 0.371, 0.058, -0.163, 0.46],
                [-0.169, -0.17, 0.236, -0.166, 0.19, 0.439],
                [0.166, -0.17, 0.236, 0.169, 0.19, 0.439],
                [-0.154, -0.147, 0.25, 0.154, 0.178, 0.439],
            ],
        )
    rv.export_assets(root / "scan", root / "library", parts=plan)
    with ra.ObservationLibrary(root / "library") as library:
        asset = ra.ggg.loads(next(iter(library)).record())
    report["validation"] = rv.exercise(asset, "upper")
    report["moving_colliders"] = sum(p.link == "upper" and p.collision for p in asset.parts)
    (root / "check.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, help="Local cabinet17.mp4")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--infer-panel",
        action="store_true",
        help="Discover the handle and drawer without a marked region or manual cuts",
    )
    args = parser.parse_args()
    print(json.dumps(run(args.clip, args.output, infer=args.infer_panel), indent=2))

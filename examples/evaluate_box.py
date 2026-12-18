"""Check the saved sugar box in the other cameras of YCB-Video scene 49."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from evaluate_real import photo
from PIL import Image, ImageDraw, ImageFont
from real_metrics import overlap

import robovision as rv
from robovision.appearance import project_base_color
from robovision.preview import _mesh

ROOT = "test/000049"


def pose(camera):
    matrix = np.eye(4)
    matrix[:3, :3] = np.reshape(camera["cam_R_w2c"], (3, 3))
    matrix[:3, 3] = np.array(camera["cam_t_w2c"]) * 0.001
    return matrix


def comparison(archive, rgb, mask, filename):
    board = Image.new("RGB", (1200, 348), "#edf1f4")
    draw = ImageDraw.Draw(board)
    model = Image.fromarray(np.where(mask[:, :, None], rgb, [46, 63, 77]).astype(np.uint8))
    for i, (label, view, crop) in enumerate(
        [
            ("Input photo", photo(archive, f"{ROOT}/rgb/000001.png"), (179, 121, 479, 346)),
            ("Held-out photo", photo(archive, f"{ROOT}/rgb/000521.png"), (159, 138, 459, 363)),
            ("GLB from that camera", model, (159, 138, 459, 363)),
        ]
    ):
        board.paste(view.crop(crop).resize((384, 288), Image.Resampling.LANCZOS), (400 * i + 8, 8))
        draw.text(
            (400 * i + 200, 320),
            label,
            fill="#102c3f",
            font=ImageFont.load_default(size=21),
            anchor="mm",
        )
    board.save(filename)


def evaluate(directory, archive, preview):
    node = rv.Node.from_scan(directory)
    fusion = node.evidence["scan"]["fusion"]
    mesh = _mesh(node.visual)
    cameras = json.loads(archive.read(f"{ROOT}/scene_camera.json"))
    world = np.linalg.inv(pose(cameras["1"])) @ fusion["first_camera_from_asset"]
    scores = {}
    for key, camera in cameras.items():
        if key == "1":
            continue
        # The sugar box is instance zero throughout this sequence. No alignment
        # to the other masks or object poses is performed at scoring time.
        observed = np.array(photo(archive, f"{ROOT}/mask_visib/{int(key):06d}_000000.png")) > 0
        k = np.array(camera["cam_K"])[[0, 4, 2, 5]]
        rgb, mask = project_base_color(mesh, pose(camera) @ world, k, observed.shape)
        scores[key] = overlap(observed, mask)
        if key == "521" and preview:
            comparison(archive, rgb, mask, preview)
    return {
        "views": len(scores),
        "median_iou": float(np.median(list(scores.values()))),
        "iou": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("archive", type=Path, help="ycbv_test_bop19.zip")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        print(json.dumps(evaluate(args.directory, archive, args.preview), indent=2))

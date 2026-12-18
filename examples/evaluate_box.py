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


def evaluate(directory, archive, preview, *, video_split=False, select=None):
    if select:
        # Score the original reconstruction before any tabletop adjustments,
        # with the same camera anchor as the fitted box.
        take = rv.Recording.load(directory)
        (node,) = (n for n in take.scene().nodes if n.name == select)
        index = take.data["frames"][node.evidence["view_indices"][0]]["frame"]
    else:
        node = rv.Node.from_scan(directory)
        index = 0
    fusion = node.evidence["scan"]["fusion"]
    mesh = _mesh(node.visual)
    cameras = json.loads(archive.read(f"{ROOT}/scene_camera.json"))
    keys = sorted(cameras, key=int)
    if "sweep" in fusion:
        sweep = fusion["sweep"]
        index = sweep["video_frames"][sweep["retained"][0]]
    # A still-image twin also records its sole camera as a one-element sweep.
    still = "twin" in fusion and fusion.get("sweep", {}).get("video_frames") == [0]
    if (select or "sweep" in fusion and not still) and not video_split:
        raise ValueError("Use --video-split and reconstruct from the 60-frame training clip only")
    held = keys[2::5] if video_split else keys[1:]
    inputs = [k for k in keys if k not in held]
    if "sweep" in fusion and max(sweep["video_frames"]) >= len(inputs):
        raise ValueError("Video frame IDs exceed the length of the training clip")
    world = np.linalg.inv(pose(cameras[inputs[index]])) @ fusion["first_camera_from_asset"]
    scores = {}
    color_errors = []
    for key in held:
        camera = cameras[key]
        # The sugar box is instance zero throughout this sequence. No alignment
        # to the other masks or object poses is performed at scoring time.
        observed = np.array(photo(archive, f"{ROOT}/mask_visib/{int(key):06d}_000000.png")) > 0
        k = np.array(camera["cam_K"])[[0, 4, 2, 5]]
        rgb, mask = project_base_color(mesh, pose(camera) @ world, k, observed.shape)
        scores[key] = overlap(observed, mask)
        common = observed & mask
        if common.any():
            actual = np.array(photo(archive, f"{ROOT}/rgb/{int(key):06d}.png").convert("RGB"))
            color_errors.append(np.abs(rgb[common].astype(float) - actual[common]).mean())
        if key == "521" and preview:
            comparison(archive, rgb, mask, preview)
    return {
        "views": len(scores),
        "anchor": inputs[index],
        "median_iou": float(np.median(list(scores.values()))),
        "median_rgb_mae_255": float(np.median(color_errors)) if color_errors else None,
        "overlapping_views": len(color_errors),
        "iou": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("archive", type=Path, help="ycbv_test_bop19.zip")
    parser.add_argument("--preview", type=Path)
    parser.add_argument(
        "--video-split",
        action="store_true",
        help="Use real_capture.py's 15 held-out frames. Only for that split or the first photo",
    )
    parser.add_argument("--select", help="Score an original video recording track instead")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        result = evaluate(
            args.directory, archive, args.preview, video_split=args.video_split, select=args.select
        )
        print(json.dumps(result, indent=2))

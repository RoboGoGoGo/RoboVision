"""Compare a saved product to an independent mask video at its fitted input frames."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import cv2 as cv
import numpy as np

import robovision as rv
from robovision.appearance import project_base_color
from robovision.preview import _mesh
from robovision.video import decode


def evaluate(directory, video):
    node = rv.Node.from_scan(directory)
    fusion = node.evidence["scan"]["fusion"]
    tracking = fusion["twin"]["tracking"]
    size = tuple(tracking["working_size"])
    indices = fusion["sweep"]["video_frames"]
    poses = np.asarray(fusion["camera_from_first"]) @ fusion["first_camera_from_asset"]
    cameras = dict(zip(indices, zip(poses, fusion["intrinsics"], strict=True), strict=True))
    mesh = _mesh(node.visual)
    scores = {}
    with closing(decode(video)) as masks:
        for index, image in enumerate(masks):
            if index not in cameras:
                continue
            if list(image.shape[1::-1]) != tracking["source_size"]:
                raise ValueError("Mask video resolution differs from the source")
            mask = cv.resize(image[:, :, 0], size, interpolation=cv.INTER_AREA) > 127
            pose, k = cameras[index]
            _, projection = project_base_color(mesh, pose, k, mask.shape)
            scores[index] = float((projection & mask).sum() / (projection | mask).sum())
            if len(scores) == len(cameras):
                break
    if len(scores) != len(indices):
        raise ValueError("Missing or repeated video frames")
    return {
        "frames": len(scores),
        "median_iou": float(np.median(list(scores.values()))),
        "input_view_iou": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="A saved round-product video twin")
    parser.add_argument("video", type=Path, help="Frame-aligned binary mask video")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.directory, args.video), indent=2))

"""Cross-check LeRobot DROID 100 episode seeks against one sequential pass per camera."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from robovision import LeRobotSource


def reference(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        if not cap.isOpened():
            raise ValueError("A decoder with AV1 support is required")
        hashes = []
        while True:
            ok, image = cap.read()
            if not ok:
                return hashes
            hashes.append(hashlib.sha256(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).digest())
    finally:
        cap.release()


def check(root, horizon=8):
    """This pinned subset has one video file per camera and one contiguous data file."""
    source = LeRobotSource(root)
    cameras = source.cameras
    expected = {c: reference(root / f"videos/{c}/chunk-000/file-000.mp4") for c in cameras}
    data = pq.read_table(root / "data/chunk-000/file-000.parquet")
    states = np.array(data["observation.state"].to_pylist())
    actions = np.array(data["action"].to_pylist())
    offset = labeled = windows = 0
    for index in source.episodes:
        episode = source.episode(index)
        stop = offset + episode.length
        if not np.array_equal(states[offset:stop], episode.states) or not np.array_equal(
            actions[offset:stop], episode.actions
        ):
            raise ValueError(f"Command or state mismatch at episode {index}")
        for i, images in enumerate(episode.frames(), start=offset):
            for camera, image in images.items():
                if (
                    i >= len(expected[camera])
                    or hashlib.sha256(image).digest() != expected[camera][i]
                ):
                    raise ValueError(f"Camera mismatch at {camera}, episode {index}, row {i}")
        if episode.instruction:
            labeled += episode.length
            windows += max(0, episode.length - horizon)
        offset = stop
    if offset != len(data) or any(len(hashes) != offset for hashes in expected.values()):
        raise ValueError("Extra or missing video frames or commands")
    return {
        **source.summary(),
        "camera_frames": offset * len(cameras),
        "labeled_frames": labeled,
        "horizon": horizon,
        "training_windows": windows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--horizon", type=int, default=8)
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("Specify a positive horizon")
    print(json.dumps(check(args.directory, args.horizon), indent=2))

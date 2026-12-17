"""Replay a saved video scene using its original recording and camera trajectory."""

import argparse
import json
from contextlib import closing
from pathlib import Path

from robovision import Frame, Keyframe
from robovision.replay import movie
from robovision.video import decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("video", type=Path)
    args = parser.parse_args()
    if (args.scene / "preview.mp4").exists():
        raise FileExistsError("Move the previous preview before replaying")
    doc = json.loads((args.scene / "cameras.json").read_text())
    indices = doc["frame_indices"]
    views = []
    with closing(decode(args.video)) as stream:
        for i, pixels in enumerate(stream):
            if i == indices[len(views)]:
                views.append(Keyframe(i, Frame(pixels, doc["intrinsics"]), 0, 1))
            if len(views) == len(indices):
                break
    if len(views) != len(indices):
        raise ValueError("Recording is missing selected frames")
    movie(args.scene, views, [], simulate=True)


if __name__ == "__main__":
    main()

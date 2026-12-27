"""Build a combined scan from a local YCB-Video BOP test archive with calibrated depth."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from robovision import hybrid
from robovision.gaussian_video import optimize
from robovision.registration import Frame
from robovision.rgbmap import Sweep


def sweep_from_zip(path, scene):
    folder = f"test/{scene:06d}/"
    frames, poses = [], []
    with ZipFile(path) as archive:
        cameras = json.loads(archive.read(folder + "scene_camera.json"))
        keys = sorted(map(int, cameras))
        # Public frame keys can have gaps. Archive IDs index the sorted stream.
        ids = np.linspace(0, len(keys) - 1, 12, dtype=int).tolist()
        for i in ids:
            key = keys[i]
            camera = cameras[str(key)]

            def photo(channel, key=key):
                raw = archive.read(f"{folder}{channel}/{key:06d}.png")
                with Image.open(io.BytesIO(raw)) as image:
                    return np.array(image)

            depth = photo("depth") * camera["depth_scale"] * 0.001
            depth[depth > 1.5] = 0
            k = np.array(camera["cam_K"])[[0, 4, 2, 5]]
            pose = np.eye(4)
            pose[:3, :3] = np.array(camera["cam_R_w2c"]).reshape(3, 3)
            pose[:3, 3] = np.array(camera["cam_t_w2c"]) * 0.001
            poses.append(pose)
            frames.append(Frame(photo("rgb"), k, depth=depth))
    return Sweep(tuple(frames), poses[0] @ np.linalg.inv(np.stack(poses))), ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--scene", type=int, choices=range(48, 60), default=50)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".zip":
        parser.error("Choose a new ZIP output")
    sweep, ids = sweep_from_zip(args.archive, args.scene)
    # Keep the recorded camera path. Store one measured reference for later rebuilds.
    depth = sweep.frames[0].depth[235:246, 315:326]
    if not (depth > 0).any():
        parser.error("No valid center depth")
    anchor = [320, 240, float(np.median(depth[depth > 0]))]
    vertices, sweep, _, _ = optimize(sweep, 350, 120000, fixed=True)
    result = hybrid.build(
        args.output,
        vertices,
        sweep,
        ids,
        review=True,
        resolution=192,
        anchor=anchor,
        measured_depth=True,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

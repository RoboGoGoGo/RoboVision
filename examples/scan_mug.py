"""Reconstruct one YCB-V mug using supplied poses and real visible masks."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from evaluate_real import photo
from scipy.ndimage import binary_erosion

from robovision import View, reconstruct


def captures(path, scene, use_depth):
    with ZipFile(path / "ycbv_test_bop19.zip") as z:
        poses, infos, cameras = [
            json.loads(z.read(f"{scene}/{n}.json"))
            for n in ("scene_gt", "scene_gt_info", "scene_camera")
        ]
        for key in sorted(poses, key=int)[::8]:
            frame = f"{int(key):06d}"
            i = next(j for j, p in enumerate(poses[key]) if p["obj_id"] == 14)
            if infos[key][i]["visib_fract"] < 0.95:
                continue
            pose = poses[key][i]
            rgb = photo(z, f"{scene}/rgb/{frame}.png")
            mask = photo(z, f"{scene}/mask_visib/{frame}_{i:06d}.png")
            cam = cameras[key]
            k = np.array(cam["cam_K"]).reshape(3, 3)
            r = np.array(pose["cam_R_m2c"]).reshape(3, 3)
            t = np.array(pose["cam_t_m2c"]) * 0.001 - r @ np.full(3, 0.09)
            depth = np.asarray(photo(z, f"{scene}/depth/{frame}.png")) * cam["depth_scale"] * 0.001
            # Discard background leakage outside the entire scan cube.
            depth[abs(depth - (t + r @ np.full(3, 0.09))[2]) > 0.09 * np.sqrt(3)] = 0
            # Registration at silhouette boundaries is unreliable on thin handles.
            depth[~binary_erosion(np.asarray(mask) > 0, iterations=4)] = 0
            yield View.capture(
                rgb, k @ np.column_stack([r, t]), mask=mask, depth=depth if use_depth else None
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depth", action="store_true")
    args = parser.parse_args()
    views = [
        v for n in ("000048", "000055") for v in captures(args.directory, "test/" + n, args.depth)
    ]
    scan = reconstruct(views, size=(0.18,) * 3, mass=0.3, resolution=96, depth_tolerance=0.008)
    report = scan.save(args.output)
    print(report)
    with ZipFile(args.directory / "ycbv_models.zip") as z:
        info = json.loads(z.read("models/models_info.json"))["14"]
    truth = np.array([info["size_" + axis] for axis in "xyz"])
    print("Absolute extent errors (mm)", abs(np.array(report["size_m"]) * 1000 - truth))


if __name__ == "__main__":
    main()

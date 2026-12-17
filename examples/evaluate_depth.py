"""Measure vertical extent against RoboAssets bounds with aligned synthetic depth."""

import argparse
from pathlib import Path

import numpy as np
import roboassets as ra
import robographics as rg
from PIL import Image

import robovision as rv

K = (440.0, 440.0, 191.5, 191.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="Write the fan RGB, mask and millimetre depth")
    parser.add_argument("--models", nargs="+", default=ra.REFERENCES, choices=ra.REFERENCES)
    args = parser.parse_args()
    renderer = rg.Renderer(384, 384, shadow_size=512)
    errors = {"visible": [], "support": []}
    accepted = {k: [] for k in errors}
    for i, name in enumerate(args.models):
        asset = ra.reference(name, scale=0.8 + 0.1 * (i % 5))
        place = ra.Place("object", asset)
        center = place.bounds.mean(axis=0)
        dimensions = np.ptp(place.bounds, axis=0)
        distance = np.linalg.norm(dimensions) * 1.45
        # 30 degrees down, viewing the front of the object.
        eye = center + distance * np.array([0, -np.sqrt(0.75), 0.5])
        camera = rg.Camera(
            tuple(eye), tuple(center), near=distance * 0.1, far=distance * 2, intrinsics=K
        )
        scene = ra.Visuals([place], label_resolution=256).scene
        frame = renderer.render(scene, camera)
        foreground = frame.instance != 0
        subject = rv.isolate(frame.rgb, foreground)
        for mode in errors:
            support = eye[2] - place.bounds[0, 2] if mode == "support" else None
            depth = rv.DepthFrame(
                frame.depth, K, up=(0, -np.sqrt(0.75), -0.5), camera_height=support
            )
            result = depth.measure(subject)
            error = abs(result.height_m / dimensions[2] - 1)
            errors[mode].append(error)
            if not result.underresolved:
                accepted[mode].append(error)
        if args.save and name == "cooling_fan":
            args.save.mkdir(exist_ok=True, parents=True)
            Image.fromarray(frame.rgb).save(args.save / "rgb.png")
            Image.fromarray(foreground).save(args.save / "mask.png")
            mm = np.rint(np.where(foreground, frame.depth, 0) * 1000).astype(np.uint16)
            Image.fromarray(mm).save(args.save / "depth.png")
            print(f"Fan ground truth {dimensions[2]:.7f} m, camera height {support:.7f} m")
    for mode, values in [*errors.items(), *((f"{k} resolved", v) for k, v in accepted.items())]:
        if not values:
            continue
        median, p90 = np.percentile(values, [50, 90])
        print(
            f"{mode}: {len(values)} models, absolute relative height error: "
            f"median {median:.2%}, p90 {p90:.2%}, max {max(values):.2%}"
        )


if __name__ == "__main__":
    main()

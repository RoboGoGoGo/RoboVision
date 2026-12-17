"""Render the reference views and a separate evaluation set with RoboGraphics."""

import argparse
from pathlib import Path

import numpy as np
import roboassets as ra
import robographics as rg
from angles import TEST, VIEWS
from PIL import Image


def render(renderer, model, views, *, test=False):
    place = ra.Place("subject", model)
    center = place.bounds.mean(axis=0)
    size = np.linalg.norm(np.ptp(place.bounds, axis=0))
    light = rg.Light((0.85 if test else -0.55, -0.65, 1), tuple(center), size * 1.1, 3.7)
    scene = ra.Visuals([place], light=light, label_resolution=256).scene
    cameras = []
    for az, el in views:
        a, e = np.deg2rad([az, el])
        ray = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
        cameras.append(
            rg.Camera(
                tuple(center + ray * size * (1.95 if test else 3)),
                tuple(center),
                near=size * 0.2,
                far=size * 6,
                fovy=34,
                ortho_height=None if test else size * 1.12,
            )
        )
    frame = renderer.render_batch(scene, cameras)
    for rgb, ids in zip(frame.rgb, frame.instance, strict=True):
        mask = ids != 0
        if not mask.any() or mask[[0, -1]].any() or mask[:, [0, -1]].any():
            raise RuntimeError(f"Missing or clipped {model.name}")
        yield Image.fromarray(np.dstack((rgb, mask.astype(np.uint8) * 255)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--models", nargs="+", choices=ra.REFERENCES, default=ra.REFERENCES)
    args = parser.parse_args()
    renderer = rg.Renderer(288, 288, shadow_size=512)
    for i, name in enumerate(args.models, 1):
        model = ra.reference(name)
        for split, views in (("index", VIEWS), ("test", TEST)):
            dest = args.directory / split / name
            dest.mkdir(parents=True, exist_ok=True)
            for (az, el), image in zip(
                views, render(renderer, model, views, test=split == "test"), strict=True
            ):
                image.save(dest / f"{az}_{el}.png", compress_level=1)
        if i % 25 == 0 or i == len(args.models):
            print(i, name, flush=True)


if __name__ == "__main__":
    main()

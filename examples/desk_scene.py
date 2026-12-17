"""Render a source frame and masks, reconstruct from pixels, reload and compare views."""

import argparse
import json
from pathlib import Path

import numpy as np
import roboassets as ra
import robographics as rg
from PIL import Image, ImageDraw, ImageFont

import robovision as rv
from robovision.preview import render
from robovision.scene_cli import read_instances


def source(directory):
    w, h = 960, 640
    cam = rv.Camera((697, 697, 479.5, 319.5), (0, -0.8, -0.6), 1.54)
    items = [
        ("dining table", ra.load("table"), (0, 1.04, 0), 0),
        ("keyboard", ra.reference("keyboard"), (-0.03, 0.91, 0.76), -0.08),
        ("mouse", ra.load("mouse"), (0.28, 0.91, 0.76), -0.28),
        ("cell phone", ra.reference("smartphone"), (-0.35, 0.89, 0.76), 0.24),
        ("cooling_fan", ra.reference("cooling_fan"), (-0.38, 1.17, 0.76), 0.26),
        ("book", ra.load("book"), (0.12, 1.19, 0.76), -0.35),
        ("mug", ra.reference("mug"), (0.42, 1.19, 0.76), 0),
    ]
    places = [ra.Place(f"item_{i}", asset, pt, yaw) for i, (_, asset, pt, yaw) in enumerate(items)]
    light = rg.Light((-0.25, -0.6, 1), (0, 1.04, 0.5), 2.2, 4.0)
    vis = ra.Visuals(places, light=light, label_resolution=256)
    frame = rg.Renderer(w, h, shadow_size=1024).render(vis.scene, cam.render_camera())
    rows = []
    for i, (name, _, _, _) in enumerate(items):
        ids = [v for k, v in vis.labels.items() if k.startswith(f"item_{i}.")]
        mask = np.isin(frame.instance, ids)
        if not mask.any():
            raise ValueError(f"{name} is occluded")
        filename = f"mask-{i}.png"
        Image.fromarray(mask).save(directory / filename)
        row = {"label": name, "mask": filename}
        if name in ("cooling_fan", "mug"):
            row["reference"] = name
        rows.append(row)
    (directory / "instances.json").write_text(json.dumps(rows, indent=2) + "\n")
    mm = np.rint(1000 * np.where(frame.instance != 0, frame.depth, 0)).astype(np.uint16)
    Image.fromarray(mm).save(directory / "depth.png")
    photo = Image.fromarray(
        np.where((frame.instance != 0)[:, :, None], frame.rgb, np.array([233, 239, 244], np.uint8))
    )
    photo.save(directory / "rgb.png")
    return cam, mm / 1000, photo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    folder.mkdir(exist_ok=False, parents=True)
    camera, depth, rgb = source(folder)
    scene = rv.capture(
        rgb,
        depth=depth,
        instances=read_instances(folder / "instances.json"),
        intrinsics=camera.intrinsics,
        height=camera.height_m,
        up=camera.up,
    )
    scene.save(folder / "scene")
    restored = rv.Scene.load(folder / "scene")
    report = rv.validate(restored, steps=100)
    print(report)
    assert report["ok"] and len(restored.nodes) == 7
    board = Image.new("RGB", (1504, 411), "#f6f8fa")
    draw = ImageDraw.Draw(board)
    for i, (title, photo) in enumerate(
        [
            ("RGB-D input", rgb),
            ("Saved scene", render(restored)),
            ("Alternate view", render(restored, overview=True)),
        ]
    ):
        x = 16 + 496 * i
        board.paste(photo.resize((480, 320), Image.Resampling.LANCZOS), (x, 16))
        draw.text(
            (x + 240, 370), title, anchor="mm", font=ImageFont.load_default(size=23), fill="#133651"
        )
    board.save(folder / "gallery.png")


if __name__ == "__main__":
    main()

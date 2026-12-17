"""Render a milk carton from several cameras and estimate their poses from the pictures."""

import argparse
import json
from pathlib import Path

import numpy as np
import roboassets as ra
import robographics as rg
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import map_coordinates

import robovision as rv
from robovision.fusion import fuse_manifest

K = (740.0, 740.0, 239.5, 239.5)
CENTER = np.array([0.0, 0.0, 0.11])


def board():
    # A stationary textured backdrop supplies matches outside the object masks.
    noise = np.random.default_rng(722)
    image = Image.new("L", (1024, 1024), 224)
    draw = ImageDraw.Draw(image)
    for _ in range(5200):
        x, y = noise.integers(0, 1024, size=2)
        r = int(noise.integers(1, 6))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=int(noise.integers(120, 210)))
    return np.asarray(image)


def backdrop(texture, eye, forward):
    v, u = np.indices((480, 480))
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rays = (
        forward + ((u - K[2]) / K[0])[:, :, None] * right + ((v - K[3]) / K[1])[:, :, None] * down
    )
    wall = 0.20
    depth = np.minimum((wall - eye[1]) / rays[:, :, 1], -eye[2] / np.minimum(rays[:, :, 2], -1e-7))
    x, y, z = np.moveaxis(eye + rays * depth[:, :, None], 2, 0)
    pixels = map_coordinates(texture, [512 - 900 * (y + z), 512 + 900 * x], order=1, mode="wrap")
    return np.stack((pixels - 12, pixels - 4, pixels), axis=2), depth


def capture(folder, renderer):
    light = rg.Light((0.12, -0.6, 1), tuple(CENTER), 0.52, 3.6)
    scene = ra.Visuals([ra.Place("source", ra.reference("milk_carton"))], light=light).scene
    texture = board()
    views = []
    angles = [0, 20, 40, 60, -20, -40, -60]
    for i, angle in enumerate(angles):
        theta = np.radians(angle)
        eye = CENTER + [0.44 * np.sin(theta), -0.44 * np.cos(theta), 0.13]
        forward = (CENTER - eye) / np.linalg.norm(CENTER - eye)
        camera = rg.Camera(tuple(eye), tuple(CENTER), intrinsics=K)
        frame = renderer.render(scene, camera)
        mask = frame.instance != 0
        background, z = backdrop(texture, eye, forward)
        rgb = np.where(mask[:, :, None], frame.rgb, background)
        depth = np.where(mask, frame.depth, z)
        Image.fromarray(rgb).save(folder / f"{i}.png")
        Image.fromarray(mask).save(folder / f"{i}-mask.png")
        Image.fromarray(np.rint(depth * 1000).astype(np.uint16)).save(folder / f"{i}-depth.png")
        views.append({"image": f"{i}.png", "mask": f"{i}-mask.png", "depth": f"{i}-depth.png"})
    doc = {
        "intrinsics": K,
        "up": [0, -0.44, -0.13],
        "depth_scale": 0.001,
        "resolution": 96,
        "max_misses": 0,  # Synthetic masks have no occlusions or missing labels.
        "views": views,
    }
    (folder / "views.json").write_text(json.dumps(doc, indent=2) + "\n")

    rgb = dict(doc)
    del rgb["depth_scale"]
    rgb["baseline_m"] = 2 * 0.44 * np.sin(np.radians(angles[1] / 2))
    rgb["views"] = [{"image": v["image"], "mask": v["mask"]} for v in views]
    (folder / "rgb.json").write_text(json.dumps(rgb, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    folder = args.directory
    folder.mkdir(exist_ok=False, parents=True)
    renderer = rg.Renderer(480, 480, shadow_size=1024)
    capture(folder, renderer)
    scan = fuse_manifest(folder / "views.json")
    report = scan.save(folder / "scan")
    print(report["size_m"], report["projected_area_fraction"], report["fusion"]["registration"])
    node = scan.node("recovered", (0, 0, 0))
    result = rv.Scene(rv.Camera(K, (0, -0.44, -0.13), 0.24), (node,))
    result.save(folder / "scene")
    restored = rv.Scene.load(folder / "scene")
    check = rv.validate(restored, steps=100)
    print(check)
    if not check["ok"]:
        raise RuntimeError("Reconstructed carton failed validation")
    light = rg.Light((0.12, -0.6, 1), tuple(CENTER), 0.52, 3.6)
    model = ra.Visuals(restored.places, light=light, skins=restored.skins()).scene
    board = Image.new("RGB", (1488, 504), "#eef3f6")
    draw = ImageDraw.Draw(board)
    for i, idx in enumerate((5, 0, 2, None)):
        if idx is not None:
            view = Image.open(folder / f"{idx}.png").convert("RGBA")
            view.putalpha(Image.open(folder / f"{idx}-mask.png").convert("L"))
        else:
            frame = renderer.render(
                model, rg.Camera((0.15, -0.44, 0.19), tuple(CENTER), intrinsics=K)
            )
            view = Image.fromarray(
                np.dstack((frame.rgb, (frame.instance > 0).astype(np.uint8) * 255))
            )
        x = 12 + i * 368
        draw.rounded_rectangle(
            (x, 12, x + 360, 492), radius=15, fill="white" if i < 3 else "#d4e5ef"
        )
        tile = ImageOps.contain(view.crop(view.getbbox()), (286, 369), Image.Resampling.LANCZOS)
        board.paste(tile, (x + 180 - tile.width // 2, 217 - tile.height // 2), tile)
        label = ("Left view", "Front view", "Right view", "Fused mesh")[i]
        draw.text(
            (x + 180, 449), label, anchor="mm", fill="#102f47", font=ImageFont.load_default(size=23)
        )
    board.save(folder / "gallery.png")


if __name__ == "__main__":
    main()

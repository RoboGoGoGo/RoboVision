"""Make a test object, photograph it once and reconstruct from that one rendered view."""

import argparse
import json
from pathlib import Path

import numpy as np
import roboassets as ra
import robographics as rg
from bridge import generate
from PIL import Image, ImageDraw, ImageFont, ImageOps

import robovision as rv
from robovision.scene_cli import read_instances


def render(scene, renderer, camera, proxies=False):
    center = scene.nodes[0].place.bounds.mean(axis=0)
    light = rg.Light((0.3, -0.7, 1), tuple(center), 0.52, 3.3)
    visuals = ra.Visuals(scene.places, light=light, skins={} if proxies else scene.skins())
    frame = renderer.render(visuals.scene, camera)
    return Image.fromarray(
        np.dstack((frame.rgb, (frame.instance > 0).astype(np.uint8) * 255))
    ), frame.depth


def source(folder, renderer):
    # Only the source renderer has access to the multi-view original.
    generate(folder / "original")
    original = rv.from_manifest(folder / "original" / "object.json")
    node = original.node("bridge", (0, 0.48, 0), yaw=0.20)
    camera = rv.Camera((1450, 1450, 399.5, 319.5), (0, -0.8, -0.6), 0.445)
    photo, z = render(rv.Scene(camera, (node,)), renderer, camera.render_camera())
    mask = np.asarray(photo)[:, :, 3] > 0
    Image.fromarray(mask).save(folder / "mask.png")
    photo.save(folder / "input.png")
    Image.fromarray(np.rint(np.where(mask, z, 0) * 1000).astype(np.uint16)).save(
        folder / "depth.png"
    )
    (folder / "instances.json").write_text(
        json.dumps([{"label": "unknown", "mask": "mask.png"}]) + "\n"
    )
    return camera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    folder.mkdir(parents=True, exist_ok=False)
    renderer = rg.Renderer(800, 640, shadow_size=1024)
    camera = source(folder, renderer)
    with Image.open(folder / "depth.png") as depth:
        scene = rv.capture(
            folder / "input.png",
            depth=np.asarray(depth) * 0.001,
            instances=read_instances(folder / "instances.json"),
            intrinsics=camera.intrinsics,
            up=camera.up,
            height=camera.height_m,
            mesh=True,
            resolution=80,
        )
    scene.save(folder / "scene")
    scene = rv.Scene.load(folder / "scene")
    report = rv.validate(scene, steps=100)
    print(report)
    node = scene.nodes[0]
    assert node.visual and report["ok"]
    print(node.evidence["scan"])
    center = node.place.bounds.mean(axis=0)
    side = rg.Camera(tuple(center + [0.28, -0.56, 0.18]), tuple(center), ortho_height=0.29)
    board = Image.new("RGB", (1512, 460), "#eef3f6")
    draw = ImageDraw.Draw(board)
    for i, (label, view) in enumerate(
        (
            ("Single RGB-D input", Image.open(folder / "input.png")),
            ("Reconstructed mesh", render(scene, renderer, side)[0]),
            ("Collision shapes", render(scene, renderer, side, True)[0]),
        )
    ):
        x = 12 + 500 * i
        draw.rounded_rectangle((x, 12, x + 488, 448), radius=16, fill="white")
        tile = ImageOps.contain(view.crop(view.getbbox()), (408, 344), Image.Resampling.LANCZOS)
        board.paste(tile, (x + 244 - tile.width // 2, 200 - tile.height // 2), tile)
        draw.text(
            (x + 244, 406), label, font=ImageFont.load_default(size=24), anchor="mm", fill="#153850"
        )
    board.save(folder / "gallery.png")


if __name__ == "__main__":
    main()

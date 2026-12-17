"""Generate three registered orthographic inputs and render the saved GGG + GLB pair."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import roboassets as ra
import robographics as rg
from PIL import Image, ImageDraw, ImageFont, ImageOps

import robovision as rv


def generate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    views = []
    for side, box in [
        ("front", (44, 78, 467, 433)),
        ("right", (164, 78, 347, 433)),
        ("top", (44, 164, 467, 347)),
    ]:
        img = Image.new("RGBA", (512, 512))
        draw = ImageDraw.Draw(img)
        draw.rectangle(box, fill="#206589")
        if side == "front":
            draw.rectangle((150, 240, 361, 433), fill=(0, 0, 0, 0))
            draw.ellipse((150, 157, 361, 339), fill=(0, 0, 0, 0))
            draw.rectangle((60, 92, 450, 141), fill="#113954")
            draw.text(
                (254, 118),
                "BRIDGE   /   A17",
                font=ImageFont.load_default(size=32),
                anchor="mm",
                fill="white",
            )
            for x in (62, 379):
                for y in (168, 197, 226):
                    draw.polygon(
                        [(x, y + 13), (x + 70, y), (x + 70, y + 15), (x, y + 28)], fill="#ffd163"
                    )
        if side == "right":
            for y in range(116, 217, 20):
                draw.rounded_rectangle((183, y, 328, y + 10), radius=4, fill="#103653")
        if side == "top":
            for x in (88, 423):
                for y in (208, 303):
                    draw.ellipse((x - 14, y - 14, x + 14, y + 14), fill="#112f42")
                    draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill="#9aaab6")
                    draw.line((x - 6, y, x + 6, y), fill="#273541", width=3)
        img.save(folder / f"{side}.png")
        views.append({"image": f"{side}.png", "projection": side})
    manifest = {
        "size_m": [0.24] * 3,
        "resolution": 96,
        "mass_kg": 0.65,
        "finish": "polymer",
        "views": views,
    }
    (folder / "object.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    folder = args.directory
    generate(folder)
    scan = rv.from_manifest(folder / "object.json")
    result = folder / "scan"
    print(scan.save(result))
    asset = ra.import_asset(result / "model.ggg")
    imported = ra.import_mesh(result / "model.glb", name="scan", mass=0.65)
    np.testing.assert_allclose(imported.skin.bounds, asset.bounds, atol=1e-6)
    place = ra.Place("part", asset)
    renderer = rg.Renderer(512, 512, shadow_size=1024)
    board = Image.new("RGB", (1536, 484), "#eef3f6")
    draw = ImageDraw.Draw(board)
    for i, label in enumerate(("Front view", "Right view", "GGG collision proxy", "Textured GLB")):
        if i < 2:
            with Image.open(folder / ("front.png" if i == 0 else "right.png")) as view:
                tile = view.copy()
        else:
            skins = {"part": replace(imported, asset=asset)} if i == 3 else {}
            scene = ra.Visuals(
                [place], skins=skins, light=rg.Light((0.3, -0.7, 1), (0.0, 0.0, 0.08), 0.34, 4.0)
            ).scene
            frame = renderer.render(
                scene, rg.Camera((0.33, -0.6, 0.36), (0, 0, 0.08), ortho_height=0.30)
            )
            tile = Image.fromarray(
                np.dstack([frame.rgb, (frame.instance > 0).astype(np.uint8) * 255])
            )
        x = i * 384
        draw.rounded_rectangle((x + 8, 10, x + 376, 474), radius=18, fill="white")
        tile = ImageOps.contain(tile.crop(tile.getbbox()), (322, 280))
        board.paste(tile, (x + 192 - tile.width // 2, 213 - tile.height // 2), tile)
        draw.text(
            (x + 192, 412), label, fill="#123754", font=ImageFont.load_default(size=25), anchor="mm"
        )
    board.save(folder / "gallery.png")


if __name__ == "__main__":
    main()

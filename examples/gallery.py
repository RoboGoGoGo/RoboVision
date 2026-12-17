"""Export four matches and one new body, reload them and render alternate views."""

import argparse
from pathlib import Path

import numpy as np
import roboassets as ra
import robographics as rg
from PIL import Image, ImageDraw, ImageFont, ImageOps
from render_views import render

import robovision as rv

IMAGES = Path(__file__).parent / "images"


def vase():
    """Draw a side silhouette unrelated to the indexed reference models."""
    y, x = np.mgrid[:288, :288]
    radius = np.interp(y, [30, 56, 89, 148, 194, 236, 257], [52, 38, 38, 77, 83, 71, 57])
    mask = (abs(x - 143.5) < radius) & (y >= 30) & (y <= 257)
    image = np.full((288, 288, 3), 255, np.uint8)
    image[mask] = [45, 148, 146]
    return Image.fromarray(image)


def tile(im):
    return ImageOps.contain(rv.isolate(im).square(), (180, 180))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    vase().save(IMAGES / "vase.png")
    matcher = rv.Matcher("mobilenet", device=args.device)
    renderer = rg.Renderer(480, 480, shadow_size=1024)
    board = Image.new("RGB", (1412, 558), "#f1f5f9")
    draw = ImageDraw.Draw(board)
    text = ImageFont.load_default(size=19)
    title = ImageFont.load_default(size=24)
    for i, (label, name) in enumerate(
        [
            ("Desk fan", "fan"),
            ("Microwave", "microwave"),
            ("Shirt", "shirt"),
            ("Flan", "flan"),
            ("New vase", "vase"),
        ]
    ):
        source = IMAGES / f"{name}.png"
        output = args.directory / f"{name}.ggg"
        if name == "vase":
            result = rv.revolve(source, height=0.20, mass=0.42, wall=0.004)
        else:
            result = rv.fit(source, matcher=matcher, accept_best=True)
        result.save(output)
        asset = ra.import_asset(output)
        angle = (29, 50) if name == "shirt" else (44, 30)
        alternate = next(render(renderer, asset, [angle]))
        x = 167 + i * 254
        draw.rounded_rectangle((x - 24, 14, x + 212, 543), radius=15, fill="white")
        draw.text((x + 94, 42), label, font=title, anchor="mm", fill="#0f243a")
        for y, img in [(66, source), (281, alternate)]:
            tile_img = tile(img)
            board.paste(tile_img, (x + 4, y), tile_img)
        draw.line((x, 262, x + 188, 262), fill="#d5dee9", width=2)
        draw.text((x + 94, 480), asset.name, font=text, anchor="mm", fill="#142c4b")
        draw.text(
            (x + 94, 512),
            f"{asset.fidelity}   /   {len(result.ggg)} bytes",
            font=text,
            anchor="mm",
            fill="#04786d",
        )
        print(label, asset.name, asset.fidelity, len(result.ggg))
    draw.text((70, 156), "Input", font=title, anchor="mm", fill="#25415e")
    draw.text((70, 357), ".ggg", font=title, anchor="mm", fill="#04786d")
    draw.text((70, 388), "New view", font=text, anchor="mm", fill="#25415e")
    board.save(args.directory / "gallery.png")


if __name__ == "__main__":
    main()

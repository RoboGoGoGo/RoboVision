"""Convert one RGB image to independent 3D assets and an editable world."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .camera import RES, render
from .evaluate import load
from .page import viewer
from .physics import separate, write_physics
from .rooms import export


def predict(model, image, device="cpu"):
    rgb = ImageOps.exif_transpose(image).convert("RGB").resize((RES, RES), Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.array(rgb)).unsqueeze(0).to(device)
    return model.predict(pixels)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--three", type=Path, help="Optional offline Rapier copy using Studio node_modules/three"
    )
    args = parser.parse_args()
    model, _ = load(args.checkpoint, "cpu")
    with Image.open(args.image) as image:
        raw = predict(model, image)
    room = separate(raw)
    args.output.mkdir(parents=True, exist_ok=False)
    world = args.output / "room.glb"
    export(room, world, args.output / "assets")
    write_physics(room, args.output, raw)
    Image.fromarray(render(room)[0]).save(args.output / "front.png")
    Image.fromarray(render(room, True)[0]).save(args.output / "reverse.png")
    print(f"{len(room.solids)} predicted objects. Fixed synthetic shell. {world}")
    if args.three:
        viewer(world, args.three)


if __name__ == "__main__":
    main()

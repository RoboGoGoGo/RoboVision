"""Convert one RGB image to independent 3D assets and an editable world."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .camera import RES, render
from .evaluate import load
from .physics import separate, write_physics
from .rooms import export


def viewer(path, three):
    # Embed the installed Studio dependencies and the actual exported GLB.
    # This lets the experiment open directly from disk without a server or CDN.
    imports = {}
    for name, file in {
        "core": "build/three.core.js",
        "three": "build/three.module.js",
        "controls": "examples/jsm/controls/OrbitControls.js",
        "loader": "examples/jsm/loaders/GLTFLoader.js",
        "exporter": "examples/jsm/exporters/GLTFExporter.js",
        "geometry": "examples/jsm/utils/BufferGeometryUtils.js",
        "skeleton": "examples/jsm/utils/SkeletonUtils.js",
    }.items():
        source = (three / file).read_text()
        source = (
            source.replace("'./three.core.js'", "'core'")
            .replace("'../utils/BufferGeometryUtils.js'", "'geometry'")
            .replace("'../utils/SkeletonUtils.js'", "'skeleton'")
        )
        imports[name] = "data:text/javascript;base64," + base64.b64encode(source.encode()).decode()
    rapier = three.parent / "@dimforge/rapier3d-compat"
    for name, source in (
        ("rapier", rapier / "rapier.es.js"),
        ("dynamics", Path(__file__).with_name("dynamics.mjs")),
    ):
        imports[name] = (
            "data:text/javascript;base64," + base64.b64encode(source.read_bytes()).decode()
        )
    template = Path(__file__).with_name("viewer.html").read_text()
    html = (
        template.replace(
            "__LICENSE__", (three / "LICENSE").read_text() + "\n" + (rapier / "LICENSE").read_text()
        )
        .replace("__IMPORTS__", json.dumps({"imports": imports}))
        .replace("__SPEC__", path.with_name("physics.json").read_text())
        .replace("__WORLD__", base64.b64encode(path.read_bytes()).decode())
    )
    path.with_suffix(".html").write_text(html)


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
        "--three", type=Path, help="Studio node_modules/three for an offline interactive HTML"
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

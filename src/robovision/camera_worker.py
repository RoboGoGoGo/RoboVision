"""Studio's local, ephemeral JPEG to kitchen preview worker."""

import base64
import json
import sys
import traceback
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageStat

from .kitchen import preview_meshes
from .kitchen_worker import KitchenWorker
from .validation import validate


def preview(worker, jpeg):
    start = perf_counter()
    try:
        with Image.open(BytesIO(jpeg), formats=["JPEG"]) as source:
            if min(source.size) < 64 or max(source.size) > 1280:
                raise ValueError
            frame = source.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        return {"error": "Use a JPEG between 64 and 1280 pixels per side.", "status": 400}
    # The text-prompted detector can hallucinate a full-frame appliance on black video.
    if ImageStat.Stat(frame.convert("L")).stddev[0] < 5:
        return {"error": "Frame too uniform. Check the lens and lighting.", "status": 422}
    try:
        objects, scene, _ = worker.reconstruct(frame)
    except ValueError:
        return {
            "error": "Show more of the kitchen, including the floor and counters.",
            "status": 422,
        }
    report = validate(scene, steps=0)
    models = {key: base64.b64encode(raw).decode("ascii") for key, raw in preview_meshes(scene)}
    return {
        "detections": [
            {"name": f"object_{i:03d}", "label": item.label, "box": item.box}
            for i, item in enumerate(objects)
        ],
        "objects": [
            {
                "name": node.name,
                "label": node.label,
                "model": sha256(node.record).hexdigest(),
                "position": list(node.translation),
                "yaw": node.yaw,
                "design": node.evidence.get("design"),
            }
            for node in scene.nodes
        ],
        "models": models,
        "issues": sorted({item["kind"] for item in report["issues"]}),
        "seconds": round(perf_counter() - start, 3),
    }


def main():
    import torch

    torch.set_num_threads(8)
    models = Path("build/models")
    index = Path("runs/catalog-clip.npz")
    worker = KitchenWorker(
        index=index if index.is_file() else None,
        detector_dir=models / "grounding-dino-tiny",
        sam_dir=models / "SlimSAM-uniform-77",
        depth_dir=models / "depth",
    )
    for line in sys.stdin.buffer:
        try:
            result = preview(worker, base64.b64decode(line.rstrip(), validate=True))
            message = json.dumps(result, allow_nan=False, separators=(",", ":"))
        except Exception:
            traceback.print_exc()
            message = json.dumps({"error": "Could not reconstruct this frame.", "status": 500})
        print(message, file=sys.__stdout__, flush=True)


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        main()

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
from .live_world import FixedCameraWorld
from .spatial import box
from .validation import validate


def _model(node):
    return {
        "model": sha256(node.record).hexdigest(),
        "position": list(node.translation),
        "yaw": node.yaw,
        "design": node.evidence.get("design"),
    }


def preview(worker, jpeg, world=None, emit=None, *, photo=False):
    limit = 1920 if photo else 1280
    start = perf_counter()
    try:
        with Image.open(BytesIO(jpeg), formats=["JPEG"]) as source:
            if min(source.size) < 64 or max(source.size) > limit:
                raise ValueError
            frame = source.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        return {"error": f"Use a JPEG between 64 and {limit} pixels per side.", "status": 400}
    # The text-prompted detector can hallucinate a full-frame appliance on black video.
    if ImageStat.Stat(frame.convert("L")).stddev[0] < 5:
        return {"error": "Frame too uniform. Check the lens and lighting.", "status": 422}
    if world and not world.compatible(frame):
        return {
            "error": "View changed. Return the camera to its original position or reset the world.",
            "status": 422,
        }
    try:
        options = {"camera": world.camera} if world and world.camera else {}
        if world and isinstance(worker, KitchenWorker):
            options["world"] = world
        objects, raw, _ = worker.reconstruct(frame, **options)
    except ValueError:
        return {
            "error": "Show more of the kitchen, including the floor and counters.",
            "status": 422,
        }
    if photo:
        # Generate anchor metadata from this photo alone. Never join a live session.
        world = FixedCameraWorld()
    if world:
        scene, ids = world.update(frame, objects, raw)
    else:
        scene, ids = raw, {n.name: n.name for n in raw.nodes}
    observed = {ids[n.name]: n for n in raw.nodes}
    parts = []
    for node in scene.nodes:
        part = {"name": node.name, "label": node.label, **_model(node)}
        if world:
            track = world.tracks[node.name]
            bounds = box(node.place)
            part.update(
                parent=track.parent,
                local=track.local.tolist(),
                localYaw=track.yaw,
                hits=track.hits,
                missed=track.missed,
                confidence=round(track.confidence, 3),
                role=node.role,
                center=bounds.center.tolist(),
                size=(bounds.half * 2).tolist(),
                observed=_model(observed[node.name]) if node.name in observed else None,
            )
        parts.append(part)
    result = {
        "camera": {
            "up": list(scene.camera.up),
            "height": scene.camera.height_m,
            "focal": scene.camera.intrinsics[0],
            "width": frame.width,
            "heightPx": frame.height,
            "floor": raw.evidence.get("floor_rgb"),
        },
        "detections": [
            {"name": ids.get(name, name), "label": item.label, "box": item.box}
            for i, item in enumerate(objects)
            for name in [f"object_{i:03d}"]
        ],
        "objects": parts,
        "sequence": world.sequence if world else 1,
        "seconds": round(perf_counter() - start, 3),
    }
    if photo:
        result["photo"] = raw.evidence["photo"]
    if emit:
        emit({**result, "stage": "coarse"})
    report = validate(scene, steps=0)
    models = {
        key: base64.b64encode(data).decode("ascii")
        for key, data in preview_meshes(scene.nodes + raw.nodes)
    }
    return {
        **result,
        "stage": "refined",
        "models": models,
        "issues": sorted({item["kind"] for item in report["issues"]}),
        "seconds": round(perf_counter() - start, 3),
    }


def _send(result):
    message = json.dumps(result, allow_nan=False, separators=(",", ":"))
    print(message, file=sys.__stdout__, flush=True)


def main():
    import torch

    torch.set_num_threads(8)
    models = Path("build/models")
    index = Path("runs/catalog-clip.npz")
    index = index if index.is_file() else None
    photo = "--photo" in sys.argv[1:]
    if photo:
        from .photo_worker import PhotoWorker
        from .segment import URL

        if (Path("build/torch/hub/checkpoints") / Path(URL).name).is_file():
            torch.hub.set_dir("build/torch/hub")
        worker = PhotoWorker(
            models, index, lambda message: _send({"stage": "progress", "message": message})
        )
    else:
        worker = KitchenWorker(
            index=index,
            detector_dir=models / "grounding-dino-tiny",
            sam_dir=models / "SlimSAM-uniform-77",
            depth_dir=models / "depth",
        )
    # Browser-generated random keys keep independent tabs and restarts isolated.
    sessions = {}
    for line in sys.stdin.buffer:
        try:
            request = json.loads(line)
            key = None if photo else request.get("session")
            world = None
            if key:
                now = perf_counter()
                sessions = {k: v for k, v in sessions.items() if now - v[0] < 60}
                world = sessions.pop(key, (None, FixedCameraWorld()))[1]
                if len(sessions) >= 3:
                    del sessions[next(iter(sessions))]
            jpeg = base64.b64decode(request["image"], validate=True)
            result = preview(worker, jpeg, world, _send if key or photo else None, photo=photo)
            _send(result)
            if photo:
                del line, request, jpeg, result
            if key:
                sessions[key] = (perf_counter(), world)
        except Exception:
            traceback.print_exc()
            _send({"error": "Could not reconstruct this frame.", "status": 500})


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        main()

"""Single-photo kitchen fitting for Studio. All candidates use the same source masks."""

from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .capture import capture
from .kitchen_worker import KitchenWorker
from .monocular import IndoorDepth
from .segment import URL
from .validation import refine, validate

_CORNERS = np.array(list(product((-1, 1), repeat=3)))


def _mask_fit(camera, node, mask):
    """Project visible part bounds separately so openings between legs remain empty."""
    try:
        import cv2
    except ImportError:
        return node.evidence.get("projection_iou", 0)
    scale = min(1, 384 / max(mask.shape))
    height, width = np.maximum(1, np.rint(np.array(mask.shape) * scale).astype(int))
    pixels = np.zeros((height, width), np.uint8)
    place = node.place
    corners = np.array([p.center + p.half * _CORNERS for p in place.asset.parts if p.visible])
    if not corners.size:
        return 0.0
    xyz = corners @ place.root[:3, :3].T + place.root[:3, 3]
    try:
        uv = camera.project(xyz) * scale
    except ValueError:
        return 0.0
    for face in np.rint(uv.clip(-16384, 16384)).astype(np.int32):
        cv2.fillConvexPoly(pixels, cv2.convexHull(face), 1)
    observed = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    return np.count_nonzero(observed & pixels) / max(1, np.count_nonzero(observed | pixels))


def _quality(scene, objects):
    """Compare candidate rooms on coverage, approximate silhouettes and contact errors."""
    masks = {f"object_{i:03d}": o.mask for i, o in enumerate(objects)}
    score = 0.0
    for node in scene.nodes:
        if node.name not in masks:
            continue
        if node.role == "support" or node.label in {
            "refrigerator",
            "dishwasher",
            "oven",
            "chair",
            "stool",
        }:
            fit = _mask_fit(scene.camera, node, masks[node.name])
            score += fit * (2 if node.role == "support" else 1)
        else:
            score += 0.15 * node.evidence.get("projection_iou", 0)
    return score - 2 * len(validate(scene)["issues"])


class PhotoWorker:
    """Full-size detection, then independent fits for each local metric depth model."""

    def __init__(self, models, index, notice):
        import torch

        self.notice = notice
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(URL).name
        hybrid = checkpoint.is_file()
        clip = None
        if index and (models / "clip").is_dir():
            with np.load(index, allow_pickle=False) as data:
                if "clip_text" in data:
                    clip = models / "clip"
        self.worker = KitchenWorker(
            full=True,
            hybrid=hybrid,
            index=index,
            clip_dir=clip,
            detector_dir=models / "grounding-dino-tiny",
            sam_dir=models / "SlimSAM-uniform-77",
            depth_dir=models / "depth",
        )
        self.depths = {}
        for name in ("Large", "Base"):
            path = models / f"Depth-Anything-V2-Metric-Indoor-{name}-hf"
            if (path / "config.json").is_file():
                self.depths[name] = IndoorDepth(model_dir=path)
        self.depths["Small"] = self.worker.depth

    def reconstruct(self, frame):
        self.notice("Detecting furniture, appliances and smaller objects…")
        objects, structure = self.worker.detect(frame)
        detected = perf_counter()
        best = None
        fits = 0
        for name, predictor in self.depths.items():
            self.notice(f"Fitting furniture with Depth Anything V2 {name}…")
            try:
                scene = capture(
                    frame,
                    kitchen=True,
                    instances=objects,
                    predictor=predictor,
                    matcher=self.worker.matcher,
                )
            except ValueError:
                # Different depth estimates can disagree on the floor plane.
                continue
            fits += 1
            if validate(scene)["issues"]:
                scene = refine(scene, limit=0.03)
            score = _quality(scene, objects)
            if best is None or score > best[0]:
                best = score, name, scene
        if best is None:
            raise ValueError("No usable kitchen layout")
        _, name, scene = best
        self.worker.floor_finish(scene, frame, structure)
        scene.evidence["photo"] = {
            "depth": name,
            "fits": fits,
            "hybrid": self.worker.detector.backend == "hybrid",
            "clip": self.worker.matcher is not None and self.worker.matcher.clip is not None,
        }
        return objects, scene, detected

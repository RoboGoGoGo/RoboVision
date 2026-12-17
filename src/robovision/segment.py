"""Instance masks in source pixel coordinates. ML is optional."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .decision import classify
from .image import _foreground, _read
from .neural import checkpoint
from .proposals import describe_controls

URL = "https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth"
DIGEST = "bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0"


@dataclass(frozen=True)
class Instance:
    label: str
    score: float
    mask: np.ndarray
    reference: str | None = None
    role: str | None = None

    @property
    def box(self):
        return Image.fromarray(self.mask).getbbox()


class Segmenter:
    """Detect COCO classes, text-prompted objects or isolated components."""

    def __init__(
        self, backend="maskrcnn", *, device="cpu", labels=None, detector_dir=None, sam_dir=None
    ):
        self.device = device
        self.backend = backend
        if backend in ("grounded", "hybrid"):
            from .grounded import Grounded

            self.model = Grounded(labels, device, detector_dir, sam_dir)
            if backend == "hybrid":
                self.known = Segmenter(device=device)
            return
        if any(x is not None for x in (labels, detector_dir, sam_dir)):
            raise ValueError(
                "Labels and detector/SAM directories require --backend grounded or hybrid"
            )
        if backend == "components":
            if device != "cpu":
                raise ValueError("Components run on CPU")
            return
        if backend != "maskrcnn":
            raise ValueError("Unknown segmentation backend")
        try:
            import torch
            from torchvision.models.detection import (
                MaskRCNN_ResNet50_FPN_Weights,
                maskrcnn_resnet50_fpn,
            )
        except ImportError as exc:
            raise ImportError("Install robovision[ml] for Mask R-CNN") from exc
        self.labels = MaskRCNN_ResNet50_FPN_Weights.COCO_V1.meta["categories"]
        weights = checkpoint(URL, DIGEST)
        model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model = model.eval().to(device)

    def __call__(self, image, *, threshold=None, min_area=64):
        if threshold is None:
            threshold = 0.30 if self.backend in ("grounded", "hybrid") else 0.65
        if not 0 <= threshold <= 1 or min_area < 1:
            raise ValueError("Use a threshold in [0,1] and positive pixel area")
        rgba = np.asarray(_read(image).convert("RGBA"))
        rgb = rgba[:, :, :3]
        alpha = rgba[:, :, 3] >= 128
        if self.backend in ("grounded", "hybrid"):
            prompted = self.model(np.where(alpha[:, :, None], rgb, 255), alpha, threshold, min_area)
            if self.backend == "grounded":
                return prompted
            from .grounded import combine

            known = self.known(image, threshold=max(0.65, threshold), min_area=min_area)
            return combine(known, prompted, self.model.labels)
        if self.backend == "components":
            fg = _foreground(rgb) if alpha.all() else alpha
            labels, n = ndimage.label(fg, np.ones((3, 3)))
            sizes = np.bincount(labels.ravel(), minlength=n + 1)
            order = np.argsort(-sizes, kind="stable")
            return [
                Instance("foreground", 1.0, labels == i)
                for i in order
                if i and sizes[i] >= min_area
            ]
        import torch

        with torch.inference_mode():
            data = (
                torch.from_numpy(np.where(alpha[:, :, None], rgb, 255))
                .to(self.device)
                .permute(2, 0, 1)
                / 255.0
            )
            result = self.model([data])[0]
            keep = result["scores"] >= threshold
            masks = (result["masks"][keep, 0] >= 0.5).cpu().numpy() & alpha
            ids = result["labels"][keep].tolist()
            scores = result["scores"][keep].tolist()
        return [
            Instance(self.labels[i], score, mask)
            for i, score, mask in zip(ids, scores, masks, strict=True)
            if mask.sum() >= min_area
        ]

    def save(self, image, output, *, propose=False, **options):
        path = Path(output)
        source = _read(image).convert("RGB")
        instances = self(image, **options)
        path.mkdir(parents=True, exist_ok=False)
        rows = []
        for i, item in enumerate(instances):
            mask = Image.fromarray(item.mask).convert("L")
            cutout = source.copy()
            cutout.putalpha(mask)
            mask.save(path / f"{i:03d}-mask.png")
            cutout.crop((item.box[0] - 2, item.box[1] - 2, item.box[2] + 2, item.box[3] + 2)).save(
                path / f"{i:03d}.png"
            )
            rows.append(
                {
                    "label": item.label,
                    "score": item.score,
                    "xyxy": item.box,
                    "mask": f"{i:03d}-mask.png",
                    "cutout": f"{i:03d}.png",
                }
            )
            decision = classify(item.label, item.score)
            rows[-1]["decision"] = asdict(decision)
            if propose and decision.reference:
                from roboassets import ggg

                filename = f"{i:03d}.ggg"
                (path / filename).write_bytes(ggg.recipe(reference=decision.reference))
                rows[-1]["proposal"] = filename
                rows[-1]["control_source"] = "template"
                rows[-1]["controls"] = describe_controls(ggg.loads((path / filename).read_bytes()))
        (path / "instances.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        return rows

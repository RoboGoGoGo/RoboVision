"""Optional indoor depth. The learned metric scale remains an estimate."""

import numpy as np

from .image import _read
from .recognition import model_args

MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
REVISION = "8078d68a9c75a972131914f6afd0c1723be0da7f"


class IndoorDepth:
    backend = "indoor"

    def __init__(self, *, device="cpu", model_dir=None):
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError as exc:
            raise ImportError("Install robovision[vision] for monocular depth") from exc
        name, args = model_args(model_dir, MODEL, REVISION)
        self.processor = AutoImageProcessor.from_pretrained(name, use_fast=False, **args)
        self.model = AutoModelForDepthEstimation.from_pretrained(name, **args).eval().to(device)
        if getattr(self.model.config, "depth_estimation_type", None) != "metric":
            raise ValueError("Expected the metric indoor depth model")
        self.device = device

    def __call__(self, image):
        import torch

        rgb = _read(image).convert("RGB")
        if max(rgb.size) > 4 * min(rgb.size):
            raise ValueError("Use an ordinary perspective frame rather than a panorama")
        with torch.inference_mode():
            batch = self.processor(images=rgb, return_tensors="pt").to(self.device)
            output = self.model(**batch).predicted_depth[:, None]
            depth = (
                torch.nn.functional.interpolate(
                    output, size=rgb.size[::-1], mode="bilinear", align_corners=False
                )[0, 0]
                .cpu()
                .numpy()
            )
        if not np.isfinite(depth).all() or depth.min() <= 0:
            raise ValueError("Depth estimation returned invalid values")
        return depth


def depth_model(name=None, *, device="cpu", model_dir=None):
    if name in (None, "indoor"):
        return IndoorDepth(device=device, model_dir=model_dir)
    if name == "da3":
        from .metric import MetricDepth

        return MetricDepth(device=device, model_dir=model_dir)
    raise ValueError("Choose indoor or da3 for depth estimation")


def estimate_depth(model, image, intrinsics):
    if getattr(model, "backend", None) == "da3":
        return model(image, intrinsics=intrinsics)
    return model(image)

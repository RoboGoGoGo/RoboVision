"""Frozen RGB feature extraction and metric-depth control for real scans."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .scans import H, S, W, validate

GRID = (H // S, W // S)


def encoder(path, device):
    from transformers import AutoModelForDepthEstimation

    net = AutoModelForDepthEstimation.from_pretrained(path, local_files_only=True)
    if (
        net.config.depth_estimation_type != "metric"
        or net.config.patch_size != 14
        or net.config.backbone_config.hidden_size != 768
    ):
        raise ValueError("Expected the indoor metric Depth Anything V2 Base checkpoint")
    return net.eval().requires_grad_(False).to(device)


@torch.no_grad()
def encode(net, rgb):
    """RGB alone enters the frozen encoder. Preserve the unadapted depth for comparison."""
    x = F.interpolate(
        rgb.permute(0, 3, 1, 2).float() / 255, (336, 448), mode="bicubic", align_corners=False
    )
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    layers = net.backbone((x - mean) / std).feature_maps
    features = layers[-1][:, 1:].transpose(1, 2).reshape(len(x), 768, 24, 32)
    pyramid = net.neck(layers, 24, 32)
    depth = net.head(pyramid, 24, 32)
    depth = F.interpolate(depth[:, None], (H, W), mode="bilinear", align_corners=False).clamp(
        0.1, 12
    )
    return features, depth


def fingerprint(path):
    digest = hashlib.sha256()
    for name in ("config.json", "model.safetensors"):
        with (path / name).open("rb") as f:
            for block in iter(lambda: f.read(1024**2), b""):
                digest.update(block)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("backbone", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    rows = json.loads((args.dataset / "index.json").read_text())
    validate(rows)
    net = encoder(args.backbone, args.device)
    args.cache.mkdir(parents=True, exist_ok=False)
    for i, row in enumerate(rows):
        with np.load(args.dataset / (row["video"] + ".npz")) as data:
            images = torch.from_numpy(data["rgb"])
            frames = data["source"].tolist()
        results = [encode(net, batch.to(args.device)) for batch in images.split(args.batch)]
        features, depth = (torch.cat(v).cpu().half() for v in zip(*results, strict=True))
        torch.save(
            {"features": features, "depth": depth, "frames": frames},
            args.cache / (row["video"] + ".pt"),
        )
        print(i + 1, row["video"], "median", round(depth.float().median().item(), 2), flush=True)
    (args.cache / "index.json").write_text(
        json.dumps({"encoder": fingerprint(args.backbone), "scans": rows})
    )


if __name__ == "__main__":
    main()

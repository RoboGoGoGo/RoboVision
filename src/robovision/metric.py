"""Optional single-image Depth Anything 3 Metric Large inference.

The pinned safetensors file contains a DINOv2 ViT-L/14 encoder and a DPT
decoder. This inference path only computes indoor depth, without a model
server, remote Python modules, camera pose prediction or 3D rendering.
"""

import hashlib
from pathlib import Path

import numpy as np

from .camera import estimate_intrinsics
from .image import _read

MODEL = "depth-anything/DA3METRIC-LARGE"
REVISION = "4010e39f3634a45bc60553321fb49fb760bd594e"
DIGEST = "bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776"


def _weights(directory, model=MODEL, revision=REVISION, digest=DIGEST):
    if directory is None:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(model, "model.safetensors", revision=revision))
    else:
        path = Path(directory) / "model.safetensors"
    check = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            check.update(block)
    if check.hexdigest() != digest:
        raise ValueError(f"Expected the pinned {model} model.safetensors")
    return path


def _resize(rgb):
    import cv2

    h, w = rgb.shape[:2]
    if max(w, h) > 4 * min(w, h):
        raise ValueError("Use an ordinary perspective frame rather than a panorama")
    # Keep the longest side at 504, then align the short side to the patch grid.
    ratio = 504 / max(w, h)
    size = (round(w * ratio), round(h * ratio))
    data = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if ratio <= 1 else cv2.INTER_CUBIC)
    target = tuple((x + 7) // 14 * 14 for x in size)
    if target != size:
        enlarging = any(x > y for x, y in zip(target, size, strict=True))
        data = cv2.resize(
            data, target, interpolation=cv2.INTER_CUBIC if enlarging else cv2.INTER_AREA
        )
    return data


def _scale(shape, source_shape, intrinsics):
    """Convert canonical depth using focal lengths in network pixels."""
    h, w = shape
    height, width = source_shape
    fx, fy = intrinsics[:2]
    if not (0 < fx < np.inf and 0 < fy < np.inf):
        raise ValueError("Positive finite focal lengths required")
    return (fx * w / width + fy * h / height) / 600


def _tokens(x, weights):
    """DINOv2 patch embedding and position interpolation shared by DA3 encoders."""
    import torch
    import torch.nn.functional as F

    patches = F.conv2d(
        x, weights["patch_embed.proj.weight"], weights["patch_embed.proj.bias"], stride=14
    )
    h, w = patches.shape[-2:]
    positions = weights["pos_embed"]
    grid = positions[:, 1:].transpose(1, 2).reshape(1, -1, 37, 37)
    grid = F.interpolate(
        grid, scale_factor=((h + 0.1) / 37, (w + 0.1) / 37), mode="bicubic", align_corners=False
    )
    spatial = patches.flatten(2).transpose(1, 2) + grid.flatten(2).transpose(1, 2)
    cls = (weights["cls_token"] + positions[:, :1]).expand(x.shape[0], -1, -1)
    return torch.cat((cls, spatial), dim=1), h, w


def _encode(x, weights):
    import torch.nn.functional as F

    def project(x, key):
        return F.linear(x, weights[key + ".weight"], weights[key + ".bias"])

    def norm(x, key, eps=1e-6):
        return F.layer_norm(x, (1024,), weights[key + ".weight"], weights[key + ".bias"], eps)

    tokens, h, w = _tokens(x, weights)
    levels = []
    for i in range(24):
        prefix = f"blocks.{i}."
        qkv = project(norm(tokens, prefix + "norm1"), prefix + "attn.qkv")
        q, k, v = qkv.reshape(1, 1 + h * w, 3, 16, 64).permute(2, 0, 3, 1, 4).unbind()
        context = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(tokens)
        tokens = tokens + weights[prefix + "ls1.gamma"] * project(context, prefix + "attn.proj")
        hidden = F.gelu(project(norm(tokens, prefix + "norm2"), prefix + "mlp.fc1"))
        tokens = tokens + weights[prefix + "ls2.gamma"] * project(hidden, prefix + "mlp.fc2")
        if i in (4, 11, 17, 23):
            level = norm(tokens, "norm", 1e-5)[:, 1:].transpose(1, 2).reshape(1, 1024, h, w)
            levels.append(level.contiguous().float())
    return levels


def _decode(levels, weights, size):
    import torch.nn.functional as F

    def conv(x, key, stride=1):
        w = weights[key + ".weight"]
        return F.conv2d(x, w, weights.get(key + ".bias"), stride=stride, padding=w.shape[-1] // 2)

    def residual(x, key):
        first = conv(F.relu(x), key + ".conv1")
        return x + conv(F.relu(first), key + ".conv2")

    maps = []
    for i, features in enumerate(levels):
        branch = conv(features, f"projects.{i}")
        resize = f"resize_layers.{i}"
        if i < 2:
            branch = F.conv_transpose2d(
                branch, weights[resize + ".weight"], weights[resize + ".bias"], stride=4 >> i
            )
        elif i == 3:
            branch = conv(branch, resize, stride=2)
        maps.append(conv(branch, f"scratch.layer{i + 1}_rn"))
    current = maps[-1]
    for i in reversed(range(4)):
        key = f"scratch.refinenet{i + 1}."
        if i < 3:
            current = current + residual(maps[i], key + "resConfUnit1")
        current = residual(current, key + "resConfUnit2")
        next_size = maps[i - 1].shape[-2:] if i else tuple(2 * s for s in current.shape[-2:])
        current = conv(
            F.interpolate(current, size=next_size, mode="bilinear", align_corners=True),
            key + "out_conv",
        )
    x = conv(current, "scratch.output_conv1")
    x = F.interpolate(x, size=size, mode="bilinear", align_corners=True)

    def predict(branch):
        return conv(F.relu(conv(x, branch + ".0")), branch + ".2")[0, 0]

    depth = predict("scratch.output_conv2").exp()
    valid = predict("scratch.sky_output_conv2") < 0.3
    # Use the entire non-sky region for a deterministic far-depth estimate.
    if 10 < int(valid.sum()) < valid.numel() - 10:
        import torch

        depth[~valid] = torch.quantile(depth[valid], 0.99)
    return depth


class MetricDepth:
    """Estimate axial depth in metres. Pass camera intrinsics when available."""

    backend = "da3"

    def __init__(self, *, device="cpu", model_dir=None):
        try:
            import cv2
            import torch
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError("Install robovision[metric] for DA3 depth") from exc
        self.device = torch.device(device)
        self._cv = cv2
        params = load_file(str(_weights(model_dir)), device=str(device))
        self.encoder = {
            k.removeprefix("model.backbone.pretrained."): v
            for k, v in params.items()
            if k.startswith("model.backbone.pretrained.")
        }
        self.decoder = {
            k.removeprefix("model.head."): v
            for k, v in params.items()
            if k.startswith("model.head.")
        }

    def __call__(self, image, *, intrinsics=None):
        import torch

        frame = _read(image).convert("RGB")
        if intrinsics is None:
            intrinsics = estimate_intrinsics(frame)[0]
        rgb = _resize(np.asarray(frame))
        size = rgb.shape[:2]
        factor = _scale(size, frame.size[::-1], intrinsics)
        with torch.inference_mode():
            x = torch.as_tensor(rgb, device=self.device, dtype=torch.float32) / 255
            x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor([0.229, 0.224, 0.225])
            use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp
            ):
                levels = _encode(x.permute(2, 0, 1)[None], self.encoder)
            depth = _decode(levels, self.decoder, size).cpu().numpy() * factor
        if not np.isfinite(depth).all() or depth.min() <= 0:
            raise ValueError("Invalid DA3 depth estimate")
        return self._cv.resize(depth, frame.size, interpolation=self._cv.INTER_LINEAR)

"""Image-only camera registration using the camera head of DA3 Base or Small.

Specialized PyTorch inference for the published safetensors checkpoints.
The depth head, point renderer and model configuration code are not loaded.
"""

from itertools import islice

import numpy as np
from scipy.spatial.transform import Rotation

from .image import _read
from .metric import _resize, _tokens, _weights
from .registration import Frame, Registration

_MODELS = {
    "base": (
        "depth-anything/DA3-BASE",
        "f4a6c9b3c95e41c82048423d3493a81ec3fa810e",
        "e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5",
    ),
    "small": (
        "depth-anything/DA3-SMALL",
        "e08cab65ca0ec38e7826075418411ab90cab4da3",
        "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf",
    ),
}


def _reference(features):
    """Choose one representative view from the image tokens before cross-view attention."""
    import torch

    length = features.norm(dim=1)
    unit = features / length[:, None].clamp_min(1e-8)
    similarity = ((unit @ unit.T).float().sum(1) - 1) / (len(features) - 1)
    stats = torch.stack([length, similarity, unit.var(1)], dim=1)
    low = stats.amin(0)
    score = (stats - low) / (stats.amax(0) - low + 1e-8)
    return (score - 0.5).abs().sum(1).argmin()


def _angles(h, w, global_view, device, dtype):
    """2D rotary positions. All patches share one position during cross-view attention."""
    import torch

    y, x = torch.meshgrid(
        torch.arange(1, h + 1, device=device), torch.arange(1, w + 1, device=device), indexing="ij"
    )
    xy = torch.stack([y.flatten(), x.flatten()], dim=1)
    if global_view:
        xy = torch.ones_like(xy)
    xy = torch.cat((xy.new_zeros(1, 2), xy))
    freq = (100.0 ** (torch.arange(16, device=device) / 16)).reciprocal()
    phase = torch.einsum("pa,d->pad", xy.float(), freq).to(dtype).unsqueeze(-2)
    return phase.cos(), phase.sin()


def _rotate(x, angles):
    """Apply two independent rotary embeddings to the vertical and horizontal halves."""
    import torch

    cos, sin = angles
    pair = x.unflatten(-1, (2, 2, 16))
    a, b = pair.unbind(-2)

    return (pair * cos + torch.stack((-b, a), dim=-2) * sin).flatten(-3)


def _encode_motion(x, weights):
    import torch
    import torch.nn.functional as F

    def project(x, key):
        return F.linear(x, weights[key + ".weight"], weights[key + ".bias"])

    def norm(x, key, eps=1e-6):
        return F.layer_norm(
            x, (x.shape[-1],), weights[key + ".weight"], weights[key + ".bias"], eps
        )

    features, h, w = _tokens(x, weights)
    n, length, dim = features.shape
    angles = None
    for i in range(12):
        if i == 3:
            reference = _reference(features[:, 0])
            # Put the anchor first during attention, then restore input order after the encoder.
            order = torch.arange(n, device=x.device)
            order = torch.where(order == reference, -1, order).argsort()
            features = features[order]
        if i == 4:
            features[:, 0] = weights["camera_token"][0, 1]
            features[0, 0] = weights["camera_token"][0, 0]
        block = f"blocks.{i}."
        joint = i >= 4 and i % 2
        qkv = project(norm(features, block + "norm1"), block + "attn.qkv")
        q, k, v = qkv.view(n, length, 3, dim // 64, 64).permute(2, 0, 3, 1, 4).unbind()
        if i >= 4:
            q = norm(q, block + "attn.q_norm", 1e-5)
            k = norm(k, block + "attn.k_norm", 1e-5)
            if angles is None:
                angles = tuple(_angles(h, w, mode, q.device, q.dtype) for mode in (False, True))
            q, k = _rotate(q, angles[joint]), _rotate(k, angles[joint])
        if joint:
            q, k, v = (t.transpose(0, 1).flatten(1, 2)[None] for t in (q, k, v))
        attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, length, dim)
        features = features + weights[block + "ls1.gamma"] * project(attended, block + "attn.proj")
        hidden = F.gelu(project(norm(features, block + "norm2"), block + "mlp.fc1"))
        features = features + weights[block + "ls2.gamma"] * project(hidden, block + "mlp.fc2")
        if i == 10:
            local = features[:, 0]
    return torch.cat((local, features[:, 0]), dim=1)[order.argsort()]


def _decode_motion(features, weights):
    import torch
    import torch.nn.functional as F

    def linear(x, key):
        return F.linear(x, weights[key + ".weight"], weights[key + ".bias"])

    x = F.relu(linear(features.float(), "backbone.0"))
    x = F.relu(linear(x, "backbone.2"))
    return torch.cat(
        (linear(x, "fc_t"), linear(x, "fc_qvec"), F.relu(linear(x, "fc_fov.0"))), dim=1
    )


def _cameras(values, shape, baseline=None):
    """Convert camera centers, XYZW rotations and vertical/horizontal fields of view."""
    values = np.asarray(values, dtype=float)
    if (
        values.ndim != 2
        or values.shape[1] != 9
        or len(values) < 3
        or not np.isfinite(values).all()
        or np.any((values[:, 7:] <= 0) | (values[:, 7:] >= np.pi))
    ):
        raise ValueError("Invalid camera prediction")
    if baseline is not None and not 0 < baseline < np.inf:
        raise ValueError("Supply a positive baseline in metres")
    h, w = shape
    centers = values[:, :3]
    orientations = Rotation.from_quat(values[:, 3:7]).as_matrix()
    rotations = orientations.transpose(0, 2, 1)
    poses = np.tile(np.eye(4), (len(centers), 1, 1))
    poses[:, :3, :3] = rotations @ orientations[0]
    shifts = centers[0] - centers
    spacing = np.linalg.norm(shifts, axis=1)
    if spacing.max() < 1e-6 or (baseline is not None and spacing[1] < 1e-6):
        raise ValueError("Insufficient predicted camera motion")
    if baseline is not None:
        shifts *= baseline / spacing[1]
    poses[:, :3, 3] = np.einsum("nij,nj->ni", rotations, shifts)
    poses[0] = np.eye(4)
    focal = np.array([w, h]) / (2 * np.tan(values[:, [8, 7]] / 2))
    k = np.column_stack((focal, np.tile([w / 2, h / 2], (len(values), 1))))
    return poses, k


class CameraMotion:
    """Predict relative pinhole cameras from overlapping RGB observations of a static scene.

    Supply the measured distance between the first two camera centers in metres to
    obtain a metric baseline. Without a reference the reconstruction has arbitrary scale.
    """

    def __init__(self, *, model="base", device="cpu", model_dir=None):
        if model not in _MODELS:
            raise ValueError("Choose base or small for camera motion")
        try:
            import torch
            from safetensors import safe_open
        except ImportError as exc:
            raise ImportError("Install robovision[metric] for camera motion") from exc
        self.model = model
        self.device = torch.device(device)
        self.encoder, self.decoder = {}, {}
        path = _weights(model_dir, *_MODELS[model])
        with safe_open(str(path), framework="pt", device=str(self.device)) as file:
            for key in file.keys():
                for prefix, target in (
                    ("model.backbone.pretrained.", self.encoder),
                    ("model.cam_dec.", self.decoder),
                ):
                    if key.startswith(prefix):
                        target[key.removeprefix(prefix)] = file.get_tensor(key)

    def __call__(self, images, *, baseline=None):
        """Return RGB Frames with estimated intrinsics and first-camera-relative poses."""
        import torch

        if baseline is not None and not 0 < baseline < np.inf:
            raise ValueError("Supply a positive baseline in metres")
        frames = tuple(np.asarray(_read(image).convert("RGB")) for image in islice(images, 33))
        if not 3 <= len(frames) <= 32 or any(a.shape != frames[0].shape for a in frames):
            raise ValueError("Use 3 to 32 equally sized RGB views")
        batch = np.stack([_resize(rgb) for rgb in frames])
        with torch.inference_mode():
            # Normalize on CPU before mixed precision. Small differences at patch
            # boundaries can change which image becomes the reference.
            x = torch.as_tensor(batch, dtype=torch.float32) / 255
            x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor([0.229, 0.224, 0.225])
            use_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp
            ):
                features = _encode_motion(
                    x.permute(0, 3, 1, 2).contiguous().to(self.device), self.encoder
                )
            data = _decode_motion(features, self.decoder).cpu().numpy()
        poses, k = _cameras(data, frames[0].shape[:2], baseline)
        views = tuple(
            Frame(image, tuple(intrinsics)) for image, intrinsics in zip(frames, k, strict=True)
        )
        detail = {"method": "da3", "model": self.model, "intrinsics": "estimated"}
        alignment = Registration(
            tuple(poses), (detail,), "baseline" if baseline is not None else "arbitrary"
        )
        return views, alignment

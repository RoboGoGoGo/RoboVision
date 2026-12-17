"""Optional learned occupancy inside an uncertain multi-view visual hull."""

from functools import lru_cache
from pathlib import Path

import numpy as np


def network(channels=1):
    import torch
    from torch import nn

    def layer(a, b):
        return nn.Sequential(nn.Conv3d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU())

    class Completion(nn.Module):
        def __init__(self):
            super().__init__()
            self.local = layer(channels, 8)
            self.half_grid = nn.Sequential(nn.AvgPool3d(2), layer(8, 12))
            self.context = nn.Sequential(
                nn.AvgPool3d(2), layer(12, 24), layer(24, 24), layer(24, 16)
            )
            self.decode = layer(28, 12)
            self.out = nn.Sequential(layer(20, 8), nn.Conv3d(8, 1, 1))

        def forward(self, x):
            a = self.local(x)
            b = self.half_grid(a)
            c = self.context(b)
            mid = self.decode(torch.cat((b, nn.functional.interpolate(c, scale_factor=2)), 1))
            return self.out(torch.cat((a, nn.functional.interpolate(mid, scale_factor=2)), 1))

    return Completion()


def normalize(x):
    """Resample a batch of binary volumes to tightly bounded 32³ inputs."""
    import torch
    import torch.nn.functional as F

    lo, hi = [], []
    for axis in range(3):
        line = x.amax(tuple(i + 2 for i in range(3) if i != axis))[:, 0]
        lo.append(line.argmax(1))
        hi.append(line.shape[1] - line.flip(1).argmax(1))
    low, high = torch.stack(lo, 1), torch.stack(hi, 1)
    shape = x.new_tensor(x.shape[2:])
    center = (low + high) / shape - 1
    span = (high - low) / shape * (32 / 28)

    def grid(scale, offset, dims):
        theta = torch.cat((torch.diag_embed(scale.flip(1)), offset.flip(1)[:, :, None]), 2)
        return F.affine_grid(theta, dims, align_corners=False)

    forward = grid(span, center, (len(x), 1, 32, 32, 32))
    return F.grid_sample(x, forward, mode="nearest", align_corners=False), forward, (span, center)


@lru_cache(maxsize=2)
def _model(device, detailed=False):
    import torch

    with torch.random.fork_rng(devices=[]):
        model = network(2 if detailed else 1)
    with np.load(
        Path(__file__).with_name("data") / ("detailed.npz" if detailed else "completion.npz"),
        allow_pickle=False,
    ) as data:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in data.items()})
    return model.eval().to(device)


def complete(grid, protected, device, *, detailed=False):
    """Select plausible interior occupancy. Never add voxels outside the visual hull."""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError("Install PyTorch for learned shape completion") from exc
    if not grid.any():
        return grid
    with torch.inference_mode():
        x = torch.as_tensor(grid, dtype=torch.float32, device=device)[None, None]
        inputs, forward, (span, center) = normalize(x)
        if detailed:
            observations = torch.as_tensor(protected, dtype=torch.float32, device=device)[
                None, None
            ]
            seen = F.grid_sample(observations, forward, mode="nearest", align_corners=False)
            inputs = torch.cat((inputs, seen), dim=1)
        logits = _model(device, detailed)(inputs)
        theta = torch.cat(
            (torch.diag_embed(1 / span.flip(1)), (-center / span).flip(1)[:, :, None]), 2
        )
        coords = F.affine_grid(theta, x.shape, align_corners=False)
        refined = F.grid_sample(logits, coords, align_corners=False)[0, 0].cpu().numpy()
        # Without measured surfaces the learned prior can erase a narrow visual
        # hull. Keep at least two thirds of its occupancy for silhouette-only fits.
        threshold = 0.0 if protected.any() else min(0.0, float(np.quantile(refined[grid], 1 / 3)))
        return grid & ((refined >= threshold) | protected)

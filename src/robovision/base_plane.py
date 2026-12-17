"""Estimate a horizontal cut for an object known to sit on a flat surface."""

import numpy as np
from scipy import ndimage


def _heights(body, size, view):
    """Trace sampled foreground rays through horizontal slices of the visual hull."""
    step = max(1, round(max(view.mask.shape) / (2 * max(body.shape))))
    mask = view.mask[::step, ::step]
    y, x = np.nonzero(mask)
    inv = np.linalg.inv(view.projection[:, :3])
    spacing = size / body.shape
    origin = -(inv @ view.projection[:, 3]) / spacing
    rays = (np.column_stack([x * step, y * step, np.ones(len(x))]) @ inv.T) / spacing
    keep = np.abs(rays[:, 2]) > 1e-8
    directions = rays[keep]
    slope = directions[:, :2] / directions[:, 2:]
    layers = np.arange(body.shape[2])
    offsets = layers + 0.5 - origin[2]
    heights = np.full(len(slope), -1, dtype=np.int16)
    # Work in bounded chunks even for very close views at the highest resolution.
    for start in range(0, len(slope), 2048):
        chunk = slice(start, start + 2048)
        x_at = origin[0] + slope[chunk, 0:1] * offsets
        y_at = origin[1] + slope[chunk, 1:2] * offsets
        valid = directions[chunk, 2:] * offsets > 0
        valid &= (x_at >= 0) & (x_at < body.shape[0]) & (y_at >= 0) & (y_at < body.shape[1])
        ix = x_at.clip(0, body.shape[0] - 1).astype(np.int32)
        iy = y_at.clip(0, body.shape[1] - 1).astype(np.int32)
        filled = body[ix, iy, layers] & valid
        heights[chunk] = np.where(filled, layers, -1).max(axis=1)
    highest = np.full(mask.shape, -1, np.int16)
    highest[y[keep], x[keep]] = heights
    # Allow one cell of rasterization error. Only score pixels where the
    # original hull and the observed foreground already agree.
    return ndimage.maximum_filter(highest, size=3)[highest >= 0]


def _largest(grid):
    labels, n = ndimage.label(grid)
    if n < 2:
        return grid
    return labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])


def trim_base(grid, size, views):
    """Return the unchanged grid unless a broad base is consistent with all views."""

    def keep(reason):
        return grid, {"applied": False, "reason": reason}

    if any(v.depth is not None for v in views):
        return keep("depth_supplied")
    if len(views) < 4 or np.median([v.projection[2, 2] for v in views]) > -0.15:
        return keep("insufficient_overhead_views")
    body = _largest(grid)
    occupied = body.sum(axis=(0, 1))
    levels = np.flatnonzero(occupied)
    if len(levels) < 6:
        return keep("thin_object")
    resolution = max(grid.shape)
    upper = []
    for view in views:
        support = _heights(body, size, view)
        if len(support) < 25:
            return keep("insufficient_foreground")
        upper.append(support)
    # The cut must retain projected support in at least 99.5% of the
    # previously matched coarse cells in *each* training view.
    limits = [np.partition(s, int(0.005 * len(s)))[int(0.005 * len(s))] for s in upper]
    margin = max(1, round(resolution / 64))
    cut = int(min(limits)) - margin
    if cut - levels[0] < max(2, resolution * 0.035) or levels[-1] - cut < 3:
        return keep("no_clear_extension")
    if occupied[cut] < 0.1 * occupied.max():
        return keep("narrow_support")
    candidate = body.copy()
    candidate[:, :, :cut] = False
    if candidate.sum() < max(16, 2 * body.sum() / 3) or not np.array_equal(
        candidate, _largest(candidate)
    ):
        return keep("unsafe_cut")
    return candidate, {
        "applied": True,
        "reason": "horizontal_support",
        "trimmed_layers": int(cut - levels[0]),
        "removed_voxels": int(body.sum() - candidate.sum()),
        "max_support_loss": max(float(np.mean(s < cut)) for s in upper),
    }

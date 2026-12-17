"""Measure unlit GLB base color from a pinhole camera. Pixel centers are integers."""

import numpy as np


def _hit_pixels(xyz, faces, k, shape):
    """Return nearest triangle and perspective-correct barycentric weights per pixel."""
    h, w = shape
    z = xyz[:, 2]
    xy = xyz[:, :2] / np.maximum(z[:, None], 1e-8) * k[:2] + k[2:]
    if not np.isfinite(xy).all() or not np.isfinite(z).all():
        raise ValueError("Mesh must have finite coordinates")
    p = xy[faces]
    lim = [w - 1, h - 1]
    lo = np.ceil(p.min(1).clip(0, lim)).astype(int)
    hi = np.floor(p.max(1).clip(0, lim)).astype(int)
    delta = p[:, 1:] - p[:, :1]
    det = delta[:, 0, 0] * delta[:, 1, 1] - delta[:, 0, 1] * delta[:, 1, 0]
    use = (z[faces] > 1e-6).all(1) & (np.abs(det) > 1e-9) & (hi >= lo).all(1)
    weight = np.zeros((h * w, 3))
    who = np.full(h * w, -1, int)
    nearest = np.zeros(h * w)
    span = hi - lo + 1
    sizes = span.prod(1) * use
    ends = np.cumsum(sizes)
    start = 0
    # Split by pixel count. A near-camera triangle can cover the full frame.
    while start < len(faces):
        base = int(ends[start] - sizes[start])
        stop = max(start + 1, int(np.searchsorted(ends, base + 256000, side="right")))
        ids = np.repeat(np.arange(start, stop), sizes[start:stop])
        start = stop
        offsets = np.arange(base, base + len(ids)) - ends[ids] + sizes[ids]
        y, x = np.divmod(offsets, span[ids, 0])
        x += lo[ids, 0]
        y += lo[ids, 1]
        u = x - p[ids, 0, 0]
        v = y - p[ids, 0, 1]
        b = (u * delta[ids, 1, 1] - v * delta[ids, 1, 0]) / det[ids]
        c = (v * delta[ids, 0, 0] - u * delta[ids, 0, 1]) / det[ids]
        take = (b >= -1e-8) & (c >= -1e-8) & (b + c <= 1 + 1e-8)
        i = ids[take]
        pixel = y[take] * w + x[take]
        q = np.stack([1 - b[take] - c[take], b[take], c[take]], 1) / z[faces[i]]
        # Interpolate reciprocal axial depth before dividing the UV weights.
        reciprocal = q.sum(1)
        np.maximum.at(nearest, pixel, reciprocal)
        visible = nearest[pixel] == reciprocal
        where = pixel[visible]
        who[where] = i[visible]
        weight[where] = q[visible] / reciprocal[visible, None]
    return who.reshape(shape), weight.reshape(h, w, 3)


def project_base_color(mesh, pose, k, shape):
    """Project the unlit, single-atlas base color of an exported scan.

    Uses both face orientations, integer pixel centers and bilinear sampling.
    Fully or partially behind-camera triangles are excluded. The calibrated
    evaluation uses small frames with the entire object in front of the lens.
    """
    from .registration import _cv

    cv = _cv()
    if len(shape) != 2 or min(shape) < 1 or max(shape) > 2048:
        raise ValueError("Expected an image shape up to 2048 by 2048 pixels")
    pose = np.asarray(pose, float)
    k = np.asarray(k, float)
    if (
        pose.shape != (4, 4)
        or k.shape != (4,)
        or not np.isfinite(pose).all()
        or not np.isfinite(k).all()
        or min(k[:2]) <= 0
    ):
        raise ValueError("Expected a camera pose and pinhole calibration")
    atlas = getattr(getattr(mesh.visual, "material", None), "baseColorTexture", None)
    uv = getattr(mesh.visual, "uv", None)
    if (
        atlas is None
        or uv is None
        or uv.shape != (len(mesh.vertices), 2)
        or not np.isfinite(uv).all()
    ):
        raise ValueError("Expected an exported GLB with UVs and a base color texture")
    xyz = mesh.vertices @ pose[:3, :3].T + pose[:3, 3]
    faces, weight = _hit_pixels(xyz, np.asarray(mesh.faces), k, shape)
    mask = faces >= 0
    src = np.asarray(atlas.convert("RGB"))
    tex = np.zeros((*shape, 2), np.float32)
    tex[mask] = np.einsum("ij,ijk->ik", weight[mask], uv[mesh.faces[faces[mask]]])
    tex[:, :, 1] = 1 - tex[:, :, 1]
    tex *= src.shape[1::-1]
    pred = cv.remap(src, tex - 0.5, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    pred[~mask] = 0
    return pred, mask

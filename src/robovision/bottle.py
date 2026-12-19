"""Compare masked views with upright turned products in the local RoboAssets library."""

import re
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import roboassets as ra
from PIL import Image
from scipy import ndimage

from .image import Subject, isolate

FAMILIES = ("bottles", "flasks", "jars", "tins")
_BINS = 64
_ELEVATIONS = np.deg2rad(np.arange(0, 66, 8))


def _color(rgb):
    """Separate chromaticity from intensity so moderate changes in exposure cost less."""
    rgb = np.asarray(rgb, np.float32) / 255
    mean = rgb.mean(-1, keepdims=True)
    return np.concatenate(((rgb - mean) / (0.2 + mean), mean), axis=-1)


def _resample(values, valid):
    ids = np.flatnonzero(valid)
    return np.interp(np.arange(len(values)), ids, values[ids])


@dataclass(frozen=True)
class Profile:
    width: np.ndarray
    rgb: np.ndarray
    fill: float


def _observed(subject, up):
    y, x = np.nonzero(subject.mask)
    if len(y) < 160:
        raise ValueError("Need a larger mask to compare product shapes")
    stride = max(1, len(y) // 30000)
    y, x = y[::stride], x[::stride]
    xy = np.stack([x, y], axis=1)
    z = xy @ up
    lateral = xy @ [-up[1], up[0]]
    lo, hi = np.percentile(z, [0.1, 99.9])
    height = hi - lo + 1
    if height < 20:
        raise ValueError("The object is too small to resolve")
    index = np.clip(((hi - z + 0.5) * _BINS / height).astype(int), 0, _BINS - 1)
    left = np.full(_BINS, np.inf)
    right = np.full(_BINS, -np.inf)
    np.minimum.at(left, index, lateral)
    np.maximum.at(right, index, lateral)
    valid = right >= left
    if valid.sum() < _BINS * 0.35:
        raise ValueError("Insufficient foreground for a profile")
    width = _resample(right - left + 1, valid)
    middle = np.median(((right[valid] + left[valid]) / 2))
    # Include asymmetric protrusions and holes in the silhouette penalty.
    inside = abs(lateral - middle) <= width[index] * 0.5
    fill = np.clip(inside.sum() * stride / (width.mean() * height), 0, 1)
    order = np.argsort(index)
    colors = subject.rgb[y, x]
    central = abs(lateral - middle) <= width[index] * 0.32
    rgb = np.zeros((_BINS, 3))
    for row, ids in enumerate(np.split(order, np.searchsorted(index[order], np.arange(1, _BINS)))):
        if not len(ids):
            continue
        center = ids[central[ids]]
        rgb[row] = np.median(colors[center if len(center) else ids], axis=0)
    rgb = np.stack([_resample(c, valid) for c in rgb.T], axis=1)
    return Profile(ndimage.median_filter(width, 3) / height, rgb, float(fill))


def _profiles(subject):
    y, x = np.nonzero(subject.mask)
    if len(y) < 160:
        raise ValueError("Need a larger mask to compare product shapes")
    _, axes = np.linalg.eigh(np.cov(np.stack([x, y])))
    # Try both axes because a low tin can be wider than it is tall.
    for axis in axes.T:
        if axis[1] > 0:
            axis = -axis
        if np.ptp(x * axis[0] + y * axis[1]) < 20:
            continue
        profile = _observed(subject, axis)
        yield profile
        yield Profile(profile.width[::-1], profile.rgb[::-1], profile.fill)


def turned_parts(asset):
    """Exclude small lid fittings from the radial approximation, keeping them in the mesh."""
    for p in asset.parts:
        if not p.visible:
            continue
        if len(p.size) == 2 and np.allclose(p.center[:2], 0, atol=1e-6):
            yield p
        elif p.name not in {"tab", "tongue", "slide", "slot", "hinge"}:
            raise ValueError("Only centered revolved products are supported")


def _rings(asset, count=192):
    """Sample the outermost actual product part at each height including cap and label."""
    lo, hi = asset.bounds
    height = hi[2] - lo[2]
    z = lo[2] + (np.arange(count) + 0.5) * height / count
    radii = np.zeros_like(z)
    colors = np.zeros((len(z), 3))
    for p in turned_parts(asset):
        local = z - p.center[2]
        r, h = p.size
        if p.profile:
            # Rolled rims double back on themselves. At each height take
            # the outermost intersection, not the inner wall of the recess.
            extent = np.zeros_like(local)
            for (r0, z0), (r1, z1) in pairwise(p.profile):
                if z0 == z1:
                    continue
                t = (local - z0) / (z1 - z0)
                hit = (t >= 0) & (t <= 1)
                extent[hit] = np.maximum(extent[hit], r0 + t[hit] * (r1 - r0))
        else:
            extent = np.where(abs(local) <= h / 2, r, 0.0)
        take = extent > radii
        colors[take] = p.finish.rgb
        radii[take] = extent[take]
    return z / height - lo[2] / height - 0.5, radii / height, colors


def _render(asset):
    """Project a half revolution from several elevations, including the top disk."""
    z, r, colors = _rings(asset)
    # Everything is relative to object height. Only a separate metric
    # measurement can establish absolute scale from an ordinary photo.
    theta = np.linspace(0, np.pi, 33)
    x = (r[:, None] * np.sin(theta)).ravel()
    y = (r[:, None] * np.cos(theta)).ravel()
    h = np.repeat(z, len(theta))
    distance = 2.55 * max(1, 2 * max(r))
    widths = []
    rgb = []
    for e in _ELEVATIONS:
        c, s = np.cos(e), np.sin(e)
        depth = distance + y * c - h * s
        v = (-h * c - y * s) / depth
        u = x / depth
        height = np.ptp(v)
        idx = np.clip(((v - v.min()) * _BINS / height).astype(int), 0, _BINS - 1)
        width = np.zeros(_BINS)
        np.maximum.at(width, idx, u * 2 / height)
        widths.append(_resample(width, width > 0))
        # Closest fragment within the central strip of the projected product.
        front = np.full(_BINS, np.inf)
        weight = np.where(u <= width[idx] * height * 0.25, depth, depth + 1)
        np.minimum.at(front, idx, weight)
        ids = np.flatnonzero(front[idx] == weight)
        pixels = np.zeros((_BINS, 3))
        pixels[idx[ids]] = colors[ids // len(theta)]
        rgb.append(np.stack([_resample(a, np.isfinite(front)) for a in pixels.T], axis=1))
    return np.array(widths), np.array(rgb)


@lru_cache(maxsize=4)
def _index(families):
    names = []
    widths = []
    rgb = []
    sizes = []
    for family in families:
        for entry in ra.search(family=family, motion="free"):
            asset = ra.load(entry.name)
            try:
                width, color = _render(asset)
            except ValueError:
                continue
            names.append(entry.name)
            widths.append(width)
            rgb.append(color)
            sizes.append(np.ptp(asset.bounds, axis=0)[[0, 2]])
    if not names:
        raise ValueError("No turned products in the selected families")
    return tuple(names), np.array(widths), _color(rgb), np.array(sizes)


def _similarity(profile, widths, colors):
    w = profile.width
    shape = np.minimum(w, widths).sum(-1) / np.maximum(w, widths).sum(-1)
    shape *= profile.fill
    diff = colors - _color(profile.rgb)
    chroma = np.linalg.norm(diff[:, :, :, :3], axis=-1)
    brightness = abs(diff[:, :, :, 3])
    color = np.exp(-1.6 * chroma - 1.2 * brightness).mean(-1)
    return shape, color


def _words(s):
    return set(re.findall("[a-z]+", s.lower())) - {"tin", "can", "jar", "bottle", "flask", "mm"}


def rank_products(images, *, family=None, diameter=None, height=None, label=None, limit=5):
    """Rank native bottle, flask, tin and jar IDs. Scores measure compatibility."""
    if family is not None and family not in FAMILIES:
        raise ValueError(f"Choose a family from {FAMILIES}")
    if type(limit) is not int or limit < 1:
        raise ValueError("Use a positive limit")
    if any(x is not None and not 0 < x < np.inf for x in (height, diameter)):
        raise ValueError("Use positive finite measurements in metres")
    if isinstance(images, (str, Path, Subject, Image.Image, np.ndarray)):
        images = (images,)
    names, widths, colors, sizes = _index((family,) if family else FAMILIES)
    frames = []
    for image in images:
        subject = image if isinstance(image, Subject) else isolate(image)
        pairs = [_similarity(profile, widths, colors) for profile in _profiles(subject)]
        if not pairs:
            raise ValueError("The object is too small to resolve")
        shape, color = np.array(pairs).transpose(1, 2, 0, 3).reshape(2, len(names), -1)
        score = 0.73 * shape + 0.27 * color
        best = np.arange(len(names)), score.argmax(1)
        frames.append(np.stack([shape[best], color[best], score[best]]))
    if not frames:
        raise ValueError("Supply one or more masked views")
    # Front views constrain aspect ratio better than steep views. Penalize
    # designs which fit the median view but miss the broadside silhouette.
    shape, color, score = np.median(frames, axis=0)
    if len(frames) >= 4:
        score = 0.7 * score + 0.3 * np.percentile(np.asarray(frames)[:, 2], 15, axis=0)
    measure = np.zeros(len(names))
    for col, value in enumerate((diameter, height)):
        if value is not None:
            measure = np.maximum(measure, abs(np.log(value / sizes[:, col])))
    score -= 0.42 * np.minimum(measure, 1.0)
    terms = _words(label or "")
    if terms:
        score += 0.115 * np.array([len(terms & _words(name)) / len(terms) for name in names])
    return [
        {
            "reference": names[i],
            "score": float(score[i]),
            "profile_iou": float(shape[i]),
            "color_agreement": float(color[i]),
            "native_diameter_m": float(sizes[i, 0]),
            "native_height_m": float(sizes[i, 1]),
            "dimension_error": float(np.expm1(measure[i])) if diameter or height else None,
        }
        for i in np.argsort(-score, kind="stable")[:limit]
    ]

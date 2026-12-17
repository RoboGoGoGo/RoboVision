"""Multi-view checks for duplicate scans, support footprints and stacks."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull

from .capture import SUPPORTS
from .spatial import box
from .validation import shared_volume


def _footprints(tracks):
    """One convex footprint per observed table, in image pixels."""
    hulls = {}
    for track in tracks:
        if track.label not in SUPPORTS:
            continue
        for i, item in track.observations.items():
            m = item.mask
            rows = np.nonzero(m.any(axis=1))[0]
            if len(rows) < 10:
                continue
            left = m[rows].argmax(axis=1)
            right = m.shape[1] - 1 - m[rows, ::-1].argmax(axis=1)
            if np.count_nonzero(right > left) < 5:
                continue
            points = np.column_stack((np.r_[left, right], np.tile(rows, 2)))
            hull = ConvexHull(points)
            if i not in hulls or hull.volume > hulls[i].volume:
                hulls[i] = hull
    return hulls


def _on_table(node, camera, registration, hulls):
    point = camera.basis.T @ (np.asarray(node.translation) - [0, 0, camera.height_m])
    distances = []
    radius = 0.5 * min(np.ptp(node.place.bounds, axis=0)[:2])
    fx, fy, cx, cy = camera.intrinsics
    for i in node.evidence["view_indices"]:
        if i not in hulls:
            continue
        p = registration.poses[i]
        x, y, z = p[:3, :3] @ point + p[:3, 3]
        if z > 0:
            equations = hulls[i].equations
            distances.append(
                np.max(equations @ [fx * x / z + cx, fy * y / z + cy, 1]) - radius * min(fx, fy) / z
            )
    return len(distances) < 3 or np.mean(np.array(distances) <= 0) >= 0.4


def _duplicate(left, right, tracks):
    a, b = tracks[left.name].observations, tracks[right.name].observations
    common = a.keys() & b.keys()
    if len(common) >= 2:
        # A small object may be entirely in front of a large one. Image
        # containment alone cannot identify physically separate scans.
        lo, hi = left.place.bounds
        other_lo, other_hi = right.place.bounds
        if np.any(np.minimum(hi, other_hi) - np.maximum(lo, other_lo) <= 0.001):
            return False
        overlap = []
        for i in common:
            x, y = a[i].mask, b[i].mask
            overlap.append(np.count_nonzero(x & y) / min(x.sum(), y.sum()))
        overlap = np.asarray(overlap)
        if np.mean(overlap > 0.80) >= 0.75:
            return True
        # A detector may alternate between a part (a tool battery, for
        # example) and a whole object. Require repeated containment and
        # occupied volume, even when their enclosing boxes coincide.
        return (
            np.count_nonzero(overlap >= 0.70) >= 3
            and np.median(overlap) >= 0.70
            and shared_volume(left.place, right.place) > 0.65
        )
    if common or left.label != right.label:
        return False
    # Reappearing object after a gap. Require close 3D agreement as well as label.
    lo, hi = left.place.bounds
    other_lo, other_hi = right.place.bounds
    overlap = np.prod(np.maximum(0, np.minimum(hi, other_hi) - np.maximum(lo, other_lo)))
    return overlap > 0.65 * max(np.prod(hi - lo), np.prod(other_hi - other_lo))


def _flat(z, mask, host):
    """Compare a small region with the plane fitted to its surrounding surface."""
    if z is None:
        return False
    h, w = mask.shape
    v, u = np.nonzero(mask)
    margin = max(5, round(0.025 * min(h, w)))
    region = np.s_[
        max(0, v.min() - margin) : v.max() + margin + 1,
        max(0, u.min() - margin) : u.max() + margin + 1,
    ]
    d = z[region]
    ok = np.isfinite(d) & (d > 0)
    inside = mask[region] & ok
    distance = distance_transform_edt(~mask[region])
    outside = host[region] & ok & (distance >= 2) & (distance <= margin)
    if inside.sum() < max(24, 0.6 * len(v)) or outside.sum() < 40:
        return False
    y, x = np.indices(d.shape)
    # Inverse depth is affine in image coordinates on a pinhole plane.
    features = np.stack((x, y, np.ones_like(x)), axis=-1)
    outer = features[outside]
    ref = d[outside]
    keep = ref > 0
    tol = max(0.0015, 0.003 * np.median(ref))
    for _ in range(3):
        fit, _, rank, _ = np.linalg.lstsq(outer[keep], 1 / ref[keep], rcond=None)
        if rank < 3:
            return False
        predicted = 1 / np.maximum(outer @ fit, 1e-8)
        residual = np.abs(predicted - ref)
        keep = residual < max(2 * tol, 2.5 * np.median(residual))
        if keep.sum() < 0.6 * len(keep):
            return False
    depth = 1 / np.maximum(features[inside] @ fit, 1e-8)
    if np.median(residual) > tol:
        return False
    error = np.abs(d[inside] - depth)
    return np.median(error) < tol and np.percentile(error, 80) < 2 * tol


def _unresolved(views, item, host):
    """Require repeated containment and no resolvable relief in sensor depth."""
    a, b = item.observations, host.observations
    common = a.keys() & b.keys()
    if len(common) < max(3, 0.7 * len(a)):
        return False
    eligible = []
    for i in common:
        small, large = a[i].mask, b[i].mask
        area = small.sum()
        if area < 0.10 * large.sum() and np.count_nonzero(small & large) > 0.45 * area:
            eligible.append(i)
    if len(eligible) < max(3, 0.55 * len(a)):
        return False
    matches = sum(_flat(views[i].frame.depth, a[i].mask, b[i].mask) for i in eligible)
    return matches >= max(3, 0.8 * len(eligible))


def distinct(nodes, tracks, rejected, *, measured_views=None):
    observations = {t.name: t for t in tracks}
    order = sorted(nodes, key=lambda n: -len(observations[n.name].observations))
    kept = []
    for n in order:
        match = next((p for p in kept if _duplicate(p, n, observations)), None)
        if match is not None:
            rejected[n.name] = "duplicate_of_" + match.name
            continue
        if measured_views is not None:
            host = next(
                (
                    p
                    for p in kept
                    if _unresolved(measured_views, observations[n.name], observations[p.name])
                ),
                None,
            )
            if host is not None:
                rejected[n.name] = "unresolved_relief_on_" + host.name
                continue
        kept.append(n)
    return [n for n in nodes if n.name not in rejected]


def seat(nodes, tracks, camera, registration, measured, rejected):
    hulls = _footprints(tracks)
    placed = {}
    for node in sorted(nodes, key=lambda n: n.translation[2]):
        base = node.translation[2]
        if measured and not _on_table(node, camera, registration, hulls):
            rejected[node.name] = "outside_table_footprint"
            continue
        options = [(abs(base), 0.0, "ground")]
        for parent in placed.values():
            bounds = box(parent.place)
            if bounds.contains_xy(node.translation) and abs(bounds.top - base) <= 0.025:
                options.append((abs(base - bounds.top), bounds.top, parent.name))
        distance, level, support = min(options)
        if measured and (distance > 0.06 or base < -0.025):
            rejected[node.name] = "outside_support_height"
            continue
        evidence = {**node.evidence, "tabletop_shift_m": level - base, "support_candidate": support}
        placed[node.name] = replace(
            node, translation=(*node.translation[:2], level), evidence=evidence
        )
    if not placed:
        raise ValueError("No objects near the tabletop")
    return [placed[n.name] for n in nodes if n.name in placed]

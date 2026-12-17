"""Multi-view checks for duplicate scans, support footprints and stacks."""

from dataclasses import replace

import numpy as np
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


def distinct(nodes, tracks, rejected):
    observations = {t.name: t for t in tracks}
    order = sorted(nodes, key=lambda n: -len(observations[n.name].observations))
    kept = []
    for n in order:
        match = next((p for p in kept if _duplicate(p, n, observations)), None)
        if match is None:
            kept.append(n)
        else:
            rejected[n.name] = "duplicate_of_" + match.name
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

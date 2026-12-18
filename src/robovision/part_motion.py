"""Separate moving patches using their complete displacement histories."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .part_hinge import hinge


@dataclass(frozen=True)
class PartMotion:
    kind: str
    mask: np.ndarray
    positions: np.ndarray
    axis: tuple
    residual_m: float
    coverage: float
    pivot: tuple | None = None

    @property
    def travel(self):
        return float(np.nanmax(self.positions))

    def events(self):
        """Stop transitions with hysteresis. Missing observations break continuity."""
        start = None
        for i, q in enumerate(self.positions / self.travel):
            if not np.isfinite(q):
                start = None
            elif q <= 0.15 or q >= 0.85:
                high = bool(q >= 0.85)
                if start is not None and high != start[1]:
                    yield {
                        "start_frame": start[0],
                        "end_frame": i,
                        "direction": "out" if high else "back",
                    }
                start = (i, high)


def _components(active, delta, peak, tolerance):
    """Link neighboring cells only when both follow the same stroke, including pauses."""
    ids = np.full(active.shape, -1, np.int32)
    ids[active] = np.arange(np.count_nonzero(active))
    if not active.any():
        return
    src, dst = [], []
    for ax in (0, 1):
        first, second = (slice(None, -1), slice(None)), (slice(1, None), slice(None))
        if ax:
            first, second = first[::-1], second[::-1]
        selected = active[first] & active[second]
        v, u = np.nonzero(selected)
        vv, uu = v + (ax == 0), u + (ax == 1)
        # Compare tracks in bounded chunks rather than materializing an N by N affinity.
        for i in range(0, len(u), 4096):
            f = slice(i, i + 4096)
            a, b = (v[f], u[f]), (vv[f], uu[f])
            limit = 2 * tolerance + 0.12 * np.maximum(peak[a], peak[b])
            diff = abs(delta[:, a[0], a[1]] - delta[:, b[0], b[1]])
            valid = np.isfinite(diff)
            count = valid.sum(axis=0)
            agree = ((diff > limit) & valid).sum(axis=0) <= 0.05 * count
            keep = (count >= max(3, 0.5 * len(delta))) & agree
            src.append(ids[a][keep])
            dst.append(ids[b][keep])
    if not src:
        return
    src, dst = np.concatenate(src), np.concatenate(dst)
    n = int(active.sum())
    graph = coo_matrix((np.ones(len(src), np.uint8), (src, dst)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    support = np.bincount(labels)
    for k in np.argsort(-support, kind="stable")[:64]:
        if support[k] < 20:
            break
        mask = np.zeros_like(active)
        mask[active] = labels == k
        rows, cols = np.nonzero(mask)
        if min(np.ptp(rows), np.ptp(cols)) >= 3:
            yield mask


def _profile(series, tolerance):
    """Median over observed cells. Do not use a small visible sliver as a stop."""
    valid = np.isfinite(series)
    enough = valid.sum(axis=1) >= 0.55 * series.shape[1]
    q = np.full(len(series), np.nan)
    q[enough] = np.nanmedian(series[enough], axis=1)
    if enough.mean() < 0.65 or not enough[0]:
        raise ValueError("insufficient_visibility")
    if np.nanmin(q) < -2 * tolerance:
        raise ValueError("crossed_initial_position")
    maximum = np.nanmax(q)
    if maximum < 4 * tolerance:
        raise ValueError("short_stroke")
    if np.count_nonzero(q >= maximum * 0.5) < 2:
        raise ValueError("isolated_change")
    # A moving object briefly passing a fixed face can look like a depth step.
    if not np.any((q > maximum * 0.15) & (q < maximum * 0.85)):
        raise ValueError("no_intermediate_motion")
    return q.clip(0), enough


def _translate(face, delta, mask, sign, tolerance):
    series = sign * delta[:, mask]
    q, enough = _profile(series, tolerance)
    error = abs(series[enough] - q[enough, None])
    inliers = error <= 2 * tolerance
    if np.nanmin(inliers.sum(axis=1) / np.isfinite(error).sum(axis=1)) < 0.72:
        raise ValueError("nonuniform_displacement")
    rms = float(np.sqrt(np.mean(error[inliers] ** 2)))
    return PartMotion(
        "slide" if sign > 0 else "push",
        mask,
        q,
        tuple(sign * face.outward),
        rms,
        float(inliers.mean()),
    )


def indistinguishable(left, right):
    """Movements with no observed contrast cannot establish independent actuation."""
    a = left.positions / left.travel
    b = right.positions / right.travel
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 5:
        return True
    return np.count_nonzero(abs(a[valid] - b[valid]) > 0.2) < 2


def _rejection(mask, reason):
    rows, cols = np.nonzero(mask)
    return {
        "reason": reason,
        "cells": int(len(rows)),
        "center_uv": [float(cols.mean()), float(rows.mean())],
    }


def independent(candidates, rejected):
    ambiguous = set()
    for i, j in combinations(range(len(candidates)), 2):
        if indistinguishable(candidates[i], candidates[j]):
            ambiguous.update([i, j])
    for i in sorted(ambiguous):
        rejected.append(_rejection(candidates[i].mask, "synchronized_motion"))
    return [c for i, c in enumerate(candidates) if i not in ambiguous]


def depth_motions(capture, *, tolerance=0.001):
    """Locate multiple strokes from a rest frame, retaining complete return cycles."""
    if not 0 < tolerance < np.inf:
        raise ValueError("Set a positive finite tolerance in metres")
    height = capture.heights
    delta = height - height[0]
    # Require support over at least two consecutive frames to reject depth spikes.
    peak = np.zeros(height.shape[1:], np.float32)
    for a, b in zip(delta[:-1], delta[1:], strict=True):
        np.fmax(peak, np.minimum(abs(a), abs(b)), out=peak)
    valid = np.isfinite(delta).sum(axis=0) >= max(4, len(delta) * 0.6)
    if np.count_nonzero(valid & (peak < 2 * tolerance)) < max(32, 0.03 * valid.sum()):
        raise ValueError("No stable housing around the moving parts")
    active = valid & (peak >= 3 * tolerance)
    candidates = []
    rejected = []
    for mask in _components(active, delta, peak, tolerance):
        values = delta[:, mask]
        sign = 1 if np.nanmax(values) >= -np.nanmin(values) else -1
        try:
            motion = _translate(capture.face, delta, mask, sign, tolerance)
        except ValueError as exc:
            tilt = hinge(capture, mask, tolerance) if sign > 0 else None
            if tilt is None:
                rejected.append(_rejection(mask, str(exc)))
                continue
            motion = PartMotion("hinge", *tilt)
        candidates.append(motion)
    return independent(candidates, rejected), rejected

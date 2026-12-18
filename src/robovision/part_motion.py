"""Separate moving patches using their complete displacement histories."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .part_hinge import hinge
from .part_stroke import components, short_strokes


@dataclass(frozen=True)
class PartMotion:
    kind: str
    mask: np.ndarray
    positions: np.ndarray
    axis: tuple
    residual_m: float
    coverage: float
    pivot: tuple | None = None
    estimator: str = "depth_translation"
    dial: dict | None = None
    outline_iou: float | None = None

    @property
    def travel(self):
        return float(np.nanmax(self.positions))

    def events(self):
        return transitions(self.positions, self.travel)


def transitions(positions, travel):
    """Stop transitions with hysteresis. Missing observations break continuity."""
    start = None
    for i, q in enumerate(np.asarray(positions, float) / travel):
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


def _depth_candidates(capture, tolerance):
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
    for mask in components(active, delta, peak, tolerance):
        values = delta[:, mask]
        sign = 1 if np.nanmax(values) >= -np.nanmin(values) else -1
        try:
            motion = _translate(capture.face, delta, mask, sign, tolerance)
        except ValueError as exc:
            tilt = hinge(capture, mask, tolerance) if sign > 0 else None
            if tilt is None:
                rejected.append(_rejection(mask, str(exc)))
                continue
            motion = PartMotion("hinge", *tilt, estimator="depth_planes")
        candidates.append(motion)
    reserved = np.zeros_like(valid)
    for motion in candidates:
        reserved |= motion.mask
    for mask, q, sign, rms, coverage in short_strokes(capture, delta, valid, reserved, tolerance):
        candidates.append(
            PartMotion(
                "slide" if sign > 0 else "push",
                mask,
                q,
                tuple(sign * capture.face.outward),
                rms,
                coverage,
                estimator="pooled_depth",
            )
        )
    return candidates, rejected


def depth_motions(capture, *, tolerance=0.001):
    """Return independent translations and hinges, without analyzing dial indices."""
    candidates, rejected = _depth_candidates(capture, tolerance)
    return independent(candidates, rejected), rejected


def _part_of_dial(candidate, dial):
    """An embossed index can look like an inward stroke as it rotates away."""
    if candidate.kind not in ("push", "slide") or candidate.mask.sum() > 0.3 * dial.mask.sum():
        return False
    if (candidate.mask & dial.mask).sum() < 0.9 * candidate.mask.sum():
        return False
    active = candidate.positions >= 0.5 * candidate.travel
    # Preserve conflicting evidence when the index has not turned. The
    # compiler cannot currently represent stacked rotation and translation.
    rest = (dial.positions < min(0.075, dial.travel * 0.05)) & np.isfinite(candidate.positions)
    return (
        rest.sum() >= 3
        and not (active & rest).any()
        and np.all(np.isfinite(dial.positions[active]))
    )


def face_motions(capture, *, tolerance):
    """Resolve alternative interpretations before deciding which parts are independent."""
    from .part_dial import dial_motions

    motions, rejected = _depth_candidates(capture, tolerance)
    dials = list(dial_motions(capture, tolerance=tolerance))
    candidates = []
    conflicts = set()
    for motion in motions:
        if any(_part_of_dial(motion, d) for d in dials):
            rejected.append(_rejection(motion.mask, "moving_dial_index"))
        elif stacked := [
            i
            for i, d in enumerate(dials)
            if (motion.mask & d.mask).sum() > 0.5 * min(motion.mask.sum(), d.mask.sum())
        ]:
            rejected.append(_rejection(motion.mask, "unsupported_compound_control"))
            conflicts.update(stacked)
        else:
            candidates.append(motion)
    for i, dial in enumerate(dials):
        if i in conflicts:
            rejected.append(_rejection(dial.mask, "unsupported_compound_control"))
        else:
            candidates.append(dial)
    return independent(candidates, rejected), rejected

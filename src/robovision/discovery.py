"""Find a persistent patch on one moving control in a fixed-camera opening clip."""

import numpy as np
from scipy.spatial import cKDTree

from .registration import _cv


def discover_control(images):
    """Discover an initial ROI using bounded memory, not a supplied handle location."""
    cv = _cv()
    previous = None
    count = 0
    for rgb in images:
        count += 1
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        if previous is None:
            origin = cv.goodFeaturesToTrack(gray, 1800, 0.002, 5)
            if origin is None or len(origin) < 12:
                raise ValueError("Need textured background and control")
            origin = origin[:, 0]
            current = origin.copy()
            path = np.zeros(len(origin))
            peak = np.zeros(len(origin))
            radius = max(11, min(40, round(min(gray.shape) * 0.039)))
        else:
            if previous.shape != gray.shape:
                raise ValueError("Frame size changed")
            nxt, ok, _ = cv.calcOpticalFlowPyrLK(previous, gray, current, None)
            back, valid, _ = cv.calcOpticalFlowPyrLK(gray, previous, nxt, None)
            keep = (ok & valid).ravel().astype(bool) & (
                np.linalg.norm(back - current, axis=1) < 1.5
            )
            if keep.sum() < 12:
                raise ValueError("Too few features survived the whole opening")
            step = np.linalg.norm(nxt - current, axis=1)
            path = (path + np.maximum(step - 0.25, 0))[keep]
            origin, current = origin[keep], nxt[keep]
            peak = np.maximum(peak[keep], np.linalg.norm(current - origin, axis=1))
        previous = gray
    if count < 5:
        raise ValueError("Need at least five frames")
    delta = current - origin
    length = np.linalg.norm(delta, axis=1)
    stationary = origin[peak < 2.5]
    if len(stationary) < 10 or cv.contourArea(cv.convexHull(stationary)) < gray.size * 0.10:
        raise ValueError("Need a fixed camera with a distributed stationary background")
    ids = np.flatnonzero(
        (length >= max(6, 0.025 * min(gray.shape)))
        & (path < 1.55 * length)
        & (peak < 1.12 * length)
    )
    if len(ids) < 3:
        raise ValueError("No coherent opening motion")
    tree = cKDTree(origin[ids])
    candidates = []
    for idx, local in zip(ids, tree.query_ball_point(origin[ids], radius), strict=True):
        neighbors = ids[local]
        common = np.linalg.norm(delta[neighbors] - delta[idx], axis=1) < max(2, 0.12 * length[idx])
        group = neighbors[common]
        if len(group) < 3:
            continue
        center = np.median(origin[group], axis=0)
        # Favor a well-supported long stroke over jitter and isolated outliers.
        score = np.sqrt(len(group)) * np.median(length[group])
        candidates.append((score, center, group))
    if not candidates:
        raise ValueError("No persistent moving patch")
    score, center, group = max(candidates, key=lambda item: item[0])
    for other, point, subset in candidates:
        if other >= 0.8 * score and np.linalg.norm(point - center) > radius * 3:
            if (
                np.linalg.norm(np.median(delta[subset], 0) - np.median(delta[group], 0))
                > 0.25 * length[group].mean()
            ):
                raise ValueError("Ambiguous moving patches. Specify roi_xywh")
    h, w = gray.shape
    x, y = np.rint(center).astype(int)
    r = max(10, round(radius * 0.77))
    left, top = max(0, x - r), max(0, y - r)
    roi = [left, top, min(w, x + r) - left, min(h, y + r) - top]
    return {
        "roi_xywh": list(map(int, roi)),
        "coherent_tracks": len(group),
        "background_tracks": len(stationary),
        "displacement_px": np.median(delta[group], axis=0).tolist(),
    }

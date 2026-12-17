"""Background image motion with explicit discontinuities. No metric pose claims."""

import numpy as np

from .registration import _cv


def background_motion(before, after, allowed=None, visible=None):
    """Fit a previous-to-current similarity using distributed round-trip inliers."""
    cv = _cv()
    corners = cv.goodFeaturesToTrack(before, 600, 0.002, 5, mask=allowed)
    if corners is None or len(corners) < 14:
        return None
    pts, ok, error = cv.calcOpticalFlowPyrLK(before, after, corners, None)
    back, valid, _ = cv.calcOpticalFlowPyrLK(after, before, pts, None)
    keep = (
        (ok & valid).ravel().astype(bool)
        & (error.ravel() < 22)
        & (np.linalg.norm((corners - back)[:, 0], axis=1) < 1.2)
    )
    a, b = corners[keep, 0], pts[keep, 0]
    if visible is not None:
        x, y = np.rint(b).astype(int).T
        h, w = visible.shape
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        inside[inside] = visible[y[inside], x[inside]] > 0
        a, b = a[inside], b[inside]
    if len(a) < 14:
        return None
    fit, mask = cv.estimateAffinePartial2D(a, b, method=cv.RANSAC, ransacReprojThreshold=2.5)
    if fit is None or not 0.8 < np.linalg.norm(fit[:, 0]) < 1.25:
        return None
    good = mask.ravel().astype(bool)
    if (
        good.sum() < max(14, 0.55 * len(a))
        or cv.contourArea(cv.convexHull(a[good])) < before.size * 0.10
    ):
        return None
    residual = np.linalg.norm(a[good] @ fit[:, :2].T + fit[:, 2] - b[good], axis=1)
    return np.vstack([fit, [0, 0, 1]]), int(good.sum()), float(np.median(residual))


class Stabilizer:
    def __init__(self):
        self.previous = None
        self.anchor = np.eye(3)
        self.segment = 0
        self.report = None

    def update(self, gray, instances, original):
        cv = _cv()
        visible = np.ones_like(gray)
        for item in instances:
            if item.label in {
                "cabinet",
                "dishwasher",
                "wall",
                "floor",
                "countertop",
                "table",
                "desk",
                "shelf",
            }:
                continue
            mask = cv.resize(
                item.mask.astype(np.uint8), gray.shape[::-1], interpolation=cv.INTER_NEAREST
            )
            visible[mask > 0] = 0
        visible = cv.erode(visible, np.ones((9, 9), np.uint8))
        status = "initial"
        inliers = 0
        residual = None
        if self.previous is not None:
            old, allowed = self.previous
            match = background_motion(old, gray, allowed, visible)
            if match is None:
                status = "reset"
                self.segment += 1
                self.anchor = np.eye(3)
            else:
                matrix, inliers, residual = match
                self.anchor = self.anchor @ np.linalg.inv(matrix)
                status = "tracked"
        self.previous = (gray, visible)
        ratio = np.asarray(gray.shape[::-1]) / np.asarray(original)
        resize = np.diag([*ratio, 1])
        resize[:2, 2] = (ratio - 1) / 2
        self.transform = np.linalg.inv(resize) @ self.anchor @ resize
        self.report = {
            "status": status,
            "segment": self.segment,
            "inliers": inliers,
            "median_error_work_px": residual,
            "work_size": list(gray.shape[::-1]),
            "anchor_from_image": self.transform.tolist(),
        }

    def center(self, xy):
        return (self.transform @ np.r_[xy, 1])[:2]

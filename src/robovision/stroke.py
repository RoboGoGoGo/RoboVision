"""Measure a single opening stroke with a fixed camera."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from .motion import Motion, fit_joint
from .registration import _cv


@dataclass(frozen=True)
class Stroke:
    motion: Motion
    pixels: np.ndarray
    points: np.ndarray
    mask: np.ndarray
    colors: dict
    tracks: int
    mask_frame: int
    distinct: int


def _plane(pixels, xyz_m, tolerance):
    """Map pixels to an affine (three landmarks) or projective metric plane."""
    uv, xyz = np.asarray(pixels, float), np.asarray(xyz_m, float)
    if uv.ndim != 2:
        raise ValueError("Supply pixel pairs for plane calibration")
    n = len(uv)
    if (
        n < 3
        or uv.shape != (n, 2)
        or xyz.shape != (n, 3)
        or not np.isfinite(uv).all()
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Pair at least three pixels with finite points in metres")
    center = xyz.mean(0)
    _, s, axes = np.linalg.svd(xyz - center, full_matrices=False)
    if s[1] < 1e-6 or s[2] > 1e-4:
        raise ValueError("Use noncollinear coplanar landmarks")
    xy = (xyz - center) @ axes[:2].T
    if n == 3:
        try:
            matrix = np.linalg.solve(np.c_[uv, np.ones(n)], xy).T
        except np.linalg.LinAlgError as e:
            raise ValueError("Collinear plane pixels") from e
        matrix = np.vstack([matrix, [0, 0, 1]])
    else:
        matrix, _ = _cv().findHomography(uv, xy)
    if matrix is None or np.linalg.matrix_rank(matrix) < 3:
        raise ValueError("Degenerate plane projection")

    def project(pixel):
        x, y, w = matrix @ np.r_[pixel, 1.0]
        if abs(w) < 1e-9:
            raise ValueError("Point outside calibration")
        return center + np.array([x, y]) @ axes[:2] / w

    if (
        max(np.linalg.norm(project(pixel) - point) for pixel, point in zip(uv, xyz, strict=True))
        > tolerance
    ):
        raise ValueError("Plane calibration residual exceeds tolerance")
    return project


def _moving(first, other, seed, delta):
    """Select the connected region moving with the control, in frame zero."""
    cv = _cv()
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(first, other, None)
    match = np.linalg.norm(flow - delta, axis=2) < max(1.25, 0.38 * np.linalg.norm(delta))
    closed = cv.morphologyEx(match.astype(np.uint8), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels = cv.connectedComponents(closed)
    counts = np.bincount(labels[seed])
    if len(counts) < 2 or max(counts[1:]) < 8:
        raise ValueError("No coherent moving region at the control")
    return labels == 1 + np.argmax(counts[1:])


def track_stroke(
    images,
    roi_xywh,
    *,
    plane=None,
    depths=None,
    intrinsics=None,
    world_from_camera=None,
    tolerance_m=0.003,
    chord_m=None,
):
    """Follow textured controls from rest, with a plane or aligned depth in metres."""
    cv = _cv()
    if sum(x is not None for x in (depths, plane, chord_m)) != 1:
        raise ValueError(
            "Supply exactly one plane calibration, depth sequence or endpoint distance"
        )
    if chord_m is not None:
        if not 0 < chord_m < np.inf:
            raise ValueError("Supply a positive finite endpoint distance")
    elif plane is not None:
        project = _plane(plane["pixels"], plane["xyz_m"], tolerance_m)
    else:
        depths = iter(depths)
        k = np.asarray(intrinsics, float)
        pose = np.asarray(world_from_camera, float)
        if (
            k.shape != (3, 3)
            or pose.shape != (4, 4)
            or not np.isfinite(k).all()
            or not np.isfinite(pose).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or not np.isclose(k[1, 0], 0)
            or not np.allclose(k[2], [0, 0, 1])
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1)
        ):
            raise ValueError("Supply calibrated intrinsics and a rigid camera pose")
    pixels, points = [], []
    best = np.inf
    previous = None
    for i, rgb in enumerate(images):
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 16:
            raise ValueError("Use RGB uint8 frames at least 16 pixels on each side")
        g = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        if not i:
            first, photo = g, rgb.copy()
            if np.shape(roi_xywh) != (4,) or np.asarray(roi_xywh).dtype.kind not in "iu":
                raise ValueError("Control ROI requires four integers")
            x, y, w, h = map(int, roi_xywh)
            if not (0 <= x < x + w <= g.shape[1] and 0 <= y < y + h <= g.shape[0]):
                raise ValueError("Control ROI outside the image")
            seed = np.zeros_like(g, bool)
            seed[y : y + h, x : x + w] = True
            p = cv.goodFeaturesToTrack(g, 80, 0.02, 3, mask=seed.astype(np.uint8))
            if p is None or len(p) < 3:
                raise ValueError("Use a textured control with at least three corners")
            start = p.copy()
            center = np.array([x + w / 2, y + h / 2])
            # Check distant reference features separately from the moving link.
            background = np.ones_like(g)
            cv.circle(background, tuple(center.astype(int)), 2 * max(w, h), 0, -1)
            fixed = cv.goodFeaturesToTrack(g, 120, 0.02, 12, mask=background)
        else:
            if g.shape != first.shape:
                raise ValueError("Frame size changed")
            candidate, a, _ = cv.calcOpticalFlowPyrLK(previous, g, p, None)
            back, b, _ = cv.calcOpticalFlowPyrLK(g, previous, candidate, None)
            valid = (a & b).ravel().astype(bool) & (np.linalg.norm(back - p, axis=2).ravel() < 1.25)
            p, start = candidate[valid], start[valid]
            if len(p) < 3:
                raise ValueError(f"Lost control at frame {i}")
            if fixed is not None and len(fixed) >= 10:
                moved, status, error = cv.calcOpticalFlowPyrLK(first, g, fixed, None, maxLevel=0)
                dist = np.linalg.norm(moved - fixed, axis=2)
                if np.count_nonzero((dist < 2) & (error < 12) & (status > 0)) < len(fixed) * 0.4:
                    raise ValueError("Camera or background moved during the stroke")
        previous = g
        offset = np.median((p - start)[:, 0], axis=0)
        pixel = center + offset
        if not (0 <= pixel[0] < g.shape[1] and 0 <= pixel[1] < g.shape[0]):
            raise ValueError(f"Control outside image at frame {i}")
        pixels.append(pixel)
        distance = np.linalg.norm(offset)
        if distance >= 3 and abs(distance - 14) < best:
            best = abs(distance - 14)
            sample, delta, index = g, offset, i
        if chord_m is not None:
            point = np.r_[pixel[0], -pixel[1], 0.0]
        elif plane is not None:
            point = project(pixel)
        else:
            d = np.asarray(next(depths, None), float)
            if d.shape != g.shape:
                raise ValueError(f"Missing or misaligned depth at frame {i}")
            u, v = np.rint(pixel).astype(int)
            region = d[max(0, v - 2) : v + 3, max(0, u - 2) : u + 3]
            z = region[np.isfinite(region) & (region > 0)]
            if len(z) < 5:
                raise ValueError(f"Missing control depth at frame {i}")
            point = pose[:3, :3] @ np.linalg.solve(k, np.r_[pixel, 1]) * np.median(z) + pose[:3, 3]
        points.append(point)
    if depths is not None and next(depths, None) is not None:
        raise ValueError("More depth maps than RGB frames")
    if len(points) < 5 or not np.isfinite(best):
        raise ValueError("Need at least five frames and visible control motion")
    smooth = median_filter(np.asarray(points), size=(3, 1), mode="nearest")
    if chord_m is not None:
        length = np.linalg.norm(smooth[-1] - smooth[0])
        if length < 6:
            raise ValueError("Insufficient projected net motion for endpoint scaling")
        smooth = (smooth - smooth[0]) * (chord_m / length)
    motion = fit_joint(smooth, tolerance=tolerance_m)
    # A pause or a repeated frame supplies no extra geometric evidence.
    distinct = 1
    last = smooth[0]
    for point in smooth[1:]:
        if np.linalg.norm(point - last) > tolerance_m:
            distinct += 1
            last = point
    if distinct < (3 if motion.joint.pivot is None else 5):
        raise ValueError("Insufficient distinct observations of the stroke")
    mask = _moving(first, sample, seed, delta)
    colors = {}
    for name, region in (("handle", mask & seed), ("panel", mask & ~seed)):
        if region.sum() >= 16:
            colors[name] = np.median(photo[region], axis=0).astype(int).tolist()
    return Stroke(motion, np.asarray(pixels), smooth, mask, colors, len(p), index, distinct)

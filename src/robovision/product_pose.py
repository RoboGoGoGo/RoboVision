"""Check a candidate's actual profile under a pinhole projection of the source image."""

import numpy as np
from scipy.optimize import least_squares

from .box import _project, _rotation
from .box_views import _contour
from .registration import _cv
from .twin_geometry import tangent_planes, transform


def _rings(asset):
    circles = []
    for part in asset.parts:
        if not part.visible:
            continue
        if len(part.size) != 2 or not np.allclose(part.center[:2], 0, atol=1e-6):
            raise ValueError("Expected a centered round product")
        radius, height = part.size
        profile = part.profile or ((radius, -height / 2), (radius, height / 2))
        circles.extend((r, z + part.center[2]) for r, z in profile if r > 0)
    rings = np.unique(circles, axis=0)
    return rings[np.argsort(rings[:, 1])]


def _outer(rings):
    # Only radius extrema can support a tangent to the projected product.
    cv = _cv()
    points = np.vstack([rings, rings * [-1, 1]])
    hull = cv.convexHull(points.astype(np.float32), returnPoints=False).ravel()
    return points[hull[hull < len(rings)]]


def _vertices(rings):
    angle = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    xy = np.column_stack([np.cos(angle), np.sin(angle)])
    xyz = np.zeros((len(rings), len(angle), 3))
    xyz[:, :, :2] = rings[:, None, :1] * xy
    xyz[:, :, 2] = rings[:, 1, None]
    return xyz


def _mask(asset, pose, k, shape):
    """Union projected solids. Consecutive bands preserve the shoulder and neck."""
    cv = _cv()
    mask = np.zeros(shape, np.uint8)
    for part in asset.parts:
        if not part.visible:
            continue
        r, h = part.size
        profile = part.profile or ((r, -h / 2), (r, h / 2))
        rings = np.array([(a, b + part.center[2]) for a, b in profile if a])
        points = _vertices(rings).reshape(-1, 3)
        xyz = points @ pose[:3, :3].T + pose[:3, 3]
        if min(xyz[:, 2]) <= 0:
            raise ValueError("Product crosses a camera plane")
        uv = _project(xyz, k).round().astype(np.int32).reshape(len(rings), -1, 2)
        for i in range(len(uv) - 1):
            cv.fillConvexPoly(mask, cv.convexHull(uv[i : i + 2].reshape(-1, 2)), 1)
    return mask.astype(bool)


def photo_pose(asset, frame):
    """Infer orientation and distance conditional on the candidate dimensions.

    A rotationally symmetric shape has no measured heading. Its front faces the camera.
    """
    mask = frame.mask
    k = np.asarray(frame.intrinsics)
    edges = _contour(mask).astype(float)
    lower, upper = edges.min(0), edges.max(0)
    if min(upper - lower) < 12 or min(lower) < 1 or (upper >= np.array(mask.shape[::-1]) - 1).any():
        raise ValueError("Include a margin around the entire product")
    center = (upper + lower) / 2
    angle = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    axes = np.stack([np.cos(angle), np.sin(angle)])
    target = ((edges - center) @ axes).max(0) + 0.5
    origin = asset.bounds.mean(0)
    pts = _vertices(_outer(_rings(asset))).reshape(-1, 3) - origin
    extent = max(upper - lower)
    distance = np.mean(k[:2]) * max(np.ptp(asset.bounds, axis=0)) / extent

    def unpack(x):
        r = _rotation(0, x[0], x[1])
        t = np.r_[(center + x[2:4] - k[2:]) / k[:2], 1] * np.exp(x[4])
        return r, t

    def residual(x):
        rot, t = unpack(x)
        uv = _project(pts @ rot.T + t, k)
        return ((uv - center) @ axes).max(0) - target

    _, vectors = np.linalg.eigh(np.cov(edges.T))
    vertical = vectors[:, int(asset.bounds[1, 2] >= np.ptp(asset.bounds, axis=0)[0])]
    roll = np.rad2deg(np.arctan2(vertical[0], -vertical[1]))
    best = None
    for flip in (0, 180):
        guess = roll + flip
        for tilt in (10, 50):
            x0 = [tilt, guess, 0, 0, np.log(distance)]
            bounds = (
                [-15, guess - 60, -extent, -extent, x0[-1] - 1.2],
                [79, guess + 60, extent, extent, x0[-1] + 1.2],
            )
            fit = least_squares(residual, x0, bounds=bounds, loss="soft_l1", f_scale=2, max_nfev=35)
            rot, t = unpack(fit.x)
            pose = transform(rot, t - rot @ origin)
            if (pts @ rot[2] + t[2]).min() <= 0:
                continue
            predicted = _mask(asset, pose, k, mask.shape)
            iou = float((predicted & mask).sum() / (predicted | mask).sum())
            if best is None or iou > best[0]:
                best = iou, pose
    if best is None:
        raise ValueError("Could not project the selected design. Check the calibration")
    return best


def registered_pose(asset, track, estimate):
    """Fit a metric center, radius and height to backprojected silhouette tangents."""
    size = estimate.size
    up = estimate.world_from_asset[:3, 2]
    center = estimate.world_from_asset[:3, 3] + up * size[2] / 2
    planes = tangent_planes(track)
    normal = planes[:, :3]
    rings = _outer(_rings(asset)) - [0, asset.bounds.mean(0)[2]]
    dims = np.ptp(asset.bounds, axis=0)
    rings = rings / dims[[0, 2]]
    local = normal @ estimate.world_from_asset[:3, :3]
    horizontal = np.linalg.norm(local[:, :2], axis=1, keepdims=True) * rings[:, 0]
    vertical = local[:, 2:] * rings[:, 1]

    def error(x):
        return normal @ x[:3] + planes[:, 3] + (x[3] * horizontal + x[4] * vertical).max(1)

    sol = least_squares(error, np.r_[center, size[0], size[2]], loss="soft_l1", f_scale=0.002)
    diameter, height = sol.x[3:]
    if min(diameter, height) <= 0.004:
        raise ValueError("Could not triangulate the product")
    pose = estimate.world_from_asset.copy()
    pose[:3, 3] = sol.x[:3] - up * height / 2
    return np.array([diameter, diameter, height]), pose

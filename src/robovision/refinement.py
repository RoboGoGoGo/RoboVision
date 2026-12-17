"""Conservative bundle adjustment for a fixed lens and a stationary scene.

The learned camera path initializes the reconstruction and regularizes weak
observations. Feature tracks come exclusively from the input RGB images.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

from .registration import _cv


@dataclass(frozen=True)
class _Tracks:
    cameras: np.ndarray
    landmarks: np.ndarray
    pixels: np.ndarray

    @property
    def extended(self):
        return np.bincount(self.landmarks)[self.landmarks] >= 3


def _tracks(views, poses, scale):
    cv = _cv()
    limit = 768
    sift = cv.SIFT_create(nfeatures=limit, contrastThreshold=0.018)
    keys, descriptors = [], []
    for frame in views:
        gray = cv.cvtColor(frame.rgb, cv.COLOR_RGB2GRAY)
        if scale < 1:
            gray = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        points, desc = sift.detectAndCompute(gray, None)
        keys.append(np.array([k.pt for k in points[:limit]]).reshape(-1, 2))
        if desc is not None:
            desc = desc[:limit]
            desc = np.sqrt(desc / np.maximum(desc.sum(1, keepdims=True), 1e-8))
        descriptors.append(desc)
    offsets = np.cumsum([0] + [len(k) for k in keys])
    # Temporal neighbors plus similarly oriented views, including loop closures.
    n = len(poses)
    rotations = poses[:, :3, :3].reshape(n, 9)
    pairs = {(i, j) for i in range(n) for j in range(i + 1, min(i + 3, n))}
    for i, row in enumerate(rotations @ rotations.T):
        for j in np.argsort(-row)[:5]:
            if j != i:
                pairs.add((min(i, j), max(i, j)))
    links = []
    for i, j in sorted(pairs):
        a, b = descriptors[i], descriptors[j]
        if a is None or b is None or min(len(a), len(b)) < 5:
            continue
        # Half the squared Euclidean distance between unit RootSIFT vectors.
        distance = 1 - a @ b.T
        x = np.arange(len(a))
        y = distance.argmin(1)
        first = distance[x, y].copy()
        distance[x, y] = np.inf
        valid = first < 0.80**2 * distance.min(1)
        x, y = x[valid], y[valid]
        if len(x) < 6:
            continue
        if len(x) >= 12:
            try:
                _, keep = cv.findFundamentalMat(
                    keys[i][x], keys[j][y], cv.USAC_MAGSAC, 1.8, 0.999, 1000
                )
            except cv.error:
                # Degenerate pairs sometimes fail inside the robust estimator.
                continue
            if keep is None:
                continue
            valid = keep.ravel().astype(bool)
            x, y = x[valid], y[valid]
        links.append(np.column_stack((x + offsets[i], y + offsets[j])))
    if not links:
        return None
    edges = np.vstack(links)
    camera = np.repeat(np.arange(n), np.diff(offsets))
    graph = sparse.coo_matrix((np.ones(len(edges)), edges.T), shape=(len(camera), len(camera)))
    _, component = sparse.csgraph.connected_components(graph, directed=False)
    # Reject ambiguous tracks that return to a different pixel in the same camera.
    count = np.bincount(component)
    distinct = np.bincount(np.unique(component * n + camera) // n)
    keep = ((count == distinct) & (count >= 2))[component]
    if not keep.any():
        return None
    _, landmark = np.unique(component[keep], return_inverse=True)
    return _Tracks(camera[keep], landmark.ravel(), np.concatenate(keys)[keep])


def _sum_by(index, values):
    out = np.zeros((index.max() + 1, *values.shape[1:]))
    np.add.at(out, index, values)
    return out


def _centers(poses):
    return -np.einsum("nji,nj->ni", poses[:, :3, :3], poses[:, :3, 3])


def _intersect(rotations, centers, focal, pixels, tracks):
    """Least-squares intersection of bearing rays for each landmark."""
    i, t = tracks.cameras, tracks.landmarks
    ray = np.einsum("nij,nj->ni", rotations[i, :, :2], pixels) / focal + rotations[i, :, 2]
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    projection = np.eye(3) - ray[:, :, None] * ray[:, None, :]
    lhs = _sum_by(t, projection)
    rhs = _sum_by(t, np.einsum("nij,nj->ni", projection, centers[i]))
    return np.linalg.solve(lhs + 1e-7 * np.eye(3), rhs[:, :, None])[:, :, 0]


def _project(rotations, centers, points, tracks):
    delta = points[tracks.landmarks] - centers[tracks.cameras]
    camera = np.einsum("nji,nj->ni", rotations[tracks.cameras], delta)
    z = camera[:, 2:]
    return delta, camera[:, :2] / z.clip(1e-3), z


def _errors(poses, focal, pixels, tracks):
    rotations = poses[:, :3, :3].transpose(0, 2, 1)
    centers = _centers(poses)
    points = _intersect(rotations, centers, focal, pixels, tracks)
    _, uv, z = _project(rotations, centers, points, tracks)
    error = np.linalg.norm(focal * uv - pixels, axis=1)
    return np.where(z[:, 0] > 0, error, np.inf)


def _jacobian(values, columns, width):
    ptr = np.arange(len(columns) + 1) * columns.shape[1]
    return sparse.csr_matrix((values.ravel(), columns.ravel(), ptr), shape=(len(columns), width))


def _solve(camera, point, residual, costs, prior, tracks, cols, point_cols):
    """Eliminate independent 3x3 point blocks, leaving at most 193 camera parameters."""
    n = len(prior)
    blocks = _sum_by(tracks.landmarks, point.transpose(0, 2, 1) @ point)
    damping = 1e-5 * blocks.trace(axis1=1, axis2=2) + 1e-4
    inverse = np.linalg.inv(blocks + np.eye(3) * damping[:, None, None])
    idx = np.arange(len(blocks) + 1)
    size = 3 * len(blocks)
    inv = sparse.bsr_matrix((inverse, idx[:-1], idx), shape=(size, size))
    cameras = _jacobian(camera, cols, n)
    points = _jacobian(point, point_cols, size)
    coupling = (points.T @ cameras).tocsr()
    reduced = (inv @ coupling).tocsr()
    rhs = points.T @ residual
    system = (cameras.T @ cameras - coupling.T @ reduced).toarray()
    system.flat[:: n + 1] += costs
    target = -cameras.T @ residual + reduced.T @ rhs - costs * prior
    step = np.linalg.solve(system, target)
    delta = -(inv @ rhs + reduced @ step).reshape(-1, 3)
    return step, delta


def _adjust(poses, initial_focal, pixels, tracks):
    """Robustly fit camera orientations, centers, shared log focal length and XYZ points."""
    n = len(poses)
    i, t = tracks.cameras, tracks.landmarks
    base = poses[:, :3, :3].transpose(0, 2, 1)
    origin = _centers(poses)
    spread = np.linalg.norm(origin.std(0))
    if not 1e-9 < spread < np.inf:
        raise ValueError("Insufficient motion to refine cameras")
    origin /= spread
    rotations, centers, focal = base.copy(), origin.copy(), initial_focal
    points = _intersect(rotations, centers, focal, pixels, tracks)
    angles = np.zeros_like(centers)
    # Each observation involves its camera's six parameters and the shared lens.
    cols = np.repeat(np.c_[6 * i[:, None] + np.arange(6), np.full(len(i), 6 * n)], 2, axis=0)
    point_cols = np.repeat(3 * t[:, None] + np.arange(3), 2, axis=0)
    # Priors in radians, units of camera spread and log focal length fix the gauge.
    costs = 9 / np.r_[np.tile([0.04] * 3 + [0.1] * 3, n), 0.12] ** 2
    for cut in (12, 10, 8, 6, 5, 4, 3, 2.5, 2, 1.5, 1.25, 1, 1, 0.8, 0.8):
        delta, normalized, z = _project(rotations, centers, points, tracks)
        residual = focal * normalized - pixels
        # Anneal the robust loss in pixels. Exclude points behind the camera.
        error = np.linalg.norm(residual, axis=1, keepdims=True)
        weight = (z > 0.03) / (1 + (error / cut) ** 2) ** 0.6
        point = (
            rotations[i, :, :2].transpose(0, 2, 1)
            - normalized[:, :, None] * rotations[i, None, :, 2]
        )
        point *= (focal * weight / z.clip(1e-3))[:, :, None]
        camera = np.concatenate(
            (np.cross(point, delta[:, None]), -point, (focal * normalized * weight)[:, :, None]),
            axis=2,
        )
        prior = np.r_[np.c_[angles, centers - origin].ravel(), np.log(focal / initial_focal)]
        step, move = _solve(
            camera, point, (residual * weight).ravel(), costs, prior, tracks, cols, point_cols
        )
        factor = max(1, np.max(np.abs(step[:-1])) / 0.12, abs(step[-1]) / 0.08)
        step /= factor
        change = step[:-1].reshape(-1, 6)
        rotations = Rotation.from_rotvec(change[:, :3]).as_matrix() @ rotations
        angles = Rotation.from_matrix(rotations @ base.transpose(0, 2, 1)).as_rotvec()
        centers += change[:, 3:]
        focal = np.clip(focal * np.exp(step[-1]), 0.78 * initial_focal, 1.28 * initial_focal)
        points += move / factor
    result = np.tile(np.eye(4), (n, 1, 1))
    result[:, :3, :3] = rotations.transpose(0, 2, 1) @ rotations[0]
    result[:, :3, 3] = np.einsum("nji,nj->ni", rotations, centers[0] - centers) * spread
    result[0] = np.eye(4)
    return result, focal


def _join(previous, current, overlap):
    """Align a local window using rotations and centers of its shared cameras."""
    left, right = previous[-overlap:], current[:overlap]
    u, _, vt = np.linalg.svd(np.einsum("nji,njk->ik", left[:, :3, :3], right[:, :3, :3]))
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    source, target = _centers(right), _centers(left)
    relative = source - source.mean(0)
    variance = np.sum(relative**2)
    if variance < 1e-12:
        raise ValueError("Overlapping cameras have no baseline")
    scale = np.sum((relative @ rotation.T) * (target - target.mean(0))) / variance
    if not 0 < scale < np.inf:
        raise ValueError("Inconsistent local camera paths")
    mapping = np.eye(4)
    mapping[:3, :3] = scale * rotation
    mapping[:3, 3] = target.mean(0) - scale * rotation @ source.mean(0)
    aligned = current @ np.linalg.inv(mapping)
    aligned[:, :3] *= scale
    return np.concatenate([previous, aligned[overlap:]])


def _windows(views, motion, scale):
    """Retry a difficult long orbit in three shorter overlapping camera predictions."""
    n = len(views)
    width = (n + 1) // 2
    focal = []
    path = None
    for start in (0, (n - width) // 2, n - width):
        images = [v.rgb for v in views[start : start + width]]
        local, registration = motion(images)
        current = np.asarray(registration.poses)
        path = current if path is None else _join(path, current, len(path) - start)
        focal.extend(frame.intrinsics[:2] for frame in local)
    return path, float(np.median(focal)) * scale


def _finite_median(values, scale):
    value = float(np.median(values) / scale)
    return round(value, 4) if np.isfinite(value) else None


def refine_cameras(views, alignment, *, motion=None):
    """Refine estimated cameras only, preserving the first camera and any measured baseline.

    Pixel error diagnostics use the original input resolution. A skipped fit
    returns the initial poses and intrinsics with an explanation in the report.
    """
    views = tuple(views)
    n = len(views)
    if (
        not 3 <= n <= 32
        or n != len(alignment.poses)
        or any(v.rgb.shape != views[0].rgb.shape or v.depth is not None for v in views)
        or alignment.scale_source not in {"arbitrary", "baseline"}
    ):
        raise ValueError("Expected 3 to 32 equal-size RGB views with estimated cameras")
    original = np.asarray(alignment.poses, dtype=float)
    if original.shape != (n, 4, 4) or not np.isfinite(original).all():
        raise ValueError("Invalid initial camera path")
    details = {"method": "feature_refinement", "accepted": False, "windows": False}

    def finish(reason, result=views, cameras=alignment.poses):
        details["reason"] = reason
        return result, replace(
            alignment, poses=cameras, diagnostics=(*alignment.diagnostics, details)
        )

    scale = min(1.0, 640 / max(views[0].rgb.shape[:2]))
    tracks = _tracks(views, original, scale)
    if tracks is None:
        return finish("no_tracks")
    extended = tracks.extended
    details.update(observations=len(extended), tracks=int(tracks.landmarks.max() + 1))
    if extended.sum() < 12 * n:
        return finish("few_multiview_tracks")
    k = np.array([v.intrinsics for v in views])
    focal = float(np.median(k[:, :2])) * scale
    pixels = tracks.pixels - k[tracks.cameras, 2:] * scale
    seed = original
    try:
        before = _errors(seed, focal, pixels, tracks)
        # Large changes in viewpoint can make an entire section of an orbit flip.
        if motion is not None and n >= 8 and np.mean(before < 12) < 0.6:
            try:
                alternate, lens = _windows(views, motion, scale)
                retry = _errors(alternate, lens, pixels, tracks)
            except (ValueError, np.linalg.LinAlgError):
                pass
            else:
                if np.mean(retry < 12) > np.mean(before < 12) + 0.1:
                    seed, focal = alternate, lens
                    details["windows"] = True
        fit, lens = _adjust(seed, focal, pixels, tracks)
        # Triangulate again without the optimizer's robust weights. A good median
        # can hide whole tracks that no longer agree across the original images.
        after = _errors(fit, lens, pixels, tracks)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return finish("unstable_fit")
    good = after < 2
    count = np.bincount(tracks.cameras, minlength=n)
    support = np.bincount(tracks.cameras, weights=good, minlength=n) / np.maximum(1, count)
    details.update(
        median_before_px=_finite_median(before, scale),
        median_after_px=_finite_median(after, scale),
        inlier_fraction=round(float(good.mean()), 4),
        supported_views=int((support > 0.5).sum()),
    )
    if (
        not np.isfinite(fit).all()
        or not 0 < lens < np.inf
        or good.mean() <= 0.78
        or np.mean(support > 0.5) < 0.75
        or (good & extended).sum() <= 12 * n
        or np.median(after) >= 0.7 * np.median(before)
    ):
        return finish("weak_support")
    if alignment.scale_source == "baseline":
        distance = np.linalg.norm(fit[1, :3, 3])
        if distance < 1e-8:
            return finish("unstable_baseline")
        fit[:, :3, 3] *= np.linalg.norm(original[1, :3, 3]) / distance
    focal_px = float(lens / scale)
    updated = tuple(
        replace(view, intrinsics=(focal_px, focal_px, *view.intrinsics[2:])) for view in views
    )
    details.update(accepted=True, focal_px=focal_px)
    return finish("improved", updated, tuple(fit))

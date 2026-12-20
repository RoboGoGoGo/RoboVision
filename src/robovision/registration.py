"""Register overlapping pinhole photographs of a stationary scene or rigid object."""

from dataclasses import dataclass

import numpy as np

from .camera import Camera, estimate_intrinsics
from .image import _read


@dataclass(frozen=True)
class Frame:
    """Full-frame pixels, optional object mask, and optional axial depth in metres."""

    rgb: np.ndarray
    intrinsics: tuple
    mask: np.ndarray | None = None
    depth: np.ndarray | None = None

    def __post_init__(self):
        image = np.asarray(self.rgb)
        if (
            image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or min(image.shape[:2]) < 8
        ):
            raise ValueError("Use an RGB uint8 frame")
        k = Camera(self.intrinsics, (0, -1, 0), 1).intrinsics
        object.__setattr__(self, "intrinsics", k)
        object.__setattr__(self, "rgb", image)
        if self.mask is not None:
            mask = np.asarray(self.mask, bool)
            if mask.shape != image.shape[:2] or mask.sum() < 32:
                raise ValueError("Expected an aligned foreground mask of at least 32 pixels")
            object.__setattr__(self, "mask", mask)
        if self.depth is not None:
            depth = np.asarray(self.depth, dtype=float)
            if depth.shape != image.shape[:2]:
                raise ValueError("Depth must match the RGB frame")
            object.__setattr__(self, "depth", depth)

    @classmethod
    def capture(cls, image, *, intrinsics=None, mask=None, depth=None):
        photo = _read(image)
        if intrinsics is None:
            intrinsics, _ = estimate_intrinsics(photo)
        if mask is not None:
            data = np.asarray(_read(mask).convert("L"))
            mask = data > 0 if data.max() <= 1 else data >= 128
        elif "A" in photo.getbands():
            mask = np.asarray(photo.getchannel("A")) >= 128
        return cls(np.asarray(photo.convert("RGB")), intrinsics, mask, depth)

    @property
    def k(self):
        fx, fy, cx, cy = self.intrinsics
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])


@dataclass(frozen=True)
class Registration:
    """Each 4x4 transform maps first-camera XYZ into the corresponding camera."""

    poses: tuple
    diagnostics: tuple
    scale_source: str

    def report(self):
        return {
            "scale_source": self.scale_source,
            "camera_from_first": [p.tolist() for p in self.poses],
            "registration": list(self.diagnostics),
        }


def _cv():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("Install robovision[camera] for registration") from exc
    return cv2


def _features(frame, foreground):
    cv = _cv()
    if foreground and frame.mask is None:
        raise ValueError("Foreground registration requires masks")
    mask = frame.mask.astype(np.uint8) * 255 if foreground else None
    gray = cv.cvtColor(frame.rgb, cv.COLOR_RGB2GRAY)
    return _sift(gray, mask)


def _sift(gray, mask=None):
    cv = _cv()
    keys, desc = cv.SIFT_create(nfeatures=2400, contrastThreshold=0.02).detectAndCompute(gray, mask)
    if desc is None or len(keys) < 10:
        raise ValueError("Insufficient texture for registration")
    points = np.array([k.pt for k in keys])
    # RootSIFT descriptors are less sensitive to brightness differences.
    desc = np.sqrt(desc / np.maximum(desc.sum(1, keepdims=True), 1e-8))
    return points, desc


def _matches(left, right):
    cv = _cv()
    matcher = cv.BFMatcher(cv.NORM_L2)
    pairs = matcher.knnMatch(left[1], right[1], k=2)
    # One destination per correspondence. SIFT can report multiple orientations at a pixel.
    src, dst = set(), set()
    keep = []
    for a, b in sorted(pairs, key=lambda pair: pair[0].distance):
        if a.distance >= 0.76 * b.distance:
            continue
        x = tuple(left[0][a.queryIdx].round().astype(int))
        y = tuple(right[0][a.trainIdx].round().astype(int))
        if x not in src and y not in dst:
            src.add(x)
            dst.add(y)
            keep.append((a.queryIdx, a.trainIdx))
    return np.asarray(keep, int).reshape(-1, 2).T


def _rays(points, k):
    return (points - k[:2, 2]) / np.diag(k)[:2]


def _transform(r, t):
    result = np.eye(4)
    result[:3, :3] = r
    result[:3, 3] = np.ravel(t)
    return result


def _triangulate(a, b, ka, kb, pa, pb):
    cv = _cv()
    q = cv.triangulatePoints(pa[:3], pb[:3], _rays(a, ka).T, _rays(b, kb).T).T
    xyz = q[:, :3] / np.where(abs(q[:, 3:]) > 1e-10, q[:, 3:], np.nan)
    errors = []
    for pose, k, uv in ((pa, ka, a), (pb, kb, b)):
        p = xyz @ pose[:3, :3].T + pose[:3, 3]
        projected = p @ k.T
        e = np.linalg.norm(projected[:, :2] / np.maximum(p[:, 2:], 1e-8) - uv, axis=1)
        errors.append(np.where(p[:, 2] > 0, e, np.inf))
    error = np.maximum(*errors)
    centers = [-p[:3, :3].T @ p[:3, 3] for p in (pa, pb)]
    rays = [
        (xyz - c) / np.maximum(np.linalg.norm(xyz - c, axis=1, keepdims=True), 1e-8)
        for c in centers
    ]
    angle = np.degrees(np.arccos(np.clip((rays[0] * rays[1]).sum(axis=1), -1, 1)))
    valid = (error <= 2) & (angle > 1.0) & np.isfinite(xyz).all(axis=1)
    return xyz, valid, error, angle


def _bootstrap(a, b, ka, kb, baseline):
    cv = _cv()
    if len(a) < 14:
        raise ValueError("Too few matches between the first two RGB frames")
    u, v = _rays(a, ka), _rays(b, kb)
    threshold = 1.0 / np.mean([ka[0, 0], ka[1, 1], kb[0, 0], kb[1, 1]])
    if np.median(np.linalg.norm(u - v, axis=1)) < threshold:
        raise ValueError("RGB registration needs camera translation")
    try:
        essential, mask = cv.findEssentialMat(
            u, v, np.eye(3), method=cv.RANSAC, prob=0.999, threshold=threshold
        )
        if essential is None or essential.shape != (3, 3):
            raise ValueError("Could not estimate relative camera motion")
        _, r, t, mask = cv.recoverPose(essential, u, v, np.eye(3), mask=mask)
    except cv.error as exc:
        raise ValueError("Degenerate camera geometry in RGB pair") from exc
    pose = _transform(r, t * baseline)
    xyz, ok, error, angle = _triangulate(a, b, ka, kb, np.eye(4), pose)
    ok &= mask.ravel() != 0
    if ok.sum() < max(12, len(a) * 0.25) or np.median(angle[ok]) < 1.5:
        raise ValueError("RGB registration needs more overlap, texture or camera translation")
    stats = {
        "method": "essential",
        "matches": len(a),
        "inliers": int(ok.sum()),
        "median_error_px": float(np.median(error[ok])),
        "parallax_deg": float(np.median(angle[ok])),
    }
    return pose, xyz, ok, stats


def _pnp(xyz, uv, k):
    cv = _cv()
    if len(xyz) < 10:
        return None
    ok, r, t, inliers = cv.solvePnPRansac(
        np.ascontiguousarray(xyz),
        np.ascontiguousarray(uv),
        k,
        None,
        iterationsCount=500,
        reprojectionError=2.5,
        confidence=0.999,
        flags=cv.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < max(8, len(xyz) * 0.25):
        return None
    idx = inliers.ravel()
    r, t = cv.solvePnPRefineLM(xyz[idx], uv[idx], k, None, r, t)
    pose = _transform(cv.Rodrigues(r)[0], t)
    q = xyz @ pose[:3, :3].T + pose[:3, 3]
    error = np.linalg.norm((q @ k.T)[:, :2] / np.maximum(q[:, 2:], 1e-8) - uv, axis=1)
    good = (q[:, 2] > 0) & (error <= 2.5)
    if good.sum() < max(8, len(xyz) * 0.25):
        return None
    return pose, {
        "method": "pnp",
        "matches": len(xyz),
        "inliers": int(good.sum()),
        "median_error_px": float(np.median(error[good])),
    }


def _depth_landmarks(frame, uv, pose):
    x, y = np.rint(uv).astype(int).T
    h, w = frame.depth.shape
    z = frame.depth[y.clip(0, h - 1), x.clip(0, w - 1)]
    xyz = np.column_stack((_rays(uv, frame.k), np.ones(len(uv)))) * z[:, None]
    xyz[~np.isfinite(z) | (z <= 0)] = np.nan
    return (xyz - pose[:3, 3]) @ pose[:3, :3]


def _estimate_scale(uv, xyz, depth):
    u, v = np.rint(uv).astype(int).T
    h, w = depth.shape
    samples = depth[v.clip(0, h - 1), u.clip(0, w - 1)] / xyz[:, 2]
    samples = samples[np.isfinite(samples) & (samples > 0)]
    if len(samples) < 8:
        raise ValueError("Insufficient valid depth at matched features for scale")
    scale = float(np.median(samples))
    return scale, {
        "estimated_baseline_m": scale,
        "scale_samples": len(samples),
        "median_relative_deviation": float(np.median(abs(samples / scale - 1))),
    }


def _signature(frame):
    cv = _cv()
    small = cv.resize(frame.rgb, (20, 15), interpolation=cv.INTER_AREA).astype(float)
    small -= small.mean(axis=(0, 1))
    return small.ravel() / max(1, np.linalg.norm(small))


def _revisits(j, signatures, features, landmarks, target):
    # Retrieve two distant views cheaply, then require a geometrically
    # consistent set of existing 3D points before adding a loop constraint.
    if j < 7:
        return {}
    scores = np.asarray(signatures[: j - 5]) @ signatures[j]
    found = {}
    for i in np.argsort(-scores)[:2]:
        i = int(i)
        if scores[i] < 0.15:
            continue
        a, b = _matches(features[i], features[j])
        xyz = landmarks[i][a]
        ok = np.isfinite(xyz).all(axis=1)
        if ok.sum() < 20:
            continue
        check = _pnp(xyz[ok], features[j][0][b[ok]], target.k)
        if check is None:
            continue
        pose, _ = check
        q = (xyz @ pose[:3, :3].T + pose[:3, 3]) @ target.k.T
        uv = q[:, :2] / np.maximum(q[:, 2:], 1e-8)
        keep = (q[:, 2] > 0) & (np.linalg.norm(uv - features[j][0][b], axis=1) < 2.5)
        if keep.sum() >= max(20, 0.45 * len(a)):
            found[i] = a[keep], b[keep]
    return found


def register(frames, *, baseline=None, foreground=False, scale_depth=None, return_samples=False):
    """Register ordered views. Optionally also return sparse (u, v, axial depth) per frame."""
    cv = _cv()
    try:
        return _register(frames, baseline, foreground, scale_depth, return_samples)
    except cv.error as exc:
        raise ValueError("OpenCV could not register the supplied views") from exc


def _register(frames, baseline, foreground, scale_depth, return_samples=False):
    frames = tuple(frames)
    if len(frames) < 2:
        raise ValueError("Supply at least two frames")
    metric = frames[0].depth is not None
    if scale_depth is not None:
        if baseline is not None or any(f.depth is not None for f in frames):
            raise ValueError("Use estimated scale only with unscaled RGB frames")
        scale_depth = np.asarray(scale_depth, float)
        if scale_depth.shape != frames[0].rgb.shape[:2]:
            raise ValueError("Scale depth must align to the first image")
        baseline = 1.0
    if metric and baseline is not None:
        raise ValueError("Use depth or a baseline for scale")
    if not metric and (baseline is None or not 0 < baseline < np.inf):
        raise ValueError("RGB frames need a positive first-pair baseline in metres")
    signatures = [_signature(f) for f in frames]
    features = [_features(f, foreground) for f in frames]
    landmarks = [np.full((len(p), 3), np.nan) for p, _ in features]
    poses = [np.eye(4)]
    stats = [{"method": "origin"}]
    edges = []
    if metric:
        landmarks[0] = _depth_landmarks(frames[0], features[0][0], poses[0])
    for j in range(1, len(frames)):
        target = frames[j]
        # Retain the first view as an anchor as well as the most recent keyframes.
        refs = sorted({0, *range(max(0, j - 3), j)}, reverse=True)
        matches = {i: _matches(features[i], features[j]) for i in refs}
        loops = _revisits(j, signatures, features, landmarks, target)
        matches.update(loops)
        refs = list(dict.fromkeys([*loops, *refs]))
        edges.extend((i, j, *matches[i]) for i in refs)
        if j == 1 and not metric:
            a, b = matches[0]
            pose, xyz, ok, report = _bootstrap(
                features[0][0][a], features[1][0][b], frames[0].k, target.k, baseline
            )
            if scale_depth is not None:
                baseline, detail = _estimate_scale(features[0][0][a[ok]], xyz[ok], scale_depth)
                pose[:3, 3] *= baseline
                xyz *= baseline
                report.update(detail)
            landmarks[0][a[ok]] = landmarks[1][b[ok]] = xyz[ok]
        else:
            pairs = {}
            for i in refs:
                a, b = matches[i]
                known = landmarks[i][a]
                for k, p in zip(b, known, strict=True):
                    if np.isfinite(p).all():
                        pairs.setdefault(k, p)
            solution = _pnp(np.array(list(pairs.values())), features[j][0][list(pairs)], target.k)
            if solution is None:
                raise ValueError(
                    f"Frame {j} could not be registered. Include a closer intermediate view"
                )
            pose, report = solution
        if loops:
            report["loop_views"] = list(loops)
        poses.append(pose)
        stats.append(report)
        if target.depth is not None:
            landmarks[j] = _depth_landmarks(target, features[j][0], pose)
        else:
            for i, (a, b) in matches.items():
                if not len(a):
                    continue
                xyz, ok, _, _ = _triangulate(
                    features[i][0][a], features[j][0][b], frames[i].k, target.k, poses[i], pose
                )
                fill = ok & ~np.isfinite(landmarks[j][b, 0])
                landmarks[j][b[fill]] = xyz[fill]
    from .adjustment import refine_cameras

    poses, detail = refine_cameras(poses, frames, features, edges, baseline)
    if detail:
        stats[0]["bundle_adjustment"] = detail
    result = Registration(
        tuple(poses),
        tuple(stats),
        "estimated" if scale_depth is not None else "depth" if metric else "baseline",
    )

    if not return_samples:
        return result
    return result, _sparse_depth(frames, poses, features, edges)


def _sparse_depth(frames, poses, features, edges):
    # Re-triangulate after adjustment. Prefer the widest valid ray angle
    # for each keypoint, so repeated matches cannot dominate a depth map.
    samples = [np.zeros((len(xy), 2)) for xy, _ in features]
    for i, j, a, b in edges:
        if not len(a):
            continue
        xyz, valid, _, angle = _triangulate(
            features[i][0][a], features[j][0][b], frames[i].k, frames[j].k, poses[i], poses[j]
        )
        for k, ids in ((i, a), (j, b)):
            use = valid & (angle > samples[k][ids, 0])
            depth = xyz[use] @ poses[k][2, :3] + poses[k][2, 3]
            samples[k][ids[use]] = np.column_stack([angle[use], depth])
    return tuple(
        np.column_stack([xy, s[:, 1]])[s[:, 0] > 0]
        for (xy, _), s in zip(features, samples, strict=True)
    )

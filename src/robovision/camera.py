"""Pinhole calibration and support-plane alignment for tabletop and room captures."""

from dataclasses import dataclass

import numpy as np

from .image import _read


def _focal(lines, width, height):
    """Fit two orthogonal vanishing points from straight line segments."""
    points = np.asarray(lines, float).reshape(-1, 2, 2) - [(width - 1) / 2, (height - 1) / 2]
    delta = points[:, 1] - points[:, 0]
    length = np.linalg.norm(delta, axis=1)
    keep = np.argsort(-length)[:160]
    keep = keep[length[keep] > 0.06 * max(width, height)]
    if len(keep) < 8:
        return None
    mid = points[keep].mean(axis=1)
    length = length[keep]
    normal = delta[keep, ::-1] * [1, -1] / length[:, None]
    rows = np.column_stack((normal, -(normal * mid).sum(axis=1)))
    candidates = []
    for _ in range(3):
        if len(rows) < 4:
            break
        i, j = np.triu_indices(len(rows), 1)
        pairs = np.cross(rows[i], rows[j])
        pairs = pairs[abs(pairs[:, 2]) > 0.03]
        if not len(pairs):
            break
        vp = pairs[:, :2] / pairs[:, 2:]
        best = 0.0
        selected = None
        for start in range(0, len(vp), 256):
            rays = vp[start : start + 256, None] - mid
            distance = np.linalg.norm(rays, axis=2)
            hits = (abs((rays * normal).sum(axis=2)) < 0.015 * distance) & (distance > length / 2)
            scores = hits @ length
            if scores.max() > best:
                best = float(scores.max())
                selected = hits[scores.argmax()]
        if selected is None or selected.sum() < 4:
            break
        fit = rows[selected]
        v = np.linalg.lstsq(fit[:, :2], -fit[:, 2], rcond=None)[0]
        if np.ptp(np.arctan2(fit[:, 1], fit[:, 0]) % np.pi) > 0.03:
            candidates.append(v)
        rows, mid, normal, length = (arr[~selected] for arr in (rows, mid, normal, length))
    sizes = []
    for i, a in enumerate(candidates):
        for b in candidates[:i]:
            f2 = -a @ b
            if (0.45 * max(width, height)) ** 2 < f2 < (3 * max(width, height)) ** 2:
                sizes.append(np.sqrt(f2))
    return float(np.median(sizes)) if sizes else None


def estimate_intrinsics(image):
    """Return (fx, fy, cx, cy) with a provenance label."""
    im = _read(image)
    w, h = im.size
    exif = im.getexif()
    focal = exif.get(41989)
    if not focal and 34665 in exif:
        focal = exif.get_ifd(34665).get(41989)
    if focal and 5 < float(focal) < 500:
        f = float(focal) * np.hypot(w, h) / np.hypot(36, 24)
        method = "exif_35mm"
    else:
        f = None
        try:
            import cv2
        except ImportError:
            pass
        else:
            lines = cv2.createLineSegmentDetector().detect(np.asarray(im.convert("L")))[0]
            if lines is not None:
                f = _focal(lines, w, h)
        method = "vanishing_points" if f else "assumed_60deg_horizontal"
        if not f:
            f = 0.5 * w / np.tan(np.pi / 6)
    return (float(f), float(f), (w - 1) / 2, (h - 1) / 2), method


def _points(u, v, z, k):
    fx, fy, cx, cy = k
    return np.stack(np.broadcast_arrays((u - cx) * z / fx, (v - cy) * z / fy, z), axis=-1)


class MissingSupport(ValueError):
    """No reliable ground plane could be estimated from an otherwise valid depth image."""


def _plane(points):
    """Robust dominant plane below the camera, excluding near-vertical walls."""
    if len(points) < 64:
        raise MissingSupport("Insufficient depth to estimate support. Supply up and camera height")
    rng = np.random.default_rng(0)
    p = points[rng.choice(len(points), min(len(points), 5000), replace=False)]
    a, b, c = p[rng.integers(0, len(p), (3, 480))]
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
    normals[normals[:, 1] > 0] *= -1
    height = -(a * normals).sum(axis=1)
    valid = (height > 0.01) & (normals[:, 1] < -0.22) & (normals[:, 2] < 0.12)
    if not valid.any():
        raise MissingSupport("No horizontal support found. Supply up and camera height")
    normals, height = normals[valid], height[valid]
    tolerance = max(0.004, 0.012 * np.median(p[:, 2]))
    residual = np.abs(normals @ p.T + height[:, None])
    mask = residual[(residual < tolerance).sum(axis=1).argmax()] < tolerance
    if mask.mean() < 0.18:
        raise MissingSupport("No dominant support. Supply up and camera height or a plane mask")
    inliers = p[mask]
    center = inliers.mean(axis=0)
    _, singular, vectors = np.linalg.svd(inliers - center, full_matrices=False)
    n = vectors[-1]
    if n[1] > 0:
        n = -n
    if singular[1] < 1e-6 or singular[2] > 0.35 * singular[1] or n[1] > -0.18 or -n @ center <= 0:
        raise MissingSupport("Ambiguous support geometry")
    return tuple(n.tolist()), float(-n @ center), float(mask.mean())


@dataclass(frozen=True)
class Camera:
    intrinsics: tuple
    up: tuple
    height_m: float

    def __post_init__(self):
        k = np.asarray(self.intrinsics, float)
        up = np.asarray(self.up, float)
        if k.shape != (4,) or not np.isfinite(k).all() or min(k[:2]) <= 0:
            raise ValueError("Expected finite fx fy cx cy with positive focal lengths")
        if (
            up.shape != (3,)
            or not 0 < np.linalg.norm(up) < np.inf
            or not 0 < self.height_m < np.inf
        ):
            raise ValueError("Invalid up vector or camera height")
        object.__setattr__(self, "up", tuple((up / np.linalg.norm(up)).tolist()))
        object.__setattr__(self, "intrinsics", tuple(k.tolist()))
        object.__setattr__(self, "height_m", float(self.height_m))

    @property
    def basis(self):
        # Rows are world right, horizontal forward and up in camera coordinates.
        n = np.asarray(self.up)
        right = np.cross([0, 0, 1], n)
        if np.linalg.norm(right) < 1e-8:
            right = np.array([1.0, 0, 0])
        right /= np.linalg.norm(right)
        return np.stack((right, np.cross(n, right), n))

    def unproject(self, u, v, z):
        return _points(
            np.asarray(u), np.asarray(v), np.asarray(z), self.intrinsics
        ) @ self.basis.T + [0, 0, self.height_m]

    def project(self, xyz):
        p = (np.asarray(xyz) - [0, 0, self.height_m]) @ self.basis
        if np.any(p[..., 2] <= 0):
            raise ValueError("Point behind the camera")
        fx, fy, cx, cy = self.intrinsics
        return p[..., :2] / p[..., 2:] * [fx, fy] + [cx, cy]

    def render_camera(self):
        import robographics as rg

        eye = np.array([0, 0, self.height_m])
        return rg.Camera(
            tuple(eye),
            tuple(eye + self.basis[:, 2]),
            up=tuple(-self.basis[:, 1]),
            intrinsics=self.intrinsics,
        )


def _sample_depth(depth, u, v):
    h, w = depth.shape
    if not (0 <= u < w and 0 <= v < h and u.is_integer() and v.is_integer()):
        raise ValueError("Depth anchor must be an integer pixel in this image")
    x, y = int(u), int(v)
    patch = depth[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if not len(valid):
        raise ValueError("Missing depth around anchor")
    return np.median(valid)


def _anchor_scale(depth, anchors, *, intrinsics=None):
    """Estimate a common scale from axial ranges or known lengths between visible points."""
    samples = np.asarray(anchors, dtype=float)
    span = intrinsics is not None
    if (
        samples.ndim != 2
        or samples.shape[1] != (5 if span else 3)
        or not len(samples)
        or not np.isfinite(samples).all()
        or (samples[:, -1] <= 0).any()
    ):
        if span:
            raise ValueError("Expected (u1, v1, u2, v2, positive length in metres) samples")
        raise ValueError("Expected (u, v, positive axial depth in metres) samples")
    ratios = []
    seen = set()
    for sample in samples:
        u, v = sample[:2]
        z = _sample_depth(depth, u, v)
        key = (u, v)
        if span:
            x, y = sample[2:4]
            end = _sample_depth(depth, x, y)
            if (u, v) == (x, y):
                raise ValueError("Choose two distinct pixels for a length")
            key = tuple(sorted(((u, v), (x, y))))
            z = np.linalg.norm(_points(x, y, end, intrinsics) - _points(u, v, z, intrinsics))
        if key in seen:
            raise ValueError("Use different pixels for depth anchors or lengths")
        seen.add(key)
        ratios.append(sample[-1] / z)
    scale = float(np.median(ratios))
    if not 0 < scale < np.inf or not np.isfinite(ratios).all():
        raise ValueError("Invalid anchor scale")
    errors = np.abs(np.asarray(ratios) / scale - 1)
    return scale, {
        "samples": samples.tolist(),
        "relative_scale_deviation": errors.tolist(),
        "disagreement": bool(errors.max() > 0.15),
    }


def _reference_scale(depth, intrinsics, anchors, distances):
    if anchors is not None and distances is not None:
        raise ValueError("Choose depth anchors or measured distances")
    if distances is not None:
        multiplier, detail = _anchor_scale(depth, distances, intrinsics=intrinsics)
        return multiplier, {"measured_distances": detail}
    multiplier, detail = _anchor_scale(depth, anchors)
    return multiplier, {"depth_anchors": detail}


def calibrate(
    image,
    depth,
    *,
    intrinsics=None,
    up=None,
    height=None,
    plane_mask=None,
    monocular=False,
    anchors=None,
    distances=None,
    allow_unanchored=False,
):
    """Return camera, aligned depth in metres and evidence. Scale only predicted depth."""
    im = _read(image)
    d = np.asarray(depth, dtype=float)
    if d.shape != im.size[::-1]:
        raise ValueError("Full-frame depth must match the image")
    k, source = estimate_intrinsics(im) if intrinsics is None else (intrinsics, "supplied")
    k = Camera(k, (0, -1, 0), 1).intrinsics
    valid = np.isfinite(d) & (d > 0)
    if not valid.any():
        raise ValueError("No positive depth")
    if plane_mask is not None:
        mask = np.asarray(plane_mask, dtype=bool)
        if mask.shape != d.shape:
            raise ValueError("Plane mask must match image dimensions")
        valid &= mask
    evidence = {
        "intrinsics": source,
        "up": "supplied",
        "height": "supplied",
        "depth": "monocular" if monocular else "provided",
        "depth_multiplier": 1.0,
    }
    if anchors is not None or distances is not None:
        if not monocular or height is not None:
            raise ValueError(
                "Depth anchors and lengths require monocular depth without a supplied camera height"
            )
        multiplier, detail = _reference_scale(d, k, anchors, distances)
        evidence.update(depth_multiplier=multiplier, **detail)
        d = d * multiplier
    if height is not None and not 0 < height < np.inf:
        raise ValueError("Camera height must be positive")
    if up is None or height is None or monocular:
        v, u = np.nonzero(valid)
        points = _points(u, v, d[v, u], k)
        if up is None:
            try:
                up, estimated, fraction = _plane(points)
            except MissingSupport:
                if not allow_unanchored or height is not None:
                    raise
                # The offset only positions the camera coordinate frame. It does not
                # measure the ground. Keep camera-space points and skip support fitting.
                evidence.update(up="image_vertical", height="arbitrary_origin", unanchored=True)
                return (
                    Camera(k, (0, -1, 0), float(np.median(d[np.isfinite(d) & (d > 0)]))),
                    d,
                    evidence,
                )
            evidence.update(up="support_plane", plane_inlier_fraction=fraction)
        else:
            normal = Camera(k, up, 1).up
            distances = -points @ normal
            distances = distances[distances > 0]
            if not len(distances):
                raise ValueError("No support below camera")
            estimated = float(np.median(distances))
        if height is None:
            height = estimated
            evidence["height"] = "support_plane"
        elif monocular:
            evidence["depth_multiplier"] = float(height / estimated)
            d = d * evidence["depth_multiplier"]
    return Camera(k, up, height), d, evidence

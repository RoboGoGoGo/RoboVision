"""Fit one static cuboid to multiple registered silhouettes and RGB edges."""

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .box import _CORNERS, _canonical, _fit, _image_edges, _measurements, _rotation, _scan
from .camera import Camera
from .reconstruction import SurfaceError
from .registration import _cv, register

_METRIC = {
    "depth",
    "baseline",
    "depth_anchors",
    "measured_distances",
    "supplied_dimensions",
    "supplied_longest_edge",
    "calibrated",
}


def _camera_poses(poses, count):
    poses = np.array(poses, dtype=float)
    if (
        poses.shape != (count, 4, 4)
        or not np.isfinite(poses).all()
        or not np.allclose(poses[:, 3], [0, 0, 0, 1])
        or not np.allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-5)
        or not np.allclose(
            poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3], np.eye(3), atol=1e-5
        )
    ):
        raise ValueError("Supply rigid camera transforms")
    return poses


def _contour(mask):
    cv = _cv()
    contours, _ = cv.findContours(mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    edge = max(contours, key=cv.contourArea)[:, 0]
    if len(edge) < 32:
        raise SurfaceError("Insufficient foreground contour")
    # Equal sample count gives each camera the same weight.
    return edge[np.linspace(0, len(edge) - 1, 256).astype(int)]


def _start(edges, projection, rotations, size):
    # A tangent to the silhouette backprojects to a plane tangent to the
    # solid. At fixed orientation this is a linear equation in the center
    # and half extents. With known proportions only one scale is unknown.
    angle = np.arange(72) * (2 * np.pi / 72)
    axes = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    support = (edges @ axes.T).max(axis=1) + 0.5
    planes = axes @ projection[:, :2] - support[:, :, None] * projection[:, 2:]
    planes = planes.reshape(-1, 4)
    normal = planes[:, :3]
    rhs = -planes[:, 3]
    best = None
    for rot in rotations:
        span = np.abs(normal @ rot)
        if size is not None:
            span = span @ (size[:, None] / size.max())
        system = np.column_stack([normal, span])
        params, _, rank, _ = np.linalg.lstsq(system, rhs, rcond=None)
        if rank < len(params) or min(params[3:]) <= 0:
            continue
        error = abs(system @ params - rhs)
        score = np.median(error) + 0.35 * np.mean(error)
        if best is None or score < best[0]:
            best = score, params, rot
    if best is None:
        raise SurfaceError("No consistent 3D box. Check the camera poses and masks")
    return best[1:]


def _silhouettes(projection, rot, dims, center):
    cv = _cv()
    corners = (_CORNERS * dims) @ rot.T + center
    p = corners @ projection[:, :, :3].transpose(0, 2, 1) + projection[:, None, :, 3]
    if (p[:, :, 2] <= 0).any():
        raise SurfaceError("Box crosses a camera plane. Check registration and mask identity")
    for uv in p[:, :, :2] / p[:, :, 2:]:
        # Keep the optimized coordinates in float64 for finite differences.
        yield uv[cv.convexHull(uv.astype(np.float32), returnPoints=False).ravel()]


def _agreement(frames, poses, fit):
    cv = _cv()
    projection = np.stack([f.k @ p[:3] for f, p in zip(frames, poses, strict=True)])
    ious = []
    for f, polygon in zip(frames, _silhouettes(projection, *fit), strict=True):
        mask = np.zeros_like(f.mask, np.uint8)
        cv.fillConvexPoly(mask, polygon.round().astype(np.int32), 1)
        ious.append(float((mask & f.mask).sum() / (mask | f.mask).sum()))
    return np.asarray(ious)


def _solve(frames, poses, up, size, fixed_length):
    projection = np.stack([f.k @ p[:3] for f, p in zip(frames, poses, strict=True)])
    edges = np.stack([_contour(f.mask) for f in frames])
    if up is not None:
        basis = Camera(frames[0].intrinsics, up, 1).basis.T
        yaw = np.arange(-90, 90, 5)[:, None]
        rotations = basis @ Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    else:
        rotations = [_rotation(a, e, 0) for a in range(-90, 90, 10) for e in (10, 30, 50, 70)]
    params, initial = _start(edges, projection, rotations, size)
    angles = 3 if up is None else 1
    # A calibrated baseline or sensor trajectory is already in metres. A
    # ruler measurement constrains the object, never the camera motion.
    if fixed_length is not None:
        axis = int(np.argmax(params[3:]))
        params = np.delete(params, 3 + axis)

    def unpack(x):
        rv = x[:3] if up is None else [0, 0, x[0]]
        rot = initial @ Rotation.from_rotvec(rv).as_matrix()
        dims = x[angles + 3 :] * 2
        if fixed_length is not None:
            dims = size if size is not None else np.insert(dims, axis, fixed_length)
        elif size is not None:
            dims = size * (dims[0] / size.max())
        return rot, dims, x[angles : angles + 3]

    def project(x):
        return _silhouettes(projection, *unpack(x))

    def residual(x, steps=None):
        result = []
        for i, polygon in enumerate(project(x)):
            delta = np.roll(polygon, -1, axis=0) - polygon
            normals = (
                delta[:, ::-1]
                * [1, -1]
                / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-8)
            )
            offsets = (polygon * normals).sum(1)
            mask_errors = (edges[i] @ normals.T - offsets).max(1) + 0.5
            if steps is not None and len(steps[i]) > 128:
                result.append((steps[i] @ normals.T - offsets).max(1))
                mask_errors *= 0.28
            result.append(mask_errors)
        return np.concatenate(result)

    lower = np.r_[[-0.5] * angles, [-np.inf] * 3, [1e-7] * (len(params) - 3)]
    upper = np.r_[[0.5] * angles, [np.inf] * len(params)]
    if fixed_length is not None:
        upper[angles + 3 :] = fixed_length / 2
        params[3:] = np.minimum(params[3:], fixed_length / 2)
    bounds = (lower, upper)
    fit = least_squares(
        residual,
        np.r_[np.zeros(angles), params],
        bounds=bounds,
        loss="soft_l1",
        f_scale=3,
        max_nfev=50,
    )
    if np.mean(fit.fun**2) > 0.5:
        for _ in range(2):
            steps = [_image_edges(f.rgb, p) for f, p in zip(frames, project(fit.x), strict=True)]
            fit = least_squares(
                residual,
                fit.x,
                args=(steps,),
                bounds=bounds,
                loss="soft_l1",
                f_scale=1.5,
                max_nfev=25,
            )
    return unpack(fit.x)


def _consensus(frames, poses, up, size, fixed_length=None):
    """A few drifting masks can bias the first orientation. Rescore on every view."""
    fit = _solve(frames, poses, up, size, fixed_length)
    ious = _agreement(frames, poses, fit)
    if len(frames) >= 4 and min(ious) < 0.85:
        keep = np.argsort(-ious)[: max(3, int(len(frames) * 0.8))]
        try:
            trial = _solve([frames[i] for i in keep], poses[keep], up, size, fixed_length)
            scores = _agreement(frames, poses, trial)
        except SurfaceError:
            pass
        else:
            if np.median(scores) > np.median(ious) and scores.mean() > ious.mean():
                fit, ious = trial, scores
    return (*fit, ious)


def _landmarks(frames, poses, samples):
    """Triangulated texture features inside the masks, in first-camera units."""
    points, cameras = [], []
    for frame, pose, row in zip(frames, poses, samples, strict=True):
        row = np.asarray(row, float)
        if row.ndim != 2 or row.shape[1] != 3 or not np.isfinite(row).all():
            raise ValueError("Expected sparse (u, v, depth) samples per frame")
        x, y = row[:, :2].round().astype(int).T
        h, w = frame.mask.shape
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (row[:, 2] > 0)
        inside = ndimage.binary_erosion(frame.mask, iterations=4)
        row = row[valid][inside[y[valid], x[valid]]]
        if len(row):
            k = np.asarray(frame.intrinsics)
            rays = np.column_stack(((row[:, :2] - k[2:]) / k[:2], np.ones(len(row))))
            points.append((rays * row[:, 2:] - pose[:3, 3]) @ pose[:3, :3])
            cameras.append(np.tile(-pose[:3, 3] @ pose[:3, :3], (len(row), 1)))
    if len(points) < 3:
        return None
    return np.vstack(points), np.vstack(cameras)


def _anchored(frames, poses, samples, fit, length):
    """Check the original foreground against independent depths and subsequent views.

    Later masks share accumulated optical flow errors. They can agree on
    a flattened box or displace the initial camera. Keep the RGB trajectory
    rigid and recover the scale of a second hypothesis from matched points.
    """
    _, _, center, agreement = fit
    evidence = {"selected": False}
    points = _landmarks(frames, poses, samples)
    if points is None:
        return fit, evidence
    try:
        rot, size, origin, detail = _fit(frames[0], length, None)
    except ValueError:
        return fit, evidence
    # Similar long edges leave a single ruler measurement ambiguous.
    if np.sort(size)[1] > 0.8 * size.max() or detail["mask_iou"] < 0.94:
        return fit, evidence
    xyz, eyes = points
    initial_scale = center[2] / origin[2]
    size = size * initial_scale
    origin = origin * initial_scale
    local = (xyz - origin) @ rot
    # Each feature votes for the distance of its nearest visible face
    # along the outward normal. Skip planes passing close to the camera.
    axis = (np.abs(local) - size / 2).argmax(1)
    indices = np.arange(len(xyz)), axis
    sign = np.sign(local[indices])
    visible = ((eyes - origin) @ rot)[indices] * sign > size[axis] / 2
    source = (xyz @ rot)[indices]
    target = (origin @ rot)[axis] + sign * size[axis] / 2
    valid = (
        visible
        & (np.abs(target) > 0.1 * origin[2])
        & (np.abs(source - target) < 0.1 * np.abs(target))
    )
    if valid.sum() < 32 or len(np.unique(eyes[valid], axis=0)) < 3:
        return fit, evidence
    scale = np.median(source[valid] / target[valid])
    trial = rot, size * scale, origin * scale
    distances = (np.abs((xyz - trial[2]) @ rot) - trial[1] / 2).max(1)
    error = float(np.median(np.abs(distances)) / trial[1].max())
    evidence.update(
        landmark_observations=int(valid.sum()),
        median_surface_error_fraction=error,
        previous_first_iou=float(agreement[0]),
        center_change_m=float(
            np.linalg.norm(trial[2] * (length / trial[1].max()) - center * (length / fit[1].max()))
        ),
    )
    if error > 0.02:
        return fit, evidence
    try:
        scores = _agreement(frames, poses, trial)
    except SurfaceError:
        return fit, evidence
    evidence.update(
        first_iou=float(scores[0]),
        median_iou=float(np.median(scores)),
        previous_median_iou=float(np.median(agreement)),
    )
    if (
        scores[0] > agreement[0]
        and np.median(scores) >= max(0.9, np.median(agreement) - 0.02)
        and scores.mean() >= agreement.mean() - 0.02
        and (scores >= 0.85).sum() >= 3
        and trial[1].min() >= 0.025 * trial[1].max()
    ):
        evidence["selected"] = True
        return (*trial, scores), evidence
    return fit, evidence


def fit_box_views(
    frames,
    *,
    alignment=None,
    samples=None,
    up=None,
    longest=None,
    size=None,
    mass=None,
    friction=None,
    finish="paperboard",
    label="box",
):
    """Fit one stationary box from 3–64 masked Frames, using the first camera as reference.

    RGB registration is up to scale. Supply the longest edge or measured XYZ
    dimensions. A sensor-calibrated camera path can supply metric scale directly.
    For an arbitrary-scale RGB trajectory, optional samples from register()
    constrain the first silhouette using sparse (u, v, depth) measurements.
    """
    frames = tuple(frames)
    if not 3 <= len(frames) <= 64 or any(f.mask is None for f in frames):
        raise ValueError("Supply 3 to 64 registered views with a box mask on every frame")
    if alignment is None:
        metric = all(f.depth is not None for f in frames)
        if not metric and any(f.depth is not None for f in frames):
            raise ValueError("Supply aligned depth on every frame or none")
        source = "depth" if metric else "arbitrary"
    else:
        source = alignment.scale_source
    size = _measurements(
        longest,
        size,
        mass,
        friction,
        label,
        metric=source in _METRIC,
    )
    if alignment is None:
        if samples is not None:
            raise ValueError("Sparse samples require the corresponding RGB alignment")
        if metric or up is not None or size is not None:
            alignment = register(frames, baseline=None if metric else 1.0)
        else:
            alignment, samples = register(frames, baseline=1.0, return_samples=True)
    poses = _camera_poses(alignment.poses, len(frames))
    if not np.allclose(poses[0], np.eye(4), atol=1e-6):
        raise ValueError("Supply rigid camera transforms relative to the first frame")
    if np.linalg.norm(poses[:, :3, 3], axis=1).max() < 1e-6:
        raise SurfaceError("Move the camera between views to triangulate the box")
    length = size.max() if size is not None else longest
    fit = _consensus(frames, poses, up, size, length if source in _METRIC else None)
    anchor_info = {}
    if source == "arbitrary" and samples is not None and up is None and size is None:
        fit, detail = _anchored(frames, poses, samples, fit, length)
        anchor_info["first_view_check"] = detail
    rot, dims, center, ious = fit
    retained = np.flatnonzero(ious >= 0.85)
    if np.median(ious) < 0.9 or len(retained) < 3 or min(dims) < 0.025 * max(dims):
        raise SurfaceError("Poor multi-view box fit. Check camera motion, masks and occlusions")
    # An almost stationary camera cannot resolve the distance, even with a
    # clean silhouette. Reject it before a thin slab can pass as a box.
    rays = center + (poses[:, :3, 3, None].transpose(0, 2, 1) @ poses[:, :3, :3])[:, 0]
    rays = rays[retained] / np.linalg.norm(rays[retained], axis=1, keepdims=True)
    parallax = float(np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1, 1))))
    if parallax < 4:
        raise SurfaceError("Insufficient parallax. Move farther around the box")
    rot, dims = _canonical(rot, dims, size)
    scale = 1.0 if source in _METRIC else length / dims.max()
    poses[:, :3, 3] *= scale
    first = np.eye(4)
    first[:3, :3] = rot
    first[:3, 3] = (center - rot[:, 2] * dims[2] / 2) * scale
    # Keep view indices, poses and projections consistent if input zero
    # was rejected. No rejected frame contributes to the surface texture.
    anchor = poses[retained[0]]
    relative = poses[retained] @ np.linalg.inv(anchor)
    fusion = {
        "scale_source": "supplied_dimensions"
        if size is not None
        else "supplied_longest_edge"
        if longest is not None
        else source,
        "meters_per_unit": float(scale),
        "box": {
            "mask_iou": float(np.median(ious)),
            "parallax_deg": parallax,
            "camera_scale_source": source,
            "up": "supplied" if up is not None else "fitted",
            **anchor_info,
        },
        "sweep": {
            "inputs": len(frames),
            "retained": retained.tolist(),
            "agreement": ious.tolist(),
            "masks": "supplied",
        },
    }
    return _scan(
        tuple(frames[i] for i in retained),
        relative,
        anchor @ first,
        dims * scale,
        fusion,
        finish,
        mass,
        friction,
        label,
    )

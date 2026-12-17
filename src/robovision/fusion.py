"""Object-centric multi-view fusion in a common metric frame."""

import numpy as np

from .camera import Camera
from .reconstruction import SurfaceError, View, _surface
from .registration import register


def _horizontal_basis(points):
    """Choose a compact yaw frame only for strongly oriented horizontal footprints."""
    xy = points[:: max(1, len(points) // 4096), :2]
    angles = np.linspace(-np.pi / 4, np.pi / 4, 91)
    c, s = np.cos(angles), np.sin(angles)
    projections = xy @ np.array([np.r_[c, -s], np.r_[s, c]])
    span = np.diff(np.percentile(projections, [3, 97], axis=0), axis=0).reshape(2, -1)
    area = span.prod(axis=0)
    i = area.argmin()
    if area[i] >= 0.8 * area[len(angles) // 2]:
        return np.eye(3)
    return np.array([[c[i], s[i], 0], [-s[i], c[i], 0], [0, 0, 1]])


def _volume(frames, poses, basis, orient):
    """Estimate a bounded region from measured points or intersecting mask-center rays."""
    clouds = []
    lines = []
    for f, p in zip(frames, poses, strict=True):
        v, u = np.nonzero(f.mask)
        fx, fy, cx, cy = f.intrinsics
        center = -p[:3, :3].T @ p[:3, 3]
        ray = np.array(
            [((u.min() + u.max()) / 2 - cx) / fx, ((v.min() + v.max()) / 2 - cy) / fy, 1]
        )
        ray = p[:3, :3].T @ ray
        ray /= np.linalg.norm(ray)
        lines.append((center, ray, max(np.ptp(u) / fx, np.ptp(v) / fy)))
        if f.depth is not None:
            z = f.depth[v, u]
            valid = (z > 0) & np.isfinite(z)
            if valid.sum() < 32:
                continue
            z, u, v = z[valid], u[valid], v[valid]
            xyz = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
            cloud = ((xyz - p[:3, 3]) @ p[:3, :3]) @ basis.T
            clouds.append(cloud[:: max(1, len(cloud) // 10000)])
    if clouds:
        points = np.concatenate(clouds)
        if orient and len(clouds) >= 3:
            rotation = _horizontal_basis(points)
            points = points @ rotation.T
            basis = rotation @ basis
        lo, hi = np.percentile(points, [1, 99], axis=0)
        span = hi - lo
        if span.max() < 1e-5:
            raise ValueError("Insufficient spatial extent for fusion")
        # A support plane can hide voxels below the base in every view. Keep
        # vertical margins close to the observed height while leaving room at the back.
        pad = span.max() * np.array([0.06, 0.12, 0.018])
        if span[2] < 0.1 * span.max():
            pad[2] = span.max() * 0.12
        # Leave room behind the closest observed face for unobserved material.
        return lo - pad, span + 2 * pad, basis
    a = np.array([np.eye(3) - np.outer(d, d) for _, d, _ in lines])
    if np.linalg.cond(a.sum(0)) > 1e4:
        raise ValueError("Insufficient parallax to locate the object")
    point = np.linalg.solve(a.sum(0), sum(m @ c for m, (c, _, _) in zip(a, lines, strict=True)))
    depths = np.array([(point - c) @ d for c, d, _ in lines])
    if np.any(depths <= 0):
        raise ValueError("Inconsistent foreground rays")
    length = 1.5 * np.median(depths * np.array([extent for _, _, extent in lines]))
    return basis @ point - length / 2, np.full(3, length), basis


def _integrate(views, size, resolution, device, misses):
    """Intersect silhouette votes with a truncated signed depth estimate near the surface."""
    shape = np.maximum(4, np.rint(size / size.max() * resolution).astype(int))
    step = size / shape
    trunc = float(3 * step.max())
    gpu = device != "cpu"
    if gpu:
        if not str(device).startswith("cuda"):
            raise ValueError("Use cpu or cuda for fusion")
        try:
            import torch
        except ImportError as exc:
            raise ImportError("CUDA fusion requires PyTorch") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA fusion requested but CUDA is unavailable")

        def array(x):
            return torch.as_tensor(np.array(x, copy=True), device=device)

        xp = torch
    else:
        array = np.asarray
        xp = np
    prepared = []
    for view in views:
        p = array(view.matrix(size).astype(np.float32))
        depth = None if view.depth is None else array(view.depth.astype(np.float32))
        front = 0.0
        if depth is not None:
            measured = view.depth[view.mask & np.isfinite(view.depth) & (view.depth > 0)]
            if len(measured):
                front = float(np.percentile(measured, 15))
        prepared.append((p, array(view.mask), depth, front))
    count = int(np.prod(shape))
    flat = np.empty(count, bool)
    protected = np.empty(count, bool)
    stride = 262144 if gpu else 65536
    scale = array(step.astype(np.float32))
    nx, ny, nz = map(int, shape)
    for start in range(0, count, stride):
        stop = min(count, start + stride)
        idx = xp.arange(start, stop, device=device) if gpu else np.arange(start, stop)
        coords = xp.stack((idx // (ny * nz), idx // nz % ny, idx % nz), 1)
        coords = coords.float() if gpu else coords.astype(np.float32)
        points = (coords + 0.5) * scale
        votes = idx * 0
        hidden = idx * 0
        free = idx * 0
        total = points[:, 0] * 0
        weight = idx * 0
        for p, mask, depth, front in prepared:
            q = points @ p[:, :3].T + p[:, 3]
            h, w = mask.shape
            z = q[:, 2]
            uv = xp.floor(q[:, :2] / z[:, None].clip(1e-6, None) + 0.5)
            uv = uv.long() if gpu else uv.astype(np.int64)
            u, v = uv[:, 0], uv[:, 1]
            valid = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            u, v = u.clip(0, w - 1), v.clip(0, h - 1)
            hit = mask[v, u] & valid
            votes += hit
            if depth is not None:
                d = depth[v, u]
                good = (d > 0) & xp.isfinite(d) & valid
                delta = (z - d) / trunc
                hidden += good & ~hit & (delta > 1) & (d < front)
                free += good & hit & (delta < -1)
                near = good & hit & (abs(delta) <= 1)
                weight += near
                total += xp.where(near, delta, 0.0)
        # Unseen backs are filled only inside the silhouette consensus.
        needed = len(views) - misses
        inside = (votes + hidden >= needed) & (votes >= min(2, needed)) & (free <= misses)
        inside &= (weight == 0) | (total >= -0.18 * weight)
        flat[start:stop] = inside.cpu().numpy() if gpu else inside
        observed = (weight > 0) & inside
        protected[start:stop] = observed.cpu().numpy() if gpu else observed
    return flat.reshape(shape), protected.reshape(shape)


def _depth_scale(frames, vertices, views, predictor):
    """Use the nearest projected surface in each coarse pixel cell as the scale reference."""
    from .monocular import estimate_depth

    factors = []
    for i in np.linspace(0, len(frames) - 1, min(3, len(frames))).round().astype(int):
        frame, view = frames[i], views[i]
        p = vertices @ view.projection[:, :3].T + view.projection[:, 3]
        uv = np.rint(p[:, :2] / np.maximum(p[:, 2:], 1e-8))
        h, w = frame.mask.shape
        valid = (p[:, 2] > 0) & (uv >= 0).all(1) & (uv < [w, h]).all(1)
        u, v = uv[valid].astype(int).T
        z = p[valid, 2]
        # Retain the first surface per cell even when the rear has more triangles.
        cell = max(1, round(max(h, w) / 96))
        order = np.argsort(z)
        _, first = np.unique((v[order] // cell) * w + u[order] // cell, return_index=True)
        ids = order[first]
        ids = ids[frame.mask[v[ids], u[ids]]]
        if len(ids) < 16:
            continue
        depth = np.asarray(estimate_depth(predictor, frame.rgb, frame.intrinsics))
        if depth.shape != (h, w):
            raise ValueError("Depth prediction must match the input resolution")
        ratio = depth[v[ids], u[ids]] / z[ids]
        ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
        if len(ratio) >= 16:
            factors.append(float(np.median(ratio)))
    if not factors:
        raise ValueError("No valid depth samples for scale. Supply the object extent or a baseline")
    return factors


def fuse(
    frames,
    *,
    alignment=None,
    baseline=None,
    scale_depth=None,
    extent=None,
    scale_predictor=None,
    up=(0, -1, 0),
    foreground=False,
    orient=False,
    completion=False,
    flat_base=False,
    resolution=64,
    device="cpu",
    max_misses=None,
    mass=None,
    density=None,
    friction=None,
    finish=None,
    material_estimator=None,
    label="",
):
    """Fuse one static object from aligned masks. Poses can be shared across objects."""
    frames = tuple(frames)
    if len(frames) < 2 or any(f.mask is None for f in frames):
        raise ValueError("Fusion requires at least two frames with object masks")
    if type(resolution) is not int or not 16 <= resolution <= 160:
        raise ValueError("Use resolution 16 to 160")
    if max_misses is None:
        max_misses = len(frames) // 6
    if type(max_misses) is not int or not 0 <= max_misses < len(frames) / 2:
        raise ValueError("Miss allowance must be below half the number of frames")
    if (mass is not None and not 0 < mass < np.inf) or (
        friction is not None and not 0 <= friction < np.inf
    ):
        raise ValueError("Use positive mass and nonnegative friction")
    rescale = extent is not None or scale_predictor is not None
    if rescale:
        if (
            alignment is None
            or alignment.scale_source != "arbitrary"
            or any(f.depth is not None for f in frames)
        ):
            raise ValueError("Extent or predicted scale requires an unscaled RGB alignment")
        if extent is not None and (scale_predictor is not None or not 0 < extent < np.inf):
            raise ValueError("Choose a positive extent in metres or a scale predictor")
    if alignment is None:
        alignment = register(
            frames, baseline=baseline, foreground=foreground, scale_depth=scale_depth
        )
    elif baseline is not None or scale_depth is not None:
        raise ValueError("An existing alignment already supplies scale")
    if alignment.scale_source == "arbitrary" and not rescale:
        raise ValueError(
            "Supply a measured baseline or scale the camera poses before metric fusion"
        )
    poses = alignment.poses
    if len(poses) != len(frames):
        raise ValueError("One camera pose is required for each frame")
    for p in poses:
        if (
            np.shape(p) != (4, 4)
            or not np.isfinite(p).all()
            or not np.allclose(p[3], [0, 0, 0, 1])
            or not np.isclose(np.linalg.det(p[:3, :3]), 1)
            or not np.allclose(p[:3, :3].T @ p[:3, :3], np.eye(3), atol=1e-5)
        ):
            raise ValueError("Expected rigid camera transforms")
    if not np.allclose(poses[0], np.eye(4)) or all(np.linalg.norm(p[:3, 3]) < 1e-6 for p in poses):
        raise ValueError("Use distinct camera centers relative to the first camera")
    basis = Camera(frames[0].intrinsics, up, 1).basis
    low, size, basis = _volume(frames, poses, basis, orient)
    views = []
    for frame, p in zip(frames, poses, strict=True):
        rotation = p[:3, :3] @ basis.T
        projection = frame.k @ np.column_stack((rotation, rotation @ low + p[:3, 3]))
        views.append(View(frame.rgb, frame.mask, projection, frame.depth))
    grid, protected = _integrate(views, size, resolution, device, max_misses)
    base_info = None
    if flat_base:
        from .base_plane import trim_base

        grid, base_info = trim_base(grid, size, views)
    before = int(grid.sum())
    from .materials import bulk_density, record_priors

    if not isinstance(label, str):
        raise ValueError("Use a string object label")
    supplied_density = density
    if finish is None and material_estimator is not None:
        decision = material_estimator(frames)
        finish = decision["finish"]
    else:
        decision = {
            "method": "default" if finish is None else "manual",
            "finish": "matte" if finish is None else finish,
        }
        finish = decision["finish"]
    if density is None and (material_estimator is not None or label):
        density = bulk_density(finish, label)
    if mass is None and density is None and finish == "matte":
        density = 300.0
    scale_info = {}

    def metric_scale(vertices, projections):
        if extent is not None:
            scale_info.update(scale_source="extent", extent_m=float(extent))
            return float(extent / np.ptp(vertices, axis=0).max())
        factors = _depth_scale(frames, vertices, projections, scale_predictor)
        scale_info.update(
            scale_source="estimated",
            depth_model=getattr(scale_predictor, "backend", "custom"),
            scale_samples=factors,
        )
        return float(np.median(factors))

    surface_args = (
        tuple(views),
        size,
        resolution,
        mass,
        density,
        friction,
        finish,
        metric_scale if rescale else None,
    )
    status = "off"
    scan = None
    if completion:
        from .completion import complete

        if completion not in (True, "detailed"):
            raise ValueError("Use True or 'detailed' for completion")
        candidate = complete(grid, protected, device, detailed=completion == "detailed")
        status = "fallback"
        if candidate.sum() >= max(16, before * 0.15):
            try:
                scan = _surface(candidate, *surface_args)
            except SurfaceError:
                pass
            else:
                grid = candidate
                status = "synthetic_v2" if completion == "detailed" else "synthetic_v1"
    if scan is None:
        scan = _surface(grid, *surface_args)
    registration = alignment.report()
    if rescale:
        factor = float(scan.size[0] / size[0])
        low = low * factor
        scaled = np.array(poses, dtype=float)
        scaled[:, :3, 3] *= factor
        registration.update(**scale_info, meters_per_unit=factor, camera_from_first=scaled.tolist())
    first = np.eye(4)
    first[:3, :3] = basis.T
    first[:3, 3] = basis.T @ (low + scan.origin)
    scan.fusion = {
        **registration,
        "first_camera_from_asset": first.tolist(),
        "device": device,
        "completion": status,
        "prior_removed_voxels": before - int(grid.sum()),
        "resolution": resolution,
        "max_misses": max_misses,
        "intrinsics": [list(f.intrinsics) for f in frames],
        "depth_views": sum(f.depth is not None for f in frames),
    }
    if base_info is not None:
        if base_info["applied"]:
            base_info["trimmed_height_m"] = float(
                base_info["trimmed_layers"] * scan.size[2] / grid.shape[2]
            )
        scan.fusion["flat_base"] = base_info
    record_priors(
        scan, decision, label=label, mass=mass, density=supplied_density, friction=friction
    )
    return scan


def fuse_manifest(
    path,
    *,
    device="cpu",
    completion=False,
    estimate_scale=False,
    depth_dir=None,
    depth_model=None,
    materials=False,
    clip_dir=None,
):
    """Read one masked object from a relative-path view list without camera extrinsics."""
    import json
    from pathlib import Path

    from .depth import DepthFrame
    from .registration import Frame

    path = Path(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    frames = []
    for row in doc["views"]:
        k = row.get("intrinsics", doc.get("intrinsics"))
        depth = None
        if "depth" in row:
            scale = row.get("depth_scale", doc.get("depth_scale", 1.0))
            if not 0 < scale < np.inf:
                raise ValueError("Use a positive depth scale in metres per unit")
            depth = DepthFrame.read(path.parent / row["depth"], k).depth.astype(float) * scale
        mask = path.parent / row["mask"] if "mask" in row else None
        frames.append(
            Frame.capture(path.parent / row["image"], intrinsics=k, mask=mask, depth=depth)
        )
    scale_depth = None
    if estimate_scale or depth_dir or depth_model:
        from .monocular import depth_model as load_depth
        from .monocular import estimate_depth

        if (
            len(frames) < 2
            or doc.get("baseline_m") is not None
            or any(f.depth is not None for f in frames)
        ):
            raise ValueError("Estimate scale from two or more RGB frames without depth or baseline")
        scale_depth = estimate_depth(
            load_depth(depth_model, device=device, model_dir=depth_dir),
            frames[0].rgb,
            frames[0].intrinsics,
        )
    from .materials import MaterialEstimator

    estimator = None
    if (materials or clip_dir) and doc.get("finish") is None:
        estimator = MaterialEstimator(device=device, model_dir=clip_dir)
    return fuse(
        frames,
        scale_depth=scale_depth,
        device=device,
        baseline=doc.get("baseline_m"),
        completion=completion,
        foreground=doc.get("foreground", False),
        up=doc.get("up", (0, -1, 0)),
        resolution=doc.get("resolution", 64),
        max_misses=doc.get("max_misses"),
        mass=doc.get("mass_kg"),
        density=doc.get("density_kg_m3"),
        friction=doc.get("friction"),
        finish=doc.get("finish"),
        label=doc.get("label", ""),
        material_estimator=estimator,
    )

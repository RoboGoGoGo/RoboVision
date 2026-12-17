"""Optional shared-camera bundle adjustment and sparse guidance for predicted depth."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .camera import _reference_scale
from .monocular import estimate_depth
from .registration import Registration, _cv


def _bundle(frames, refine_focal):
    try:
        import pycolmap as pc
    except ImportError as error:
        raise ImportError("Install robovision[photogrammetry] for COLMAP registration") from error

    h, w = frames[0].rgb.shape[:2]
    if refine_focal:
        model = "SIMPLE_PINHOLE"
        params = (1.2 * max(w, h), w / 2, h / 2)
    else:
        fx, fy, cx, cy = frames[0].intrinsics
        # COLMAP puts the upper-left pixel center at (0.5,0.5).
        model = "PINHOLE"
        params = (fx, fy, cx + 0.5, cy + 0.5)
    reader = pc.ImageReaderOptions(camera_model=model, camera_params=",".join(map(str, params)))
    extraction = pc.FeatureExtractionOptions(num_threads=4, use_gpu=False)
    extraction.sift.max_num_features = 3500
    matching = pc.FeatureMatchingOptions(num_threads=4, use_gpu=False)
    options = pc.IncrementalPipelineOptions(
        num_threads=4,
        random_seed=8,
        min_model_size=3,
        max_num_models=2,
        ba_refine_focal_length=refine_focal,
        ba_refine_extra_params=False,
        ba_refine_principal_point=False,
        ba_use_gpu=False,
    )
    options.mapper.init_min_num_inliers = 36
    options.mapper.init_min_tri_angle = 5.0
    options.mapper.abs_pose_refine_focal_length = refine_focal
    names = {f"{i:06d}.png": i for i in range(len(frames))}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        db = root / "features.db"
        for name, i in names.items():
            Image.fromarray(frames[i].rgb).save(root / name, compress_level=1)
        pc.extract_features(
            db,
            root,
            image_names=list(names),
            camera_mode=pc.CameraMode.SINGLE,
            reader_options=reader,
            extraction_options=extraction,
            device=pc.Device.cpu,
        )
        pc.match_exhaustive(db, matching_options=matching, device=pc.Device.cpu)
        result = pc.incremental_mapping(db, root, root, options=options)
    best = max(result.values(), key=lambda r: r.num_reg_images(), default=None)
    if best is None or best.num_reg_images() != len(frames):
        raise ValueError(
            "Cannot register every view. Use a static textured scene with overlapping views and sideways motion"
        )
    poses = np.tile(np.eye(4), (len(frames), 1, 1))
    samples = [[] for _ in frames]
    for image in best.images.values():
        if not image.has_pose:
            continue
        i = names[image.name]
        poses[i, :3] = image.cam_from_world().matrix()
        for pt in image.points2D:
            if pt.has_point3D():
                point = best.points3D[pt.point3D_id]
                z = poses[i, 2, :3] @ point.xyz + poses[i, 2, 3]
                if point.error < 1.6 and point.track.length() >= 3 and z > 0:
                    samples[i].append((*(pt.xy - 0.5), z))
    k = frames[0].intrinsics
    if refine_focal:
        focal = float(next(iter(best.cameras.values())).params[0])
        if not 0.35 * max(w, h) < focal < 4 * max(w, h):
            raise ValueError("Ambiguous focal length. Supply calibrated intrinsics")
        k = (focal, focal, (w - 1) / 2, (h - 1) / 2)
    poses = poses @ np.linalg.inv(poses[0])
    poses[0] = np.eye(4)
    if not np.isfinite(poses).all() or np.max(np.linalg.norm(poses[:, :3, 3], axis=1)) < 1e-8:
        raise ValueError("Insufficient camera motion")
    diagnostics = {
        "landmarks": best.num_points3D(),
        "mean_error_px": best.compute_mean_reprojection_error(),
    }
    return poses, k, samples, diagnostics


def _guided_depth(predicted, samples):
    """Align a dense prediction to the sparse reconstruction in its arbitrary units."""
    depth = np.asarray(predicted, float)
    if depth.ndim != 2 or not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError("Use finite positive predictions for every pixel")
    if len(samples) < 12:
        raise ValueError("Insufficient triangulated support for a selected view")
    h, w = depth.shape
    u, v, z = np.asarray(samples).T
    observed = map_coordinates(depth, [v, u], order=1, mode="nearest")
    ratios = np.log(observed / z)
    location = np.median(ratios)
    valid = np.abs(ratios - location) < 0.15
    if valid.sum() < max(9, 0.3 * len(valid)):
        raise ValueError("Predicted depth disagrees with triangulated landmarks")
    # Near a silhouette, two image neighbors may belong to very different
    # surfaces. Include predicted log depth in the neighborhood search.
    weight = 1.2 * max(h, w)
    tree = cKDTree(np.column_stack((u[valid], v[valid], weight * np.log(observed[valid]))))
    step = max(1, round(max(h, w) / 160))
    y, x = np.mgrid[0:h:step, 0:w:step]
    query = np.column_stack([x.ravel(), y.ravel(), weight * np.log(depth[::step, ::step].ravel())])
    dist, idx = tree.query(query, k=9)
    residual = np.median(ratios[valid][idx], axis=1) - location
    # Fall back to the robust per-frame scale far from triangulated points.
    delta = residual * np.exp(-((np.median(dist, axis=1) / (0.17 * max(h, w))) ** 2))
    field = _cv().resize(delta.reshape(y.shape), (w, h))
    scale = float(np.exp(location))
    detail = {
        "samples": int(valid.sum()),
        "scale": scale,
        "median_log_residual": float(np.median(np.abs(ratios - location))),
    }
    return depth * np.exp(-field) / scale, detail


def register_rgb(
    frames, *, predictor, refine_focal=False, baseline=None, anchors=None, distances=None
):
    """Return RGB frames with guided depth, camera registration and scale evidence.

    Use one fixed pinhole camera. By default its supplied intrinsics are locked.
    With refine_focal=True the solver estimates a shared focal length assuming
    square pixels and a centered principal point. All landmarks are temporary.
    """
    frames = tuple(frames)
    if len(frames) < 3 or any(
        f.rgb.shape != frames[0].rgb.shape or f.depth is not None for f in frames
    ):
        raise ValueError("Supply three or more equal-sized RGB frames without sensor depth")
    if not refine_focal and any(f.intrinsics != frames[0].intrinsics for f in frames):
        raise ValueError("Use the same fixed intrinsics for every frame")
    if sum(x is not None for x in (baseline, anchors, distances)) > 1:
        raise ValueError("Choose one scale reference: baseline, depth anchors or measured lengths")
    if baseline is not None and not 0 < baseline < np.inf:
        raise ValueError("Supply a positive baseline in metres")
    poses, k, samples, detail = _bundle(frames, refine_focal)
    depths = []
    views = []
    for frame, points in zip(frames, samples, strict=True):
        prediction = estimate_depth(predictor, frame.rgb, k)
        if np.shape(prediction) != frame.rgb.shape[:2]:
            raise ValueError("Predicted depth must match the full image")
        depth, stats = _guided_depth(prediction, points)
        depths.append(depth)
        views.append(stats)
    estimated = float(np.median([v["scale"] for v in views]))
    scale = estimated
    source = "estimated"
    evidence = {
        "registration": "colmap",
        "depth": "monocular",
        "depth_model": getattr(predictor, "backend", "custom"),
        "intrinsics": "bundle_adjusted" if refine_focal else "supplied",
    }
    if baseline is not None:
        spacing = np.linalg.norm(poses[1, :3, 3])
        if spacing < 1e-8:
            raise ValueError("The first pair must have distinct camera centers")
        scale = float(baseline / spacing)
        source = "baseline"
    elif anchors is not None or distances is not None:
        factor, reference = _reference_scale(depths[0] * estimated, k, anchors, distances)
        scale *= factor
        evidence.update(reference)
        source = next(iter(reference))
    evidence["depth_multiplier"] = scale / estimated
    poses[:, :3, 3] *= scale
    aligned = tuple(
        replace(f, intrinsics=k, depth=d * scale) for f, d in zip(frames, depths, strict=True)
    )
    diagnostics = {"method": "colmap", "views": views, "scale": scale, **detail}
    return aligned, Registration(tuple(poses), (diagnostics,), source), evidence

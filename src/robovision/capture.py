"""Fit a reviewable upright scene to aligned masks and depth."""

import numpy as np
import roboassets as ra
from scipy import ndimage

from .camera import MissingSupport, calibrate, estimate_intrinsics
from .decision import classify
from .image import _read
from .monocular import IndoorDepth, estimate_depth
from .recognition import propose
from .scene import Node, Scene
from .segment import Segmenter
from .spatial import box

# Category-level rigid shapes, distinct from interactive references.
DESIGNS = {"bowl", "cup", "chair", "apple", "plate", "book", "mouse", "vase"}
SUPPORTS = {"table", "dining table", "desk", "countertop"}


def _footprint(points, pixel):
    """Fit robust XY heading and extents, keeping the 180-degree ambiguity explicit."""
    xy = points[:, :2]
    center = np.median(xy, axis=0)
    _, axes = np.linalg.eigh(np.cov((xy - center).T))
    axis = axes[:, -1]
    if axis[0] < 0:
        axis = -axis
    rotation = np.stack((axis, [-axis[1], axis[0]]), axis=1)
    lo, hi = np.percentile((xy - center) @ rotation, [1, 99], axis=0)
    xy_center = center + rotation @ ((lo + hi) / 2)
    size = hi - lo + pixel
    yaw = float(np.arctan2(axis[1], axis[0]))
    return xy_center, size, yaw


def _measure(mask, depth, camera):
    valid = mask & np.isfinite(depth) & (depth > 0)
    if valid.sum() < max(32, mask.sum() * 0.35):
        raise ValueError("insufficient_depth")
    # Ignore a narrow band where color and depth edges often disagree.
    interior = ndimage.binary_erosion(mask, iterations=1) & valid
    v, u = np.nonzero(interior if interior.sum() >= max(32, valid.sum() * 0.65) else valid)
    z = depth[v, u]
    a, b = np.percentile(z, [25, 75])
    pad = max(0.01, 1.5 * (b - a))
    ok = (z >= a - pad) & (z <= b + pad)
    points = camera.unproject(u[ok], v[ok], z[ok])
    if len(points) < 32:
        raise ValueError("insufficient_depth_inliers")
    pixel = float(np.median(z) / min(camera.intrinsics[:2]))
    center, size, angle = _footprint(points, pixel)
    lo, hi = np.percentile(points[:, 2], [0.5, 99.5])
    return (
        center,
        size,
        angle,
        float(lo),
        float(hi),
        pixel,
        len(points),
        float(np.median(points[:, 2])),
    )


def _proxy(size, rgb, fixed):
    height = float(size[2])
    mass = float(np.prod(size) * 300) if not fixed else 0.0
    part = ra.Part(
        "proxy",
        (0, 0, height / 2),
        tuple(size),
        ra.Finish(tuple(rgb)),
        "fixed" if fixed else "body",
        mass,
        mass_source=ra.Reading(mass, reference="box at assumed 300 kg/m3") if not fixed else None,
    )
    return ra.ggg.dumps(ra.Asset("observed_box", (part,)), inline=True)


def _table(size, rgb):
    w, d, h = map(float, size)
    thickness = min(0.035, h * 0.2)
    leg = min(0.05, w * 0.10, d * 0.10)
    finish = ra.Finish(tuple(rgb))
    parts = [ra.Part("top", (0, 0, h - thickness / 2), (w, d, thickness), finish)]
    for i, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        parts.append(
            ra.Part(
                f"leg_{i}",
                (x * (w / 2 - leg), y * (d / 2 - leg), (h - thickness) / 2),
                (leg, leg, h - thickness),
                finish,
            )
        )
    return ra.ggg.dumps(ra.Asset("observed_table", tuple(parts)), inline=True)


def _build_node(
    name, item, rgb, depth, camera, supports, recognizer, snap, *, unanchored=False, scan_all=False
):
    mask = np.asarray(item.mask, bool)
    center, extent, yaw, lo, hi, pixel, count, median_z = _measure(mask, depth, camera)
    tint = np.median(rgb[mask], axis=0)
    label = item.label
    role = item.role or (
        "support"
        if label in SUPPORTS
        else "wall"
        if label == "wall"
        else "container"
        if label in {"bowl", "cup", "mug"}
        else "object"
    )
    evidence = {
        "mask_xyxy": list(item.box),
        "score": float(item.score),
        "depth_points": count,
        "visible_z_m": [lo, hi],
        "visible_span_xy_m": extent.tolist(),
        "yaw_source": "principal_axis_mod_pi",
        "warnings": [],
    }
    if np.any(mask[[0, -1]]) or np.any(mask[:, [0, -1]]):
        evidence["warnings"].append("clipped_mask")
    if extent.min() / extent.max() > 0.82:
        evidence["warnings"].append("ambiguous_yaw")
    short = max(2 * pixel, 0.12 * extent.max())
    if extent.min() < short:
        extent = np.maximum(extent, short)
        evidence["warnings"].append("assumed_hidden_width")
    base = lo
    if unanchored:
        if role in ("support", "wall"):
            raise ValueError("reference_surface")
        evidence["warnings"].append("unanchored")
    elif role in ("support", "wall"):
        if hi <= max(snap, 2 * pixel) or (role == "support" and abs(median_z) <= max(0.015, snap)):
            raise ValueError("coincident_with_ground")
        base = 0.0
        evidence["support"] = "ground"
    else:
        surfaces = [(0.0, "ground")]
        for s in supports:
            surface = box(s.place)
            if surface.contains_xy(center) and surface.top <= hi + snap:
                surfaces.append((surface.top, s.name))
        level, parent = min(surfaces, key=lambda v: abs(lo - v[0]))
        top_only = hi - lo < 2 * pixel and abs(camera.up[2]) > 0.9 and lo >= level
        if top_only:
            evidence["warnings"].append("assumed_support_under_visible_top")
        if (
            top_only
            or abs(lo - level) <= snap
            or (lo >= level and lo - level < extent.min() * 0.55)
        ):
            base = level
            evidence["support"] = parent
        else:
            evidence["warnings"].append("unverified_support")
    height = max(hi - base, 2 * pixel, 0.003)
    if hi - base < 2 * pixel:
        evidence["warnings"].append("unresolved_height")
    xyz = np.r_[center, base]
    size = np.r_[extent, height]
    source = "box_proxy"
    if role == "support":
        data = _table(size, tint)
        source = "assumed_table"
    elif role == "wall":
        data = _proxy(size, tint, True)
        source = "wall_proxy"
    elif scan_all and not item.reference:
        data = _proxy(size, tint, False)
    else:
        reference = item.reference or classify(label, item.score).reference
        design = label if label in DESIGNS and item.score >= 0.90 and reference is None else None
        if reference is not None:
            source = "manual_reference" if item.reference else "detector_reference"
        elif design is not None:
            source = "detector_design"
        elif recognizer is not None:
            ranked = recognizer.rank(rgb, mask=mask)
            evidence["recognition"] = [
                {"label": r.label, "similarity": r.similarity} for r in ranked
            ]
            reference = propose(ranked)
            if reference:
                source = "clip_reference"
        if reference or design:
            spec = {"reference": reference} if reference else {"design": design}
            if design in ("cup", "bowl"):
                spec["fidelity"] = "L1"
            asset = ra.ggg.loads(ra.ggg.recipe(**spec))
            native = np.ptp(asset.bounds, axis=0)
            if native[1] > native[0]:
                yaw -= np.pi / 2
            # Scale from the best observed long extent. The back side may be hidden.
            factor = float(max(size) / max(native))
            if 0.25 <= factor <= 4 and asset.fidelity != "L3":
                data = ra.ggg.recipe(**spec, scale=factor)
                evidence.update(spec, scale=factor)
            else:
                if native[1] > native[0]:
                    yaw += np.pi / 2
                source = "box_proxy"
                evidence["warnings"].append("incompatible_template")
        if source == "box_proxy":
            data = _proxy(size, tint, False)
    evidence["geometry"] = source
    return Node.aligned(name, label, data, xyz, yaw, role=role, evidence=evidence)


def _is_support(item):
    return item.role == "support" or (item.role is None and item.label in SUPPORTS)


def _support_region(mask, depth, camera, snap):
    from scipy.spatial import ConvexHull, QhullError

    v, u = np.nonzero(np.asarray(mask, bool) & np.isfinite(depth) & (depth > 0))
    xyz = camera.unproject(u, v, depth[v, u])
    points = xyz[np.abs(xyz[:, 2]) <= max(snap, 0.015), :2]
    if len(points) < 32:
        raise ValueError("Not enough surface points near the tabletop plane")
    try:
        return ConvexHull(points).equations
    except QhullError as exc:
        raise ValueError("Tabletop points do not span a surface") from exc


def _seat(node, footprint, snap):
    """Tabletop mode assumes each retained object rests directly on the reference plane."""
    from dataclasses import replace

    bounds = node.place.bounds
    xy = bounds.mean(axis=0)[:2]
    base = bounds[0, 2]
    if (
        node.role == "wall"
        or np.any(footprint[:, :2] @ xy + footprint[:, 2] > snap)
        or bounds[1, 2] <= 0
        or abs(base) > max(2 * snap, 0.5 * np.ptp(bounds, axis=0).max())
    ):
        raise ValueError("outside_tabletop")
    if base == 0:
        return node
    evidence = dict(node.evidence, support="ground", tabletop_shift_m=float(-base))
    evidence["warnings"] = [w for w in evidence["warnings"] if w != "unverified_support"]
    evidence["warnings"].append("assumed_tabletop_contact")
    return replace(
        node, translation=tuple(np.asarray(node.translation) - [0, 0, base]), evidence=evidence
    )


def capture(
    image,
    *,
    depth=None,
    instances=None,
    instance_names=None,
    segmenter=None,
    predictor=None,
    recognizer=None,
    kitchen=False,
    room_yaw_rad=None,
    matcher=None,
    intrinsics=None,
    up=None,
    height=None,
    plane_mask=None,
    anchors=None,
    distances=None,
    allow_unanchored=False,
    tabletop=False,
    mesh=False,
    scan_all=False,
    material_estimator=None,
    resolution=48,
    device="cpu",
    snap=None,
):
    """Build an editable object graph. Pass sensor depth in metres or infer indoor depth."""
    if kitchen and (tabletop or mesh or scan_all or allow_unanchored or recognizer is not None):
        raise ValueError("Kitchen assembly requires a ground frame and native geometry")
    if matcher is not None and (not kitchen or not matcher.catalog):
        raise ValueError("Use a design catalog matcher with kitchen=True")
    if scan_all and recognizer is not None:
        raise ValueError("Choose observed meshes or automatic template recognition")
    mesh = mesh or scan_all
    if material_estimator is not None and not mesh:
        raise ValueError("Enable mesh reconstruction to estimate material")
    if mesh:
        from .meshfit import check_mesh, fit_surface

        check_mesh(resolution)
    if snap is None:
        snap = 0.22 if kitchen else 0.03
    if not 0 <= snap < np.inf:
        raise ValueError("Invalid snap tolerance")
    frame = _read(image).convert("RGB")
    rgb = np.asarray(frame)
    if instances is None:
        if kitchen and segmenter is None:
            from .kitchen import LABELS, recover_fixtures

            detector = Segmenter("hybrid", device=device, labels=LABELS)
            instances = recover_fixtures(detector.model, frame, detector(frame), None)
            from .room_fit import detect_structure, merge_structure

            instances = merge_structure(instances, detect_structure(detector.model, frame))
            del detector
        else:
            instances = (segmenter or Segmenter(device=device))(frame)
    instances = list(instances)
    if not instances:
        raise ValueError("No instances detected. Supply foreground masks")
    if instance_names is None:
        instance_names = [f"object_{i:03d}" for i in range(len(instances))]
    if len(instance_names) != len(instances) or len(set(instance_names)) != len(instances):
        raise ValueError("Supply a unique name per instance")
    for item in instances:
        if item.mask.shape != rgb.shape[:2] or not item.mask.any():
            raise ValueError("Use nonempty instance masks aligned to the full RGB image")
        if item.reference and item.reference not in ra.REFERENCES:
            raise ValueError("Unknown reference override")
    predicted = depth is None
    intrinsic_source = None
    if predicted:
        predictor = predictor or IndoorDepth(device=device)
        if intrinsics is None and getattr(predictor, "backend", None) == "da3":
            intrinsics, intrinsic_source = estimate_intrinsics(frame)
        depth = estimate_depth(predictor, frame, intrinsics)
    plane_source = "supplied" if plane_mask is not None else "full_frame"
    if kitchen and plane_mask is None:
        floor = np.ones(rgb.shape[:2], bool)
        floor[: int(0.68 * len(floor))] = False
        for item in instances:
            floor &= ~np.asarray(item.mask, bool)
        if (floor & np.isfinite(depth) & (np.asarray(depth) > 0)).sum() >= 128:
            plane_mask = floor
            plane_source = "lower_background"
    if tabletop and plane_mask is None:
        surfaces = [it for it in instances if _is_support(it)]
        if not surfaces:
            raise ValueError("Tabletop mode needs a visible table or a supplied plane mask")
        plane_mask = max(surfaces, key=lambda it: it.mask.sum()).mask.astype(bool).copy()
        for item in instances:
            if not _is_support(item):
                plane_mask &= ~np.asarray(item.mask, bool)
        plane_source = "detected_tabletop"
    if plane_mask is None:
        remaining = np.ones(rgb.shape[:2], bool)
        for item in instances:
            if not _is_support(item):
                remaining &= ~np.asarray(item.mask, bool)
        if remaining.mean() > 0.12:
            plane_mask = remaining
            plane_source = "background"
        if not predicted and up is not None and height is None and not remaining.all():
            # The floor can occupy more pixels than the table holding the objects.
            # Prefer a band outside the masks, excluding mixed depth near boundaries.
            distance = ndimage.distance_transform_edt(remaining)
            band = (distance > max(2, min(remaining.shape) * 0.006)) & (
                distance <= min(remaining.shape) * 0.065
            )
            if (band & np.isfinite(depth) & (np.asarray(depth) > 0)).sum() >= 128:
                plane_mask = band
                plane_source = "adjacent_background"

    def fit_camera(mask):
        return calibrate(
            frame,
            depth,
            intrinsics=intrinsics,
            up=up,
            height=height,
            plane_mask=mask,
            monocular=predicted,
            anchors=anchors,
            distances=distances,
            allow_unanchored=allow_unanchored and not tabletop and plane_source != "supplied",
        )

    try:
        camera, depth, evidence = fit_camera(plane_mask)
    except MissingSupport:
        if plane_source != "lower_background":
            raise
        from .kitchen import floor_candidates

        floor = floor_candidates(
            depth,
            plane_mask,
            intrinsics if intrinsics is not None else estimate_intrinsics(frame)[0],
        )
        if floor.sum() < 128:
            raise
        camera, depth, evidence = fit_camera(floor)
        plane_source = "horizontal_lower_background"
    if intrinsic_source:
        evidence["intrinsics"] = intrinsic_source
    if predicted:
        evidence["depth_model"] = getattr(predictor, "backend", "custom")
    evidence["plane_mask"] = plane_source
    if mesh:
        evidence["mesh_resolution"] = resolution
    if tabletop:
        evidence["placement"] = "tabletop"
        if not np.any(plane_mask):
            raise ValueError("Tabletop mask is empty")
        footprint = _support_region(plane_mask, depth, camera, snap)
    evidence.update(image_size=list(frame.size), snap_m=snap, skipped=[])
    if kitchen:
        from .kitchen import assemble

        if room_yaw_rad is not None:
            if not np.isfinite(room_yaw_rad):
                raise ValueError("Expected finite kitchen orientation")
            evidence["room_yaw_rad"] = float(room_yaw_rad)
        return assemble(camera, depth, rgb, instances, instance_names, evidence, matcher)
    nodes = []
    supports = []
    ordered = sorted(
        enumerate(instances),
        key=lambda pair: not _is_support(pair[1]),
    )
    for i, item in ordered:
        name = instance_names[i]
        try:
            if tabletop and _is_support(item):
                raise ValueError("reference_surface")
            node = _build_node(
                name,
                item,
                rgb,
                depth,
                camera,
                supports,
                recognizer,
                snap,
                unanchored=evidence.get("unanchored", False),
                scan_all=scan_all,
            )
            if mesh and node.evidence["geometry"] == "box_proxy":
                node = fit_surface(
                    node, item.mask, rgb, depth, camera, resolution, material_estimator
                )
            if tabletop:
                node = _seat(node, footprint, snap)
        except ValueError as error:
            if str(error) not in {
                "coincident_with_ground",
                "insufficient_depth",
                "insufficient_depth_inliers",
                "reference_surface",
                "outside_tabletop",
            }:
                raise
            evidence["skipped"].append({"name": name, "label": item.label, "reason": str(error)})
            continue
        if node.role == "support":
            supports.append(node)
        nodes.append(node)
    return Scene(camera, tuple(nodes), evidence)

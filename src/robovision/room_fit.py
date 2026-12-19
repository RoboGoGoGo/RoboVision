"""Fit kitchen structure to measured mask footprints and visible vertical faces."""

from dataclasses import replace
from itertools import pairwise, product

import numpy as np
import roboassets as ra

from .camera import Camera
from .segment import Instance

ROOM_LABELS = (
    "table,chair,kitchen island,countertop,upper cabinet,lower cabinet,"
    "dishwasher,oven,refrigerator,window,floor"
).split(",")


def _axes(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def detect_structure(model, image):
    rgba = np.asarray(image.convert("RGBA"))
    alpha = rgba[:, :, 3] >= 128
    return model(
        np.where(alpha[:, :, None], rgba[:, :, :3], 255), alpha, 0.20, 192, labels=ROOM_LABELS
    )


def merge_structure(items, extra):
    """Resolve conflicting room and small-object prompts before fitting the floor."""

    def overlap(a, b):
        shared = np.count_nonzero(a.mask & b.mask)
        return shared / max(1, a.mask.sum() + b.mask.sum() - shared)

    floors = [it for it in extra if it.label == "floor" and it.score >= 0.38]
    result = [
        it for it in items if it.label != "countertop" or all(overlap(it, f) < 0.50 for f in floors)
    ]
    for it in extra:
        left, t, r, b = it.box
        width = it.mask.shape[1]
        if it.label == "table" and it.score >= 0.35 and r - left > 0.23 * width:
            conflicts = [
                o
                for o in result
                if o.label in ("dining table", "kitchen island", "countertop")
                and overlap(it, o) > 0.5
            ]
            if any(o.label == "dining table" for o in conflicts):
                continue
            result = [o for o in result if all(o is not c for c in conflicts)]
            result.append(Instance("dining table", it.score, it.mask))
        elif it.label == "countertop" and it.score >= 0.27 and r - left > 1.45 * (b - t):
            if all(overlap(it, f) < 0.4 for f in floors) and all(
                overlap(it, o) < 0.44 for o in result if o.label == "countertop"
            ):
                result.append(it)
        elif it.label in ("upper cabinet", "lower cabinet") and it.score >= 0.31:
            if all(overlap(it, o) < 0.4 for o in result if o.label == "cabinet"):
                result.append(Instance("cabinet", it.score, it.mask))
        elif (
            it.label == "dishwasher"
            and it.score >= 0.30
            and all(
                overlap(it, o) < 0.5
                for o in result
                if o.label in ("dishwasher", "oven", "refrigerator")
            )
        ):
            result.append(it)
    return result


def room_scale(camera, depth, items, evidence):
    """Anchor estimated monocular scale to worktops. Leave supplied metrics intact."""
    if (
        evidence.get("depth") != "monocular"
        or evidence.get("height") != "support_plane"
        or evidence.get("plane_mask") == "supplied"
        or "depth_anchors" in evidence
        or "measured_distances" in evidence
    ):
        return camera, depth
    levels = []
    for it in items:
        if it.label not in ("countertop", "sink", "oven", "kitchen island", "dishwasher"):
            continue
        v, u = np.nonzero(it.mask & np.isfinite(depth) & (depth > 0))
        if len(v) < 80:
            continue
        xyz = camera.unproject(u, v, depth[v, u])
        levels.append(np.percentile(xyz[:, 2], 90))
    if not levels:
        return camera, depth
    z = float(np.median(levels))
    # In close-ups the largest horizontal band can be the worktop itself.
    if -0.20 < z < 0.32 and camera.height_m < 1.1 and len(levels) >= 2:
        shift = 0.9 - z
        evidence["floor_offset_m"] = shift
        return replace(camera, height_m=camera.height_m + shift), depth
    if 0.48 < z < 1.9:
        scale = float(np.clip(0.9 / z, 0.58, 1.45))
        evidence["worktop_scale"] = scale
        return Camera(camera.intrinsics, camera.up, camera.height_m * scale), depth * scale
    return camera, depth


def fixed_design(name, size, color):
    """Fit an all-box fixed template, retaining its individual material and contact parts."""
    asset = ra.load(name)
    factor = np.asarray(size) / np.ptp(asset.bounds, axis=0)
    if asset.joints or any(p.link != "fixed" or len(p.size) != 3 for p in asset.parts):
        raise ValueError("Expected a fixed panel assembly")
    parts = []
    for p in asset.parts:
        surface = p.finish
        if min(p.size[:2]) > 0.18 or name == "plain_wall":
            surface = replace(surface, rgb=tuple(color))
        dims = p.size * factor
        if p.round_axis:
            cross = np.arange(3) != "xyz".index(p.round_axis)
            dims[cross] = min(dims[cross])
        parts.append(
            replace(
                p,
                center=tuple(p.center * factor),
                size=tuple(dims),
                bevel=float(p.bevel * min(factor)),
                finish=surface,
            )
        )
    return replace(asset, parts=tuple(parts))


def storage(width, depth, height, color):
    """Native hinged casework, with each door, handle and hinge independently modeled."""
    if not (0.2 <= width <= 3.6 and 0.24 <= depth <= 1.05 and 0.24 <= height <= 2.4):
        return None
    count = max(1, round(width / 0.52))
    pitch = width / count
    case = ra.create(
        "cabinet",
        width=float(np.clip(pitch, 0.35, 1.25)),
        depth=float(np.clip(depth - 0.054, 0.32, 1)),
        height=max(0.40, float(height)),
        color=color,
    )
    factor = np.array([pitch, depth, height]) / np.ptp(case.bounds, axis=0)
    parts, joints = [], []
    for i in range(count):
        delta = np.array([(i - (count - 1) / 2) * pitch, 0, 0])

        def position(value, delta=delta):
            return tuple(value * factor + delta)

        for p in case.parts:
            size = (
                p.size * factor
                if len(p.size) == 3
                else p.size * np.array([min(factor[:2]), factor[2]])
            )
            finish = p.finish
            if p.name in ("cap", "base", "plinth", "back", "left", "right") or p.name.startswith(
                ("door_panel", "door_stile", "door_rail")
            ):
                finish = replace(
                    finish, rgb=tuple(np.array(color) * (0.65 if p.name == "plinth" else 1))
                )
            parts.append(
                replace(
                    p,
                    name=f"unit{i}_{p.name}",
                    link=p.link if p.link == "fixed" else f"unit{i}_{p.link}",
                    center=position(p.center),
                    size=tuple(size),
                    finish=finish,
                    bevel=float(p.bevel * min(factor)),
                    mass=float(p.mass * np.prod(factor)),
                    mass_source=None,
                )
            )
        for joint in case.joints:
            joints.append(
                replace(
                    joint,
                    name=f"unit{i}_{joint.name}",
                    handle=position(joint.handle),
                    pivot=position(joint.pivot),
                )
            )
    return ra.Asset("cabinet", tuple(parts), tuple(joints))


def projected_box(camera, node):
    """Screen extent of the placed asset's oriented bounds, including hidden faces."""
    place = node.place
    corners = np.array(list(product(*place.asset.bounds.T)))
    xyz = corners @ place.root[:3, :3].T + place.root[:3, 3]
    if np.min((xyz - [0, 0, camera.height_m]) @ camera.basis[:, 2]) <= 0:
        return None
    uv = camera.project(xyz)
    return np.r_[uv.min(0), uv.max(0)]


def agreement(camera, node, size):
    observed = node.evidence.get("mask_xyxy")
    if not observed:
        return None
    bounds = projected_box(camera, node)
    if bounds is None:
        return 0.0
    bounds = np.clip(bounds, 0, [*size, *size])
    a, b = np.asarray(observed), bounds
    overlap = np.prod(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])))
    return round(
        float(overlap / max(1, np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - overlap)), 4
    )


def fit_top(o, depth, camera, yaw):
    """Fit a horizontal rectangle from the visible top, ignoring legs and lower panels."""
    v, u = np.nonzero(o.item.mask & np.isfinite(depth) & (depth > 0))
    pts = camera.unproject(u, v, depth[v, u])
    z = np.percentile(pts[:, 2], 90)
    top = pts[np.abs(pts[:, 2] - z) < 0.065, :2]
    if len(top) < 64:
        return
    # Fit the surface in its own frame. A table need not be parallel to the wall.
    if o.label == "kitchen island":
        along = top @ _axes(yaw)
        lo, hi = np.percentile(along, [3, 97], axis=0)
        width = max(0.4, min(hi[0] - lo[0], o.width * 1.2))
        span = np.array([width, np.clip(hi[1] - lo[1], 0.6, 1.05)])
        center = (lo + hi) / 2
        center[1] = lo[1] + span[1] / 2
        return _axes(yaw) @ center, span, yaw, float(z)
    angles = yaw + np.linspace(-np.pi / 4, np.pi / 4, 31)
    sample = top[:: max(1, len(top) // 1000)]
    local = sample @ np.stack([_axes(a) for a in angles])
    lo, hi = np.percentile(local, [1, 99], axis=1)
    score = np.prod(hi - lo, axis=1) * (1 + 0.10 * abs(angles - yaw))
    i = score.argmin()
    span = hi[i] - lo[i]
    if min(span) < 0.24 or max(span) > 4.5:
        return
    angle = angles[i]
    if span[1] > span[0]:
        angle += np.pi / 2
        span = span[::-1]
    center = _axes(angles[i]) @ ((lo[i] + hi[i]) / 2)
    return center, span, angle, float(z)


def cabinet_face(o, camera, angle, front):
    """Intersect the silhouette sides with the run's front plane in world space."""
    x, t, r, b = o.item.box
    u = np.array([x, r])
    rays = camera.unproject(u, (t + b) / 2, 1)[:, :2] @ _axes(angle)
    if min(rays[:, 1]) <= 0.045:
        return None
    edges = rays[:, 0] * front / rays[:, 1]
    if not 0.12 < abs(edges[1] - edges[0]) < max(o.span[0] * 1.65, 0.45):
        return None
    return float(edges.mean()), float(abs(edges[1] - edges[0]))


def room_yaw(rgb, camera, estimate):
    """Vote on orthogonal room directions using long image lines and estimated gravity."""
    try:
        import cv2
    except ImportError:
        return estimate
    lines = cv2.createLineSegmentDetector().detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))[0]
    if lines is None:
        return estimate
    lines = lines.reshape(-1, 2, 2)
    delta = lines[:, 0] - lines[:, 1]
    length = np.linalg.norm(delta, axis=1)
    keep = (length > 0.07 * max(rgb.shape)) & (abs(delta[:, 1]) < abs(delta[:, 0]))
    if keep.sum() < 4:
        return estimate
    lines = lines[keep]
    world = camera.unproject(lines[:, :, 0], lines[:, :, 1], 1) - [0, 0, camera.height_m]
    n = np.cross(world[:, 0], world[:, 1])
    angles = np.arctan2(-n[:, 0], n[:, 1])
    weights = length[keep] ** 1.5 * np.minimum(1, np.abs(world[:, :, 2].mean(axis=1)) * 10)
    trials = np.linspace(-np.pi / 4, np.pi / 4, 161)
    residual = np.angle(np.exp(4j * (angles[None, :] - trials[:, None]))) / 4
    votes = np.exp(-((residual / 0.095) ** 2)) @ weights
    return float(trials[votes.argmax()]) if votes.max() > 0.30 * weights.sum() else estimate


def undercounter_bays(nodes, camera, depth, rgb):
    """Complete a measured front between adjacent bases without guessing appliance type."""
    from .scene import Node
    from .spatial import box

    used = {node.name for node in nodes}
    for slab in nodes:
        if slab.label != "countertop":
            continue
        bounds = box(slab.place)
        if not 0.55 < bounds.bottom < 1.2:
            continue
        bases = []
        for n in nodes:
            if n.label != "cabinet" or abs(np.sin(n.yaw - slab.yaw)) > 0.01:
                continue
            other = box(n.place)
            x, y = (other.center[:2] - bounds.center[:2]) @ bounds.rotation
            if abs(y) < 0.12 and abs(other.top - bounds.bottom) < 0.01 and other.bottom < 0.01:
                bases.append((x - other.half[0], x + other.half[0]))
        bases.sort()
        for (_, left), (right, _) in pairwise(bases):
            width = right - left
            if not 0.32 < width < 0.98 or max(abs(left), abs(right)) > bounds.half[0] + 0.02:
                continue
            h = bounds.bottom
            x, z = np.meshgrid(
                np.linspace(left + 0.06, right - 0.06, 12), np.linspace(0.14, h - 0.09, 12)
            )
            local = np.stack((x.ravel(), np.full(x.size, -0.30)), axis=1)
            points = np.column_stack((bounds.center[:2] + local @ bounds.rotation.T, z.ravel()))
            expected = (points - [0, 0, camera.height_m]) @ camera.basis[:, 2]
            if min(expected) <= 0:
                continue
            u, v = np.rint(camera.project(points)).astype(int).T
            valid = (u >= 0) & (v >= 0) & (u < depth.shape[1]) & (v < depth.shape[0])
            u, v = u[valid], v[valid]
            # Monocular depth can have a local bias. Measure the offset on both
            # cabinet fronts beside the opening, independently of the gap.
            bias = 0.0
            for edge in (left - 0.08, right + 0.08):
                xy = bounds.center[:2] + bounds.rotation @ [edge, -0.30]
                ref = np.column_stack((np.tile(xy, (len(z), 1)), z[:, 0]))
                ref_depth = (ref - [0, 0, camera.height_m]) @ camera.basis[:, 2]
                if min(ref_depth) <= 0:
                    break
                a, b = np.rint(camera.project(ref)).astype(int).T
                if min(a) < 0 or min(b) < 0 or max(a) >= depth.shape[1] or max(b) >= depth.shape[0]:
                    break
                offset = np.median(depth[b, a] - ref_depth)
                if not np.isfinite(offset) or abs(offset) > 0.12 * np.mean(ref_depth):
                    break
                bias += 0.5 * offset
            else:
                expected = expected + bias
            near = np.abs(depth[v, u] - expected[valid]) < 0.12
            if near.sum() < 0.60 * points.shape[0]:
                continue
            color = tuple(np.median(rgb[v[near], u[near]], axis=0))
            center = bounds.center[:2] + bounds.rotation @ [(left + right) / 2, 0]
            panel = ra.Part(
                "front", (0, 0, h / 2), (width - 0.006, 0.60, h), ra.Finish(color), bevel=0.005
            )
            data = ra.ggg.dumps(ra.Asset("base_unit", (panel,)), inline=True)
            name = f"base_{slab.name}"
            while name in used:
                name += "_"
            unit = Node.aligned(
                name,
                "undercounter unit",
                data,
                (*center, 0),
                slab.yaw,
                role="support",
                evidence={
                    "geometry": "inferred",
                    "support": "ground",
                    "depth_points": int(near.sum()),
                },
            )
            if all(min(box(unit.place).overlap(box(n.place))) <= 0.002 for n in nodes):
                used.add(name)
                yield unit


def slab_height(o, camera, axes, back):
    """Align a thin slab to its observed band after snapping its back to the wall."""
    x, y = o.xy @ axes
    if back is None or abs(y - back) >= 1 or not 0.65 < o.high < 1.15:
        return o.high
    width = max(0.12, min(o.span[0], o.width * 1.3))
    points = np.array(
        list(product((x - width / 2, x + width / 2), (back - 0.64, back), (-0.04, 0)))
    )
    points[:, :2] = points[:, :2] @ axes.T
    levels = o.high + np.arange(-14, 15) * 0.01
    candidates = points[None, :, :] + np.column_stack((levels * 0, levels * 0, levels))[:, None, :]
    try:
        v = camera.project(candidates)[:, :, 1]
    except ValueError:
        return o.high
    _, t, _, b = o.item.box
    if b >= o.item.mask.shape[0]:
        return o.high
    error = np.abs(v.min(axis=1) - t) + np.abs(v.max(axis=1) - b)
    # Penalize large deviations from the metric depth measurement.
    loss = error + np.abs(levels - o.high) * 40
    return float(levels[loss.argmin()])

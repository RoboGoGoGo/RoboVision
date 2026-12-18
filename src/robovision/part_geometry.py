"""Rebuild simulation parts from measured motion and disjoint face footprints."""

from dataclasses import replace

import numpy as np
import roboassets as ra

from .dial_geometry import dial_boxes, dial_link
from .face_capture import Face
from .indicators import compile_responses, signal_driver
from .panel_discovery import _tray_voids, tray_depth, tray_front
from .part_boxes import check_fields, check_sweep, cut, pieces, source_boxes


def _tiles(mask):
    """Group identical horizontal runs in adjacent rows into disjoint rectangles."""
    previous = {}
    for row, values in enumerate(mask):
        edges = np.flatnonzero(np.diff(np.r_[False, values, False]))
        current = {}
        for left, right in edges.reshape(-1, 2):
            key = left, right
            current[key] = previous.pop(key, row)
        for (left, right), top in previous.items():
            yield left, top, right, row
        previous = current
    for (left, right), top in previous.items():
        yield left, top, right, len(mask)


def footprint(face, mask):
    """Approximate an observed region on a bounded grid, retaining nonconvex features."""
    v, u = np.nonzero(mask)
    x, y = u.min(), v.min()
    patch = mask[y : v.max() + 1, x : u.max() + 1]
    if patch.mean() >= 0.94:
        return [face.rectangle(mask)[:, face.side].tolist()], float(patch.mean())
    # Compare the reconstructed outline at the original resolution.
    for resolution in (16, 12, 8, 6):
        scale = np.minimum(patch.shape, resolution)
        rows, cols = [
            np.rint(np.linspace(0, n, k + 1)).astype(int)
            for n, k in zip(patch.shape, scale, strict=True)
        ]
        total = np.add.reduceat(np.add.reduceat(patch, rows[:-1], axis=0), cols[:-1], axis=1)
        occupancy = total >= 0.5 * np.outer(np.diff(rows), np.diff(cols))
        tiles = list(_tiles(occupancy))
        if len(tiles) > 14:
            continue
        raster = np.repeat(np.repeat(occupancy, np.diff(rows), axis=0), np.diff(cols), axis=1)
        iou = float((raster & patch).sum() / (raster | patch).sum())
        if iou < 0.8:
            continue
        rectangles = []
        for left, top, right, bottom in tiles:
            lo = face.point(x + cols[left] - 0.5, y + rows[bottom] - 0.5)[face.side]
            hi = face.point(x + cols[right] - 0.5, y + rows[top] - 0.5)[face.side]
            rectangles.append([lo.tolist(), hi.tolist()])
        return rectangles, iou
    raise ValueError("Footprint too complex for a compact set of collision boxes")


def _check_control(data, face):
    check_fields(
        data,
        ("kind", "footprint_m", "positions", "fit"),
        ("mass_kg", "rgb", "hinge", "dial", "surface_m", "grip_m", "grip_rgb"),
    )
    if data["kind"] not in ("slide", "push", "tray", "hinge", "dial") or any(
        (key in data) != (data["kind"] == key) for key in ("dial", "hinge")
    ):
        raise ValueError("Unknown control geometry")
    fit = data["fit"]
    check_fields(fit, ("residual_m", "coverage", "outline_iou", "cells"))
    if (
        any(
            type(fit[k]) not in (int, float) or not 0 <= fit[k] <= 1
            for k in ("coverage", "outline_iou")
        )
        or type(fit["residual_m"]) not in (int, float)
        or not 0 <= fit["residual_m"] < np.inf
        or type(fit["cells"]) is not int
        or fit["cells"] < 1
    ):
        raise ValueError("Invalid fitted control evidence")
    q = data["positions"]
    if not isinstance(q, list) or any(
        v is not None and (type(v) not in (int, float) or not 0 <= v < np.inf) for v in q
    ):
        raise ValueError("Use nonnegative finite joint coordinates or null")
    actual = [v for v in q if v is not None]
    if len(actual) < 5 or q[0] != 0 or max(actual) <= 0:
        raise ValueError("Use at least five observations starting from rest with positive travel")
    regions = np.asarray(data["footprint_m"], float)
    if (
        regions.ndim != 3
        or regions.shape[1:] != (2, 2)
        or not 1 <= len(regions) <= 16
        or not np.isfinite(regions).all()
        or (regions[:, 1] - regions[:, 0] < 1e-5).any()
        or (regions[:, 0] < face.bounds[0, face.side] - 1e-8).any()
        or (regions[:, 1] > face.bounds[1, face.side] + 1e-8).any()
    ):
        raise ValueError("Control footprint must fit the selected face")
    if "grip_rgb" in data and "grip_m" not in data:
        raise ValueError("A grip color requires a measured tray grip")
    if "grip_m" in data:
        grip = np.asarray(data["grip_m"], float)
        if (
            data["kind"] != "tray"
            or grip.shape != (3,)
            or not np.isfinite(grip).all()
            or not np.all((face.bounds[0] - 1e-8 <= grip) & (grip <= face.bounds[1] + 1e-8))
            or not np.all((regions[0, 0] < grip[face.side]) & (grip[face.side] < regions[0, 1]))
        ):
            raise ValueError("A measured grip must be inside one tray front")
    return float(max(actual)), regions


def _extrude(face, regions, travel, kind, surface, panel):
    front = int(face.sign > 0)
    n = face.normal
    depth = face.span[n]
    short = min(regions[:, 1].max(axis=0) - regions[:, 0].min(axis=0))
    # Only the silhouette and motion were measured. The hidden section is a prior.
    thickness = min(0.15 * short, 0.1 * depth)
    if kind == "push":
        # Extend the measured cap into the socket so a glove or probe
        # makes contact above the case. Hidden stem length is a prior.
        rise = face.sign * (surface - panel)
        thickness = max(thickness, rise + min(0.08 * short, 0.05 * depth))
    if kind == "tray":
        if n == 2 or len(regions) != 1 or not 0.15 <= travel / depth <= 0.95:
            raise ValueError("Use one rectangular tray with a plausible horizontal stroke")
        thickness = tray_depth(depth, travel)
    elif travel > depth:
        raise ValueError("Stroke exceeds housing depth")
    rear_gap = travel + 0.001 if kind == "push" else 0
    if thickness + rear_gap + face.sign * (face.front - surface) >= depth:
        raise ValueError("Insufficient backing material behind the control")
    for region in regions:
        box = face.bounds.copy()
        box[:, face.side] = region
        box[front, n] = surface
        box[1 - front, n] = surface - face.sign * thickness
        envelope = box.copy()
        envelope[front, n] = face.front
        envelope[1 - front, n] -= face.sign * rear_gap
        yield box, envelope


def _remove(boxes, face, regions, travel, data, occupied, panel):
    kind = data["kind"]
    moving = []
    if kind == "hinge":
        envelope, solids = _door_boxes(face, regions, travel, data["hinge"])
        segments = [(solids[0], envelope)]
    elif kind == "dial":
        envelope, solids = dial_boxes(face, regions, travel, data["dial"])
        segments = [(solids[0], envelope)]
    else:
        surface = data.get("surface_m", float(face.front))
        segments = _extrude(face, regions, travel, kind, surface, panel)
    for shape, envelope in segments:
        a, b = envelope
        if any(np.all(np.minimum(hi, b) - np.maximum(lo, a) > 1e-8) for lo, hi in occupied):
            raise ValueError("Overlapping control footprints")
        occupied.append(envelope)
        boxes, section = cut(boxes, envelope)
        if kind == "dial":
            finish = max(section, key=lambda s: np.prod(s[0][1] - s[0][0]))[1]
            moving.extend((b, finish) for b in solids)
            continue
        if kind == "hinge":
            for solid in solids:
                _, group = cut(section, solid)
                moving.extend(group)
            continue
        if kind == "push":
            _, section = cut(section, shape)
        if kind == "tray":
            handle = shape.mean(axis=0)
            handle[face.normal] = face.front
            handle = np.asarray(data.get("grip_m", handle))
            for void in _tray_voids(shape, face.normal, int(face.sign > 0), handle):
                section, _ = cut(section, void)
        moving.extend(section)
        if len(moving) + len(boxes) > 256:
            raise ValueError("Simplify the footprints to at most 256 boxes")
    return boxes, moving


def _link(name, data, face, group, material, travel):
    volume = sum(np.prod(hi - lo) for (lo, hi), _ in group)
    mass = data.get("mass_kg", float(material.mass * volume / np.prod(face.span)))
    if type(mass) not in (float, int) or not 0 < mass < np.inf:
        raise ValueError("Supply a positive mass_kg for a control on a fixed scan")
    for key in ("rgb", "grip_rgb"):
        if key not in data:
            continue
        color = data[key]
        if (
            not isinstance(color, list)
            or len(color) != 3
            or any(type(x) is not int or not 0 <= x <= 255 for x in color)
        ):
            raise ValueError("Use a three-channel color in [0,255]")
        if key == "rgb":
            group = [(b, replace(f, rgb=tuple(color))) for b, f in group]
        else:
            _, fascia = tray_front(face, data)
            group = [
                (
                    b,
                    replace(f, rgb=tuple(color))
                    if face.sign * (b[:, face.normal].mean() - fascia) > 1e-8
                    else f,
                )
                for b, f in group
            ]
    parts = list(pieces(group, name, mass, material))
    kind = data["kind"]
    if kind == "dial":
        return dial_link(name, face, travel, data["dial"], parts)
    push = kind == "push"
    axis = -face.outward if push else face.outward

    def surface(p):
        return face.sign * p.center[face.normal] + p.half[face.normal]

    front = max(map(surface, parts))
    candidates = [p for p in parts if surface(p) >= front - 1e-7]
    host = max(candidates, key=lambda p: np.prod(p.half[face.side]))
    offset = face.outward if kind != "tray" else np.zeros(3)
    actions = ("press",) if push else ("grasp", "pull", "push")
    pivot = None
    if kind == "hinge":
        detail = data["hinge"]
        axis = np.asarray(detail["axis"])
        pivot = tuple(detail["pivot_m"])
        actions = ("grasp", "pull", "close")
        if "grip_bounds_m" in detail:
            offset = np.zeros(3)
        else:
            offset = face.outward + 0.8 * np.cross(face.outward, axis)
    if "grip_m" in data:
        grip = np.asarray(data["grip_m"])
        for part in candidates:
            local = (grip - part.center) / part.half
            if np.max(abs(local)) <= 1 + 1e-7:
                offset = np.clip(local, -1, 1)
                host = part
                break
        else:
            raise ValueError("Measured grip misses the tray pull")
    handle = np.array(host.center) + offset * host.half
    joint = ra.Joint(
        name, tuple(axis), travel, tuple(handle), pivot=pivot, damping=0.35 if pivot else 2.0
    )
    site = ra.Site(name, host.name, actions, tuple(offset))
    return parts, joint, site


def compile_controls(source, spec):
    """Compile a portable parts/2 plan, including plans edited after discovery."""
    check_fields(spec, ("asset_sha256", "face", "controls"), ("responses", "behavior", "panel_m"))
    if spec["face"] not in ("-x", "+x", "-y", "+y", "-z", "+z"):
        raise ValueError("Unknown scan face")
    face = Face(source.bounds, spec["face"], ())
    controls = spec["controls"]
    if not isinstance(controls, dict) or not 1 <= len(controls) <= 16:
        raise ValueError("Use 1 to 16 controls per object")
    panel = spec.get("panel_m", float(face.front))
    if (
        type(panel) not in (int, float)
        or not 0 <= face.sign * (face.front - panel) < 0.4 * face.span[face.normal]
    ):
        raise ValueError("Invalid control panel depth")
    boxes, material = source_boxes(source)
    parts, joints, sites, occupied = [], [], [], []
    observed = {}
    lengths = set()
    sources = set()
    # The same plan must reproduce identical GGG bytes after JSON key reordering.
    for name, data in sorted(controls.items()):
        travel, regions = _check_control(data, face)
        if "panel_m" in spec and data["kind"] not in ("dial", "push"):
            if (
                data["kind"] != "tray"
                or "grip_m" not in data
                or abs(tray_front(face, data)[1] - panel) > 1e-6
            ):
                raise ValueError("A recessed panel needs pushes, dials or a flush tray front")
        if "surface_m" in data and (
            data["kind"] != "push"
            or "panel_m" not in spec
            or type(data["surface_m"]) not in (int, float)
            or not 0
            <= face.sign * (data["surface_m"] - panel)
            <= face.sign * (face.front - panel) + 1e-8
        ):
            raise ValueError("Button must sit on or above the measured panel")
        lengths.add(len(data["positions"]))
        boxes, group = _remove(boxes, face, regions, travel, data, occupied, panel)
        moving, joint, site = _link(name, data, face, group, material, travel)
        if len(parts) + len(moving) + len(boxes) > 256:
            raise ValueError("Simplify the footprints to at most 256 boxes")
        parts.extend(moving)
        joints.append(joint)
        sites.append(site)
        mass_source = "supplied" if "mass_kg" in data else "proxy_density"
        sources.add(mass_source)
        observed[name] = {
            "kind": data["kind"],
            "fit": data["fit"],
            "moving_boxes": sum(p.collision for p in moving),
            "mass_kg": sum(p.mass for p in moving),
            "mass_source": mass_source,
            "samples": sum(v is not None for v in data["positions"]),
        }
    if "panel_m" in spec:
        axis = face.normal
        front = int(face.sign > 0)
        trimmed = []
        for box, finish in boxes:
            if face.sign * (box[front, axis] - panel) > 0:
                box = box.copy()
                box[front, axis] = panel
            if box[1, axis] - box[0, axis] > 1e-7:
                trimmed.append((box, finish))
        boxes = trimmed
    if len(lengths) != 1 or not boxes:
        raise ValueError("Controls need a shared timeline and fixed housing")
    parts.extend(pieces(boxes, "fixed", 0, material))
    extra = {"panel_m": panel} if "panel_m" in spec else {}
    if "responses" in spec:
        indicators, output_sites, extra["responses"] = compile_responses(
            face, controls, spec["responses"], panel=panel
        )
        parts.extend(indicators)
        sites.extend(output_sites)
    behavior = spec.get("behavior")
    if "behavior" in spec:
        if behavior != "signal" or signal_driver(controls, extra.get("responses", {})) != "control":
            raise ValueError("Use signal with a checked push named control")
        extra["behavior_prior"] = "signal"
    asset = ra.Asset(
        "observed_fixture", tuple(parts), tuple(joints), sites=tuple(sites), behavior=behavior
    )
    check_sweep(asset)
    return asset, {
        **extra,
        "geometry": "motion_footprints",
        "face": face.name,
        "mass_source": next(iter(sources)) if len(sources) == 1 else "mixed",
        "dynamics_source": "default",
        "motion": observed,
        "self_clearance_samples": 64,
    }


def _door_boxes(face, regions, travel, detail):
    """Carve a rectangular leaf, the hinge and latch reveals and an optional interior."""
    check_fields(detail, ("axis", "pivot_m", "surface_m", "hollow"), ("grip_bounds_m",))
    if len(regions) != 1 or type(detail["hollow"]) is not bool or travel > np.pi / 2:
        raise ValueError("Use one rectangular door with at most a quarter turn")
    axis = np.asarray(detail["axis"], float)
    pivot = np.asarray(detail["pivot_m"], float)
    n = face.normal
    front = int(face.sign > 0)
    surface = detail["surface_m"]
    if (
        axis.shape != (3,)
        or pivot.shape != (3,)
        or not np.isfinite([axis, pivot]).all()
        or axis[n] != 0
        or not np.array_equal(np.sort(abs(axis)), [0, 0, 1])
        or type(surface) not in (float, int)
        or not np.isfinite(surface)
        or not face.bounds[0, n] - 1e-7 <= surface <= face.bounds[1, n] + 1e-7
    ):
        raise ValueError("Invalid hinge axis, pivot or surface")
    direction = np.cross(face.outward, axis)
    k = int(np.argmax(abs(direction)))
    near = int(direction[k] < 0)
    shape = face.bounds.copy()
    shape[:, face.side] = regions[0]
    width = np.ptp(shape[:, k])
    if abs(pivot[k] - shape[near, k]) > 0.12 * width:
        raise ValueError("Hinge pivot must lie on a panel edge")
    shape[near, k] = np.clip(pivot[k], *face.bounds[:, k])
    rise = face.sign * (surface - pivot[n])
    thickness = max(0.045 * width, rise + 0.008 * width)
    shape[front, n] = surface
    shape[1 - front, n] = surface - face.sign * thickness
    if thickness > 0.35 * face.span[n] or abs(rise) > 0.2 * width or np.ptp(shape[:, n]) < 0.0001:
        raise ValueError("Hinge offset exceeds the available depth")
    envelope = shape.copy()
    envelope[front, n] = face.front
    envelope[1 - front, n] = shape[1 - front, n] - face.sign * 0.0005
    if detail["hollow"]:
        envelope[1 - front, n] = face.front - face.sign * face.span[n] * 0.94
    if np.any(envelope[0] < face.bounds[0] - 1e-7) or np.any(envelope[1] > face.bounds[1] + 1e-7):
        raise ValueError("Door or cavity extends behind the housing")
    # Clearance inside the housing is bounded by the corner radius at each end.
    width = abs(shape[1 - near, k] - pivot[k])
    envelope[near, k] -= direction[k] * (max(rise, 0) + 0.0005)
    envelope[1 - near, k] += direction[k] * (np.hypot(width, thickness - rise) - width + 0.0005)
    solids = [shape]
    if "grip_bounds_m" in detail:
        grip = np.asarray(detail["grip_bounds_m"], float)
        if (
            grip.shape != (2, 3)
            or not np.isfinite(grip).all()
            or np.any(grip[0] >= grip[1])
            or np.any(grip[0] < np.minimum(shape[0], envelope[0]) - 1e-7)
            or np.any(grip[1] > np.maximum(shape[1], envelope[1]) + 1e-7)
            or face.sign * (grip[1 - front, n] - surface) <= 0
            or np.any(grip[0, face.side] < shape[0, face.side])
            or np.any(grip[1, face.side] > shape[1, face.side])
        ):
            raise ValueError("Grip must be above the moving front")
        solids.append(grip)
        # Two inferred mounts between the measured grip and panel.
        long = face.side[int(np.argmax(np.ptp(grip[:, face.side], axis=0)))]
        for end in (0, 1):
            mount = grip.copy()
            mount[front, n] = grip[1 - front, n]
            mount[1 - front, n] = surface
            mount[1 - end, long] = grip[end, long] + (1 - 2 * end) * 0.15 * np.ptp(grip[:, long])
            solids.append(mount)
    return envelope, solids

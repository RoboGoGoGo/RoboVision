"""Rebuild simulation parts from measured motion and disjoint face footprints."""

from dataclasses import replace

import numpy as np
import roboassets as ra

from .face_capture import Face
from .panel_discovery import _tray_voids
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
    check_fields(data, ("kind", "footprint_m", "positions", "fit"), ("mass_kg", "rgb"))
    if data["kind"] not in ("slide", "push", "tray"):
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
    return float(max(actual)), regions


def _extrude(face, regions, travel, kind):
    front = int(face.sign > 0)
    n = face.normal
    depth = face.span[n]
    short = min(regions[:, 1].max(axis=0) - regions[:, 0].min(axis=0))
    # Only the silhouette and motion were measured. The hidden section is a prior.
    thickness = min(0.15 * short, 0.1 * depth)
    if kind == "tray":
        if n == 2 or len(regions) != 1 or not 0.15 <= travel / depth <= 0.95:
            raise ValueError("Use one rectangular tray with a plausible horizontal stroke")
        thickness = min(0.94 * depth, max(0.65 * depth, 1.25 * travel))
    elif travel > depth:
        raise ValueError("Stroke exceeds housing depth")
    rear_gap = travel + 0.001 if kind == "push" else 0
    if thickness + rear_gap >= depth:
        raise ValueError("Insufficient backing material behind the control")
    for region in regions:
        box = face.bounds.copy()
        box[:, face.side] = region
        box[1 - front, n] = face.front - face.sign * thickness
        envelope = box.copy()
        envelope[1 - front, n] -= face.sign * rear_gap
        yield box, envelope


def _remove(boxes, face, regions, travel, kind, occupied):
    moving = []
    for shape, envelope in _extrude(face, regions, travel, kind):
        a, b = envelope
        if any(np.all(np.minimum(hi, b) - np.maximum(lo, a) > 1e-8) for lo, hi in occupied):
            raise ValueError("Overlapping control footprints")
        occupied.append(envelope)
        boxes, section = cut(boxes, envelope)
        if kind == "push":
            _, section = cut(section, shape)
        if kind == "tray":
            handle = shape.mean(axis=0)
            handle[face.normal] = face.front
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
    if "rgb" in data:
        color = data["rgb"]
        if (
            not isinstance(color, list)
            or len(color) != 3
            or any(type(x) is not int or not 0 <= x <= 255 for x in color)
        ):
            raise ValueError("Use a three-channel color in [0,255]")
        group = [(b, replace(f, rgb=tuple(color))) for b, f in group]
    parts = list(pieces(group, name, mass, material))
    kind = data["kind"]
    push = kind == "push"
    axis = -face.outward if push else face.outward

    def surface(p):
        return face.sign * p.center[face.normal] + p.half[face.normal]

    front = max(map(surface, parts))
    candidates = [p for p in parts if surface(p) >= front - 1e-7]
    host = max(candidates, key=lambda p: np.prod(p.half[face.side]))
    offset = face.outward if kind != "tray" else np.zeros(3)
    handle = np.array(host.center) + offset * host.half
    actions = ("press",) if push else ("grasp", "pull", "push")
    joint = ra.Joint(name, tuple(axis), travel, tuple(handle))
    site = ra.Site(name, host.name, actions, tuple(offset))
    return parts, joint, site


def compile_controls(source, spec):
    """Compile a portable parts/2 plan, including plans edited after discovery."""
    check_fields(spec, ("asset_sha256", "face", "controls"))
    if spec["face"] not in ("-x", "+x", "-y", "+y", "-z", "+z"):
        raise ValueError("Unknown scan face")
    face = Face(source.bounds, spec["face"], ())
    controls = spec["controls"]
    if not isinstance(controls, dict) or not 1 <= len(controls) <= 16:
        raise ValueError("Use 1 to 16 controls per object")
    boxes, material = source_boxes(source)
    parts, joints, sites, occupied = [], [], [], []
    observed = {}
    lengths = set()
    sources = set()
    # The same plan must reproduce identical GGG bytes after JSON key reordering.
    for name, data in sorted(controls.items()):
        travel, regions = _check_control(data, face)
        lengths.add(len(data["positions"]))
        boxes, group = _remove(boxes, face, regions, travel, data["kind"], occupied)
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
            "moving_boxes": len(moving),
            "mass_kg": sum(p.mass for p in moving),
            "mass_source": mass_source,
            "samples": sum(v is not None for v in data["positions"]),
        }
    if len(lengths) != 1 or not boxes:
        raise ValueError("Controls need a shared timeline and fixed housing")
    parts.extend(pieces(boxes, "fixed", 0, material))
    asset = ra.Asset("observed_fixture", tuple(parts), tuple(joints), sites=tuple(sites))
    check_sweep(asset)
    return asset, {
        "geometry": "motion_footprints",
        "face": face.name,
        "mass_source": next(iter(sources)) if len(sources) == 1 else "mixed",
        "dynamics_source": "default",
        "motion": observed,
        "self_clearance_samples": 64,
    }

"""Validated box operations shared by reviewed and discovered mechanisms."""

import numpy as np
import roboassets as ra


def check_fields(doc, required, optional=()):
    if not isinstance(doc, dict) or not set(required) <= doc.keys() <= set(required) | set(
        optional
    ):
        raise ValueError(f"Expected {required} with optional fields {optional}")


def _partition(box, region):
    """Clip one rectangle or box into disjoint pieces outside the cut."""
    lo, hi = box.copy()
    a, b = np.maximum(lo, region[0]), np.minimum(hi, region[1])
    if np.any(b - a < 1e-8):
        return [box], None
    pieces = []
    for k in range(len(lo)):
        if a[k] - lo[k] > 1e-8:
            slab = np.array([lo, hi])
            slab[1, k] = lo[k] = a[k]
            pieces.append(slab)
        if hi[k] - b[k] > 1e-8:
            slab = np.array([lo, hi])
            slab[0, k] = hi[k] = b[k]
            pieces.append(slab)
    return pieces, np.array([a, b])


def cut(boxes, bounds):
    region = np.asarray(bounds, dtype=float)
    if region.shape != (2, 3) or not np.isfinite(region).all() or np.any(region[0] >= region[1]):
        raise ValueError("Supply lower and upper local XYZ bounds in metres")
    rest, group = [], []
    for box, finish in boxes:
        outside, inside = _partition(box, region)
        rest.extend((slab, finish) for slab in outside)
        if inside is not None:
            group.append((inside, finish))
    if not group:
        raise ValueError("Region misses the remaining proxy")
    return rest, group


def pieces(group, link, mass, material):
    volumes = [np.prod(b[1] - b[0]) for b, _ in group]
    total = sum(volumes)
    for index, ((box, finish), volume) in enumerate(zip(group, volumes, strict=True)):
        yield ra.Part(
            f"{link}_{index}",
            tuple(box.mean(axis=0)),
            tuple(box[1] - box[0]),
            finish,
            link=link,
            mass=float(mass * volume / total),
            friction=material.friction,
            material=material.material,
        )


def blocked(moving, frame, centers, half):
    # Separating axes of moving boxes against obstacles in their local frame.
    rotation = frame[:3, :3]
    basis = np.eye(3)
    cross = np.cross(rotation.T[:, None], basis).reshape(-1, 3)
    axes = np.vstack([basis, rotation.T, cross])
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > 1e-9] / lengths[lengths > 1e-9, None]
    extents = half @ abs(axes.T)
    for part in moving:
        center = rotation @ part.center + frame[:3, 3]
        radius = abs(axes @ rotation) @ part.half
        depths = extents + radius - abs((centers - center) @ axes.T)
        if np.any((depths > 1e-6).all(axis=1)):
            return True
    return False


def check_sweep(asset):
    """Test every moving box against all other links at rest, including the base."""
    for joint in asset.joints:
        obstacles = [p for p in asset.parts if p.link != joint.name and p.collision]
        moving = [p for p in asset.parts if p.link == joint.name and p.collision]
        centers = np.array([p.center for p in obstacles])
        half = np.array([p.half for p in obstacles])
        for q in np.linspace(0, joint.travel, 65)[1:]:
            if blocked(moving, joint.transform(q), centers, half):
                raise ValueError(f"Blocked stroke for {joint.name} near {q:.6g}")


def source_boxes(source):
    visible = [p for p in source.parts if p.visible]
    if any(len(p.size) != 3 or p.round_axis for p in visible) or (
        len(visible) > 1 and source.name != "scan"
    ):
        raise ValueError("Use a box proxy or a reconstructed box scan")
    material = next(p for p in source.parts if p.collision)
    boxes = [(np.array([p.center - p.half, p.center + p.half]), p.finish) for p in visible]
    return boxes, material

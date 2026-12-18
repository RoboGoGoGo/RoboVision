"""Build a circular visual cap and a bounded, compound contact shape."""

from dataclasses import replace

import numpy as np
import roboassets as ra

from .part_boxes import check_fields


def dial_boxes(face, regions, travel, detail):
    """Return the volume to clear and a set of inscribed collision slabs."""
    check_fields(detail, ("axis", "center_m", "radius_m", "thickness_m", "index_m"), ("index_rgb",))
    axis = np.asarray(detail["axis"], float)
    center = np.asarray(detail["center_m"], float)
    radius = detail["radius_m"]
    thickness = detail["thickness_m"]
    mark = np.asarray(detail["index_m"], float)
    if (
        len(regions) != 1
        or travel > 2 * np.pi + 1e-8
        or axis.shape != (3,)
        or not np.array_equal(abs(axis), abs(face.outward))
        or center.shape != (3,)
        or not np.isfinite(center).all()
        or type(radius) not in (float, int)
        or not 1e-5 < radius < np.inf
        or type(thickness) not in (float, int)
        or not 1e-5 < thickness <= 4 * radius
        or mark.shape != (2,)
        or not 0 < np.linalg.norm(mark) < radius
    ):
        raise ValueError("Invalid dial axis, center, cap or index")
    if not np.allclose(
        regions[0], [center[face.side] - radius, center[face.side] + radius], atol=1e-8, rtol=0
    ):
        raise ValueError("The footprint must bound the dial")
    n = face.normal
    a, b = face.side
    front = int(face.sign > 0)
    rear = center[n] - face.sign * thickness
    if (
        face.sign * (face.front - center[n]) < -1e-8
        or face.sign * (face.bounds[1 - front, n] - rear) >= 0
    ):
        raise ValueError("Dial must fit the housing depth")
    envelope = face.bounds.copy()
    envelope[:, face.side] = regions[0]
    envelope[1 - front, n] = rear
    # At every rotation the corners stay inside the visible disc, allowing
    # close neighbors without the swept volume of a square box.
    edges = radius * np.sin(np.linspace(-0.44 * np.pi, 0.44 * np.pi, 10))
    slabs = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        half = np.sqrt(radius**2 - max(lo**2, hi**2))
        box = envelope.copy()
        box[:, a] = center[a] + np.array([lo, hi])
        box[:, b] = center[b] + np.array([-half, half])
        box[front, n] = center[n]
        slabs.append(box)
    return envelope, slabs


def dial_link(name, face, travel, detail, parts):
    """Place the turn site at the observed index, away from the spin axis."""
    center = np.asarray(detail["center_m"])
    thickness = detail["thickness_m"]
    radius = detail["radius_m"]
    axis = tuple(detail["axis"])
    index = np.asarray(detail["index_m"])
    color = detail.get("index_rgb", [230, 186, 65])
    if (
        not isinstance(color, list)
        or len(color) != 3
        or any(type(c) is not int or not 0 <= c <= 255 for c in color)
    ):
        raise ValueError("Invalid dial index color")
    n = face.normal
    size = np.full(3, 2.0 * radius)
    size[n] = thickness
    cap = ra.Part(
        f"{name}_cap",
        tuple(center - face.outward * 0.5 * thickness),
        tuple(size),
        parts[0].finish,
        name,
        collision=False,
        round_axis=face.name[1],
    )
    handle = center.copy()
    handle[face.side] += index
    d = min(radius * 0.24, 1.95 * (radius - np.linalg.norm(index)))
    dot = np.full(3, d)
    dot[n] = min(0.0006, thickness * 0.08)
    marker = ra.Part(
        f"{name}_index",
        tuple(handle + face.outward * dot[n] * 0.5),
        tuple(dot),
        ra.Finish(tuple(color)),
        name,
        collision=False,
        round_axis=face.name[1],
    )
    solid = [replace(p, visible=False) for p in parts]
    joint = ra.Joint(
        name, axis, travel, tuple(handle), pivot=tuple(center), damping=0.006, resistance=0.002
    )
    offset = face.outward
    offset[face.side] = index / radius
    site = ra.Site(name, cap.name, ("grasp", "turn", "adjust"), tuple(offset))
    return [*solid, cap, marker], joint, site

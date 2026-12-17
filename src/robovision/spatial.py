"""Oriented box geometry for spatial relations at the initial pose."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Box:
    center: np.ndarray
    half: np.ndarray
    rotation: np.ndarray

    @property
    def bottom(self):
        return self.center[2] - self.half[2]

    @property
    def top(self):
        return self.center[2] + self.half[2]

    def contains_xy(self, point, pad=0.0):
        local = (np.asarray(point)[:2] - self.center[:2]) @ self.rotation
        return bool((np.abs(local) <= self.half[:2] + pad).all())

    def separation(self, other):
        axes = np.concatenate([self.rotation, other.rotation], axis=1)

        def radius(b):
            return b.half[:2] @ np.abs(b.rotation.T @ axes)

        xy = radius(self) + radius(other) - abs((self.center[:2] - other.center[:2]) @ axes)
        i = int(np.argmin(xy))
        axis = axes[:, i]
        if axis @ (self.center[:2] - other.center[:2]) < 0:
            axis = -axis
        return float(xy[i]), axis

    def overlap(self, other):
        distance, _ = self.separation(other)
        return distance, float(self.half[2] + other.half[2] - abs(self.center[2] - other.center[2]))


def box(place, part=None):
    matrix = place.root
    if part is None:
        lo, hi = place.asset.bounds
        local = (hi + lo) / 2
        half = (hi - lo) / 2
    else:
        local = part.center
        half = part.half
    center = matrix[:3, :3] @ local + matrix[:3, 3]
    return Box(center, half, matrix[:2, :2])


def inside(inner, outer, asset, tolerance):
    if inner.bottom < outer.bottom - tolerance or inner.top > outer.top + tolerance:
        return False
    if not np.prod(inner.half) < np.prod(outer.half):
        return False
    axes = inner.rotation * np.array(inner.half[:2])
    corners = inner.center[:2] + np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) @ axes.T
    if asset.radial and asset.radial.capacity:
        spec = asset.radial
        z = inner.bottom - outer.bottom
        if z < spec.sections[0][0] - tolerance:
            return False
        # An off-center handle changes the asset bounds but not the cavity axis.
        axis = outer.center[:2] - outer.rotation @ asset.bounds.mean(axis=0)[:2]
        limit = min(s[2] for s in spec.sections)
        return np.max(np.linalg.norm(corners - axis, axis=1)) <= limit + tolerance
    return all(outer.contains_xy(p, tolerance) for p in corners)


def relations(nodes, tolerance):
    if not 0 <= tolerance < np.inf:
        raise ValueError("Tolerance must be finite and nonnegative")
    places = {n.name: n.place for n in nodes}
    boxes = {k: box(p) for k, p in places.items()}
    edges = []

    def add(a, kind, b):
        edges.append({"subject": a, "relation": kind, "object": b})

    for a in nodes:
        if abs(boxes[a.name].bottom) <= tolerance:
            add(a.name, "on", "ground")
    for a, b in combinations(nodes, 2):
        xy, z = boxes[a.name].overlap(boxes[b.name])
        if xy < -tolerance or z < -tolerance:
            continue
        for child, parent in ((a, b), (b, a)):
            item, other = boxes[child.name], boxes[parent.name]
            host = places[parent.name].asset
            if parent.role == "wall" and abs(xy) <= tolerance and z > 0:
                kind = "mounted_candidate" if not places[child.name].asset.movable else "against"
                add(child.name, kind, parent.name)
            elif (parent.role == "container" or (host.radial and host.radial.capacity)) and inside(
                item, other, host, tolerance
            ):
                add(child.name, "inside", parent.name)
            elif (
                xy > 0
                and abs(item.bottom - other.top) <= tolerance
                and item.center[2] > other.center[2]
            ):
                add(child.name, "on", parent.name)
    return edges

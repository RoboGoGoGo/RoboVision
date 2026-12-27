"""Suggest a follow-up camera from gaps in a labeled reconstruction, in glTF coordinates."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Camera:
    position: np.ndarray
    rotation: np.ndarray  # glTF world to OpenCV camera
    k: np.ndarray
    size: np.ndarray

    @classmethod
    def recorded(cls, view, size):
        flip = np.array([1, -1, -1])
        pos, r, k, size = (np.asarray(v, float) for v in (view["pos"], view["R"], view["k"], size))
        if (
            pos.shape != (3,)
            or r.shape != (3, 3)
            or k.shape != (4,)
            or size.shape != (2,)
            or not all(np.isfinite(x).all() for x in (pos, r, k, size))
            or not np.allclose(r @ r.T, np.eye(3), atol=1e-4)
            or np.linalg.det(r) < 0
            or min(k[:2]) <= 0
            or min(size) <= 0
        ):
            raise ValueError("Invalid survey camera")
        return cls(pos * flip, r * flip, k, size)

    def project(self, points):
        xyz = (points - self.position) @ self.rotation.T
        z = xyz[:, 2]
        uv = (xyz[:, :2] / np.maximum(z[:, None], 1e-6) * self.k[:2] + self.k[2:]) / self.size
        return uv, z


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Gaps:
    """Probe five box faces and, when needed, the surrounding work surface."""

    def __init__(self, item, centers, labels, step):
        box = item["box"]
        self.center = np.asarray(box["center"], float)
        self.axes = np.asarray(box["rotation"], float)
        self.up = self.axes[:, 1]
        self.step = step
        half = np.asarray(box["half"], float)
        self.radius = max(1.25 * step, 0.12 * min(half))
        axis = np.linspace(-0.8, 0.8, 5)
        grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        points = []
        normals = []
        for face, sign in [(0, -1), (0, 1), (2, -1), (2, 1), (1, 1)]:
            local = np.full((len(grid), 3), float(sign))
            local[:, np.arange(3) != face] = grid
            points.extend(self.center + (local * half) @ self.axes.T)
            normals.extend([sign * self.axes[:, face]] * len(grid))
        target = labels == item["id"]
        missing = list(cKDTree(centers[target]).query(points)[0] > self.radius)
        self.body = len(points)
        self.priority = "sides"
        contact = item["contact"]
        if not contact.get("transfer_angles"):
            supported = contact.get("support") is not None
            self.priority = "landing" if supported else "base"
            theta = np.arange(24) * np.pi / 12
            directions = np.column_stack([np.cos(theta), np.sin(theta)])
            offsets = (0.15, 0.18, 0.21) if supported else (0.012, 0.03, 0.05)
            base = self.center - half[1] * self.up
            # Start outside the box on every ray, including diagonals.
            edge = (
                0 if supported else 1 / np.max(abs(directions) / half[::2], axis=1, keepdims=True)
            )
            ring = np.vstack([directions * (edge + d) for d in offsets])
            probes = base + ring @ self.axes[:, ::2].T
            distance = cKDTree(centers[labels == 0]).query(probes)[0]
            points.extend(probes)
            normals.extend([self.up] * len(probes))
            missing.extend(distance > self.radius)
        self.points = np.array(points)
        self.normals = np.array(normals)
        self.missing = np.array(missing)
        # Bound the depth buffer cost independently of triangle count.
        clutter = centers[~target]
        self.clutter = clutter[:: max(1, int(np.ceil(len(clutter) / 40000)))]
        self.half = half

    def visible(self, camera):
        """Approximate visibility from sampled obstacles and the target's own footprint."""
        uv, z = camera.project(self.points)
        facing = ((camera.position - self.points) * self.normals).sum(axis=1)
        valid = (z > 0) & (uv > 0.03).all(1) & (uv < 0.97).all(1) & (facing > 0.12 * z)
        # Test whether the object itself hides the far side of the work surface.
        if len(self.points) > self.body:
            start = (camera.position - self.center) @ self.axes
            rays = (self.points[self.body :] - camera.position) @ self.axes
            rays = np.where(abs(rays) < 1e-10, 1e-10, rays)
            a, b = (-self.half - start) / rays, (self.half - start) / rays
            enter = np.maximum(np.minimum(a, b).max(axis=1), 0)
            leave = np.minimum(np.maximum(a, b).min(axis=1), 1)
            valid[self.body :] &= enter >= leave
        if not valid.any():
            return valid
        res = 128
        depth = np.full((res, res), np.inf)
        q, d = camera.project(self.clutter)
        inside = (d > 0) & (q >= 0).all(1) & (q < 1).all(1)
        np.minimum.at(depth, tuple((q[inside] * res).astype(int).T), d[inside])
        depth = minimum_filter(depth, size=3)
        nearest = depth[tuple((uv[valid] * res).astype(int).T)]
        valid[valid] &= z[valid] <= nearest + 2 * self.step
        return valid

    def score(self, camera, recorded):
        """Discount views that mostly repeat existing rays through the gaps."""
        visible = self.visible(camera) & self.missing
        if not visible.any():
            return 0.0
        direction = _unit(camera.position - self.points)
        incidence = (direction * self.normals).sum(axis=1)
        # Triangulation and disocclusion benefit from a new baseline. Score
        # novelty per probe, since a near camera may move across an object.
        previous = _unit(np.array([c.position for c in recorded])[:, None, :] - self.points)
        closest = (previous * direction).sum(axis=2).max(axis=0)
        novelty = np.minimum(1, np.sqrt(np.maximum(0, 2 - 2 * closest)))
        weights = incidence * visible * novelty
        weights[self.body :] *= 2
        return float(weights.sum())

    def suggest(self, cameras):
        """Compare short arcs about a recorded view with the object in frame."""
        result = {"missing": int(self.missing.sum()), "samples": len(self.points)}
        if not self.missing.any():
            return result
        # A later frame can crop the subject or hide it behind a neighbor.
        # Prefer a centered reference with visible, reconstructed object samples.
        references = []
        for i, camera in enumerate(cameras):
            uv, z = camera.project(self.center[None, :])
            offset = camera.position - self.center
            if (
                z[0] <= 0
                or np.max(abs(uv - 0.5)) >= 0.45
                or np.linalg.norm(offset) < 2 * max(self.half)
                or np.linalg.norm(np.cross(self.up, _unit(offset))) < 0.1
            ):
                continue
            known = (self.visible(camera) & ~self.missing)[: self.body].sum()
            if known:
                references.append((known * (1 - np.linalg.norm(uv - 0.5)), i))
        if not references:
            return result
        _, ref = max(references)
        source = cameras[ref]
        offset = source.position - self.center
        distance = np.linalg.norm(offset)
        right = _unit(np.cross(self.up, offset))
        outward = np.cross(right, self.up)
        seen = _unit(np.array([c.position for c in cameras]) - self.center)
        best = 0.0
        for turn in (-30, 30, -60, 60, -90, 90, 0):
            t = np.deg2rad(turn)
            horizontal = np.cos(t) * outward + np.sin(t) * right
            for elevation in (15, 35, 55):
                e = np.deg2rad(elevation)
                direction = horizontal * np.cos(e) + self.up * np.sin(e)
                separation = np.rad2deg(np.arccos(np.clip(max(seen @ direction), -1, 1)))
                if separation < 12:
                    continue
                position = self.center + direction * distance
                x = _unit(np.cross(self.up, direction))
                camera = Camera(
                    position,
                    np.stack([x, np.cross(x, direction), -direction]),
                    source.k,
                    source.size,
                )
                if len(self.clutter) and np.min(
                    np.linalg.norm(self.clutter - position, axis=1)
                ) < max(2 * self.step, 0.04):
                    continue
                score = self.score(camera, cameras)
                if score <= best:
                    continue
                visible = self.visible(camera) & self.missing
                count = int(visible.sum())
                if count < 4:
                    continue
                best = score
                focus = "top" if visible[100:125].sum() > visible[:100].sum() else "sides"
                if 2 * visible[self.body :].sum() > visible[: self.body].sum():
                    focus = self.priority
                examples = self.points[visible][
                    np.linspace(0, count - 1, min(count, 12), dtype=int)
                ]
                result.update(
                    markers=examples.round(5).tolist(),
                    reference=ref,
                    turn=turn,
                    elevation=elevation,
                    position=position.round(6).tolist(),
                    focus=focus,
                    visible=count,
                )
        return result


def guide(doc, centers, labels, views, size):
    cameras = [Camera.recorded(v, size) for v in views]
    for item in doc["objects"]:
        item["next_view"] = Gaps(item, centers, labels, doc["cell_m"]).suggest(cameras)

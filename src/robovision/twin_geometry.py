"""Fit simple metric solids to a stationary object in a calibrated recording."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

from .box_source import _track_frames
from .box_views import _METRIC, _camera_poses, _contour, fit_box_views
from .recording import Recording
from .registration import Registration


def transform(rotation, origin):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = origin
    return result


def yaw(angle):
    x, y = np.cos(angle), np.sin(angle)
    return np.array([[x, -y, 0], [y, x, 0], [0, 0, 1]])


@dataclass(frozen=True)
class Track:
    recording: str
    name: str
    label: str
    frames: tuple
    indices: tuple
    world_from_camera: np.ndarray
    scale_source: str

    @classmethod
    def load(cls, path, select):
        take = Recording.load(path)
        entities = take.data["entities"]
        if select is None and len(entities) == 1:
            select = next(iter(entities))
        rows, frames = _track_frames(take, select)
        source = take.data["calibration"].get("scale_source")
        if source not in _METRIC:
            raise ValueError("Use a measured camera path or rebuild a box with a known length")
        poses = _camera_poses([r.get("world_from_camera") for r in rows], len(rows))
        if len(rows) < 3 or np.linalg.norm(np.ptp(poses[:, :3, 3], axis=0)) < 0.005:
            raise ValueError("Use at least three distinct views or a saved box scan")
        return cls(
            take.id,
            select,
            entities[select]["label"],
            tuple(frames),
            tuple(row["frame"] for row in rows),
            poses,
            source,
        )

    @cached_property
    def cameras(self):
        return np.linalg.inv(self.world_from_camera)

    @cached_property
    def projection(self):
        return np.stack([f.k @ pose[:3] for f, pose in zip(self.frames, self.cameras, strict=True)])

    @cached_property
    def points(self):
        """Keep surface samples with multi-view support, in world metres."""
        rows = []
        for frame, pose in zip(self.frames, self.world_from_camera, strict=True):
            if frame.depth is None or self.scale_source != "depth":
                raise ValueError("Block and assembly fitting requires measured depth on every view")
            valid = ndimage.binary_erosion(frame.mask, iterations=2)
            v, u = np.where(valid & (frame.depth > 0) & np.isfinite(frame.depth))
            if len(v) < 32:
                continue
            take = np.linspace(0, len(v) - 1, min(1800, len(v)), dtype=int)
            u, v = u[take], v[take]
            xyz = np.stack([u, v, np.ones(len(u))], axis=1) @ np.linalg.inv(frame.k).T
            xyz *= frame.depth[v, u, None]
            rows.append(xyz @ pose[:3, :3].T + pose[:3, 3])
        if len(rows) < 3:
            raise ValueError("Too little depth on the selected track")
        pts = np.concatenate(rows)
        pts = pts[self.occupied(pts, 0.004, samples=True)]
        if len(pts) < 96:
            raise ValueError("No consistent surface across the selected masks")
        return pts

    def occupied(self, points, step, *, samples=False):
        inside = np.zeros(len(points))
        outside = np.zeros(len(points))
        for f, proj in zip(self.frames, self.projection, strict=True):
            p = points @ proj[:, :3].T + proj[:, 3]
            z = p[:, 2]
            u, v = (p[:, :2] / np.maximum(z[:, None], 1e-8)).round().astype(int).T
            i = np.flatnonzero(
                (u >= 0) & (u < f.mask.shape[1]) & (v >= 0) & (v < f.mask.shape[0]) & (z > 0)
            )
            uv = v[i], u[i]
            mask = f.mask[uv]
            d = f.depth[uv]
            # A surface behind another object is unknown. A point between
            # the camera and a measured surface is evidence of free space.
            # Allow sensor noise when choosing real surface samples. A large
            # per-cell tolerance instead would inflate *both* sides of a block.
            tolerance = 0.005 if samples else max(0.001, 0.28 * step)
            free = np.isfinite(d) & (d > z[i] + tolerance)
            hidden = (d > 0) & (d < z[i] - max(0.006, 2 * step))
            inside[i] += mask & ~free
            outside[i] += free | (~mask & ~hidden)
        return (inside >= max(2, len(self.frames) * 0.35)) & (
            outside < len(self.frames) * (0.30 if samples else 0.20)
        )


@dataclass(frozen=True)
class Shape:
    kind: str
    size: np.ndarray
    world_from_asset: np.ndarray
    blocks: tuple = ()


def box(track):
    ref = track.world_from_camera[0]
    alignment = Registration(tuple(track.cameras @ ref), (), track.scale_source)
    scan = fit_box_views(track.frames, alignment=alignment, up=ref[2, :3])
    return Shape("box", scan.size, ref @ scan.fusion["first_camera_from_asset"])


def tangent_planes(track, count=90):
    angle = np.arange(count) * (2 * np.pi / count)
    axes = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    edges = np.stack([_contour(f.mask) for f in track.frames])
    offsets = (edges @ axes.T).max(axis=1) + 0.5
    proj = track.projection
    planes = axes @ proj[:, :2] - offsets[:, :, None] * proj[:, 2:]
    planes = planes.reshape(-1, 4)
    return planes / np.linalg.norm(planes[:, :3], axis=1, keepdims=True)


def cylinder(track):
    """Fit a closed cylinder, allowing a held or sideways product.

    For a fixed axis the silhouette tangents are linear in the center,
    radius and half-height. Try the common upright and resting poses,
    then refine the axis continuously along with those five parameters.
    """
    planes = tangent_planes(track)
    normal = planes[:, :3]

    def axis(tilt, angle):
        return np.array([np.sin(tilt) * np.cos(angle), np.sin(tilt) * np.sin(angle), np.cos(tilt)])

    def support(direction):
        vertical = np.abs(normal @ direction)
        return np.sqrt(np.maximum(1 - vertical**2, 0)), vertical

    def residual(x):
        width, height = support(axis(*x[5:]))
        return normal @ x[:3] + planes[:, 3] + x[3] * width + x[4] * height

    starts = []
    for tilt, angle in [(0.0, 0.0)] + [(np.pi / 2, k * np.pi / 16) for k in range(16)]:
        system = np.column_stack([normal, *support(axis(tilt, angle))])
        x, _, rank, _ = np.linalg.lstsq(system, -planes[:, 3], rcond=None)
        if rank < 5 or min(x[3:]) < 0.001:
            continue
        error = np.median(np.abs(system @ x + planes[:, 3]))
        starts.append((error, np.r_[x, tilt, angle]))

    best = None
    for _, x in sorted(starts, key=lambda s: s[0])[:3]:
        fit = least_squares(residual, x, loss="soft_l1", f_scale=0.0018, max_nfev=50)
        if min(fit.x[3:5]) > 0.002 and (best is None or fit.cost < best.cost):
            best = fit
    if best is None:
        raise ValueError("Unable to resolve a closed cylinder")
    center = best.x[:3]
    radius, half = best.x[3:5]
    up = axis(*best.x[5:])
    if up[2] < 0:
        up *= -1
    rays = center - track.world_from_camera[:, :3, 3]
    rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
    if (rays @ rays.T).min() > np.cos(np.deg2rad(4)):
        raise ValueError("Insufficient parallax for a cylinder")
    # The outline alone cannot establish heading about the symmetry axis.
    right = np.cross(rays, up)
    lengths = np.linalg.norm(right, axis=1)
    i = 0 if lengths[0] > 0.05 else lengths.argmax()
    x = right[i] / lengths[i]
    rotation = np.column_stack([x, np.cross(up, x), up])
    return Shape(
        "cylinder", 2 * np.array([radius, radius, half]), transform(rotation, center - half * up)
    )


def _grid(track):
    points = track.points
    # Minimize the trimmed horizontal rectangle over yaw. Avoid having
    # occluding edges and a few stray depth samples rotate the entire grid.
    best = None
    for angle in np.deg2rad(np.arange(0, 90, 2)):
        rotation = yaw(angle)
        lo, hi = np.percentile(points @ rotation, [0.6, 99.4], axis=0)
        area = np.prod((hi - lo)[:2])
        if best is None or area < best[0]:
            best = area, rotation, lo, hi
    _, rotation, lo, hi = best
    size = hi - lo
    if min(size) < 0.005 or max(size) > 3:
        raise ValueError("Insufficient depth coverage for a block model")
    # Keep completion close to the observed surfaces. Unknown space behind
    # a single visible face cannot justify an arbitrarily deep solid.
    step = max(size) / 52
    padding = np.maximum(np.ceil(size * 0.07 / step).astype(int), 2)
    shape = np.ceil(size / step).astype(int) + 2 * padding
    origin = (hi + lo - step * shape) / 2
    local = (np.indices(shape).reshape(3, -1).T + 0.5) * step + origin
    occupied = track.occupied(local @ rotation.T, step).reshape(shape)
    filled = ndimage.gaussian_filter(occupied.astype(float), 0.8) > 0.5
    regions, n = ndimage.label(filled)
    if not n:
        raise ValueError("No connected object in this track")
    grid = regions == (np.bincount(regions.ravel())[1:].argmax() + 1)
    if grid.sum() < max(50, 0.75 * filled.sum()):
        raise ValueError("Disconnected or under-resolved block model")
    return grid, step, rotation, origin


def _trim(grid, lo, hi):
    """Tighten a box against sparse edge cells. Charge for both filled voids and missed cells."""
    lo, hi = lo.copy(), hi.copy()
    while True:
        data = grid[tuple(map(slice, lo, hi))]
        if not data.size:
            return None
        worst, face, axis = 0.2, 0, 0
        for j in range(3):
            for side in (0, -1):
                value = data.take(side, axis=j).mean()
                if value < worst:
                    worst, face, axis = value, side, j
        if worst == 0.2:
            break
        if face == 0:
            lo[axis] += 1
        else:
            hi[axis] -= 1
    if min(data.shape) < 2 or data.sum() < 16:
        return None
    return lo, hi, int(2 * data.sum() - data.size)


def _split(grid, region):
    lo, hi, value = region
    best = None
    for j, n in enumerate(hi - lo):
        if n < 4:
            continue
        for cut in range(lo[j] + 2, hi[j] - 1):
            left, right = hi.copy(), lo.copy()
            left[j] = right[j] = cut
            a = _trim(grid, lo, left)
            b = _trim(grid, right, hi)
            if a is None or b is None:
                continue
            # Siblings must meet on a face. Reject an isolated part.
            span = np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])
            if span[j] != 0 or min(np.delete(span, j)) < 1:
                continue
            gain = a[2] + b[2] - value
            if best is None or gain > best[0]:
                best = gain, (a, b)
    return best


def _align(track, rotation, center, spans, pieces, step):
    """Remove grid quantization bias without breaking shared part boundaries."""
    planes = tangent_planes(track, 48)
    normals = planes[:, :3] @ rotation
    positions = np.stack([p for p, _ in pieces]) / spans
    halves = np.stack([s for _, s in pieces]) / (2 * spans)
    support = normals[:, None, :] * positions + np.abs(normals[:, None, :]) * halves

    def residual(x):
        predicted = normals @ (center + x[:3]) + planes[:, 3]
        predicted += (support @ (spans + x[3:])).max(1)
        return np.r_[predicted, 3 * x]

    bounds = np.minimum(np.full(6, 2.5 * step), np.tile(spans, 2) * 0.12)
    optimum = least_squares(
        residual, np.zeros(6), bounds=(-bounds, bounds), loss="soft_l1", f_scale=step
    )
    size = spans + optimum.x[3:]
    origin = center + optimum.x[:3] - [0, 0, size[2] / 2]
    blocks = tuple(
        (p * size + [0, 0, size[2] / 2], 2 * h * size)
        for p, h in zip(positions, halves, strict=True)
    )
    return Shape("blocks", size, transform(rotation, rotation @ origin), blocks)


def blocks(track, limit):
    grid, step, rotation, origin = _grid(track)
    initial = _trim(grid, np.zeros(3, int), np.array(grid.shape))
    if initial is None:
        raise ValueError("Insufficient support for a block")
    parts = [initial]
    proposals = [_split(grid, initial)]
    while len(parts) < limit:
        i = max(range(len(parts)), key=lambda i: proposals[i][0] if proposals[i] else -1)
        if not proposals[i] or proposals[i][0] < 0.015 * grid.sum():
            break
        _, children = proposals.pop(i)
        parts.pop(i)
        for child in children:
            parts.append(child)
            proposals.append(_split(grid, child) if len(parts) < limit else None)
    occupied = np.zeros_like(grid)
    for lo, hi, _ in parts:
        occupied[tuple(map(slice, lo, hi))] = True
    if ndimage.label(occupied)[1] != 1:
        raise ValueError("Block reconstruction has disconnected parts")
    low = np.min([p[0] for p in parts], axis=0)
    high = np.max([p[1] for p in parts], axis=0)
    center = (low + high) * 0.5
    pieces = tuple((((a + b) * 0.5 - center) * step, (b - a) * step) for a, b, _ in parts)
    return _align(track, rotation, origin + center * step, (high - low) * step, pieces, step)

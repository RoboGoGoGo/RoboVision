"""Metric image sequences in the rest frame of a visible scan face."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .panel_discovery import _projection


@dataclass(frozen=True)
class Face:
    bounds: np.ndarray
    name: str
    shape: tuple

    @property
    def normal(self):
        return "xyz".index(self.name[1])

    @property
    def sign(self):
        return 1 if self.name[0] == "+" else -1

    @property
    def outward(self):
        return np.eye(3)[self.normal] * self.sign

    @property
    def side(self):
        return [k for k in range(3) if k != self.normal]

    @property
    def span(self):
        return self.bounds[1] - self.bounds[0]

    @property
    def pitch(self):
        return self.span[self.side] / self.shape[::-1]

    @property
    def front(self):
        return self.bounds[int(self.sign > 0), self.normal]

    def point(self, u, v, height=0.0):
        """Return local XYZ for a grid point. Integer coordinates refer to pixel centers."""
        a, b = self.side
        point = np.zeros(3)
        point[a] = self.bounds[0, a] + (u + 0.5) * self.pitch[0]
        point[b] = self.bounds[1, b] - (v + 0.5) * self.pitch[1]
        point[self.normal] = self.front + self.sign * height
        return point

    def rectangle(self, mask):
        rows, cols = np.nonzero(mask)
        box = self.bounds.copy()
        box[0, self.side] = self.point(cols.min() - 0.5, rows.max() + 0.5)[self.side]
        box[1, self.side] = self.point(cols.max() + 0.5, rows.min() - 0.5)[self.side]
        return box


def check_projection(intrinsics, world_from_camera):
    k = np.asarray(intrinsics, dtype=float)
    pose = np.asarray(world_from_camera, dtype=float)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or not np.isclose(k[1, 0], 0)
        or pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(pose[:3, :3]), 1)
    ):
        raise ValueError("Provide a pinhole camera and a rigid camera-to-scan transformation")
    return k, pose


def _select(bounds, k, pose, shape, face, resolution):
    if type(resolution) is not int or not 32 <= resolution <= 512:
        raise ValueError("Face resolution must be between 32 and 512")
    doc = {"depth": True, "world_from_camera": pose, "intrinsics": k}
    candidates = []
    for i, axis in enumerate("xyz"):
        for sign in (-1, 1):
            name = ("+" if sign > 0 else "-") + axis
            if face is not None and face != name:
                continue
            try:
                quad = _projection(doc, bounds, i, sign)
            except ValueError:
                continue
            if (quad < -0.5).any() or (quad >= np.array(shape[::-1]) - 0.5).any():
                continue
            edges = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
            u, v = np.minimum(edges[:2], edges[2:])
            if min(u, v) < 16:
                continue
            area = abs(np.linalg.det(np.stack((quad[2] - quad[0], quad[3] - quad[1])))) * 0.5
            if area < 0.25 * u * v:
                continue
            candidates.append((area, name, u, v))
    if not candidates:
        raise ValueError(
            "Need a fully visible scan face. Check the calibration or choose another face"
        )
    _, name, u, v = max(candidates)
    size = np.array([v, u]) * min(1, resolution / max(u, v))
    if min(size) < 12:
        raise ValueError("Scan face is too narrow for this resolution")
    return Face(bounds, name, tuple(np.rint(size).astype(int).tolist()))


class _Raster:
    """Project valid camera samples into a metric grid, keeping the outer surface."""

    def __init__(self, face, k, pose, shape):
        self.face = face
        self.shape = shape
        # Precompute the ray coefficients only once per fixed camera.
        h, w = shape
        projection = (pose[:3, :3] @ np.linalg.inv(k)).astype(np.float32)
        self.x = np.arange(w, dtype=np.float32) * projection[:, 0, None]
        self.y = np.arange(h, dtype=np.float32) * projection[:, 1, None] + projection[:, 2, None]
        self.origin = pose[:3, 3].astype(np.float32)

    def __call__(self, depth, rgb):
        if depth.ndim != 2 or depth.shape != self.shape or depth.dtype.kind not in "fui":
            raise ValueError("Use equally sized axial depth frames in metres")
        if rgb is not None and (rgb.dtype != np.uint8 or rgb.shape != (*self.shape, 3)):
            raise ValueError("Use aligned RGB uint8 frames")
        face = self.face
        h, w = face.shape
        a, b = face.side
        n = face.normal
        height = np.full(h * w, -np.inf, np.float32)
        index = np.full(h * w, -1, np.int32)
        # Strip processing bounds temporary storage even with high-resolution sensors.
        for row in range(0, len(depth), 128):
            z = np.asarray(depth[row : row + 128], dtype=np.float32)

            def coordinate(axis, z=z, row=row):
                return (
                    z * (self.x[axis] + self.y[axis, row : row + len(z), None]) + self.origin[axis]
                )

            with np.errstate(invalid="ignore", over="ignore"):
                u = (coordinate(a) - np.float32(face.bounds[0, a])) / np.float32(face.pitch[0])
                v = (np.float32(face.bounds[1, b]) - coordinate(b)) / np.float32(face.pitch[1])
                d = face.sign * (coordinate(n) - np.float32(face.front))
            ok = (
                np.isfinite(z)
                & (z > 0)
                & (u >= 0)
                & (u < w)
                & (v >= 0)
                & (v < h)
                & (d >= -face.span[n] * 0.4)
                & (d <= max(face.span) * 1.5)
            )
            flat = v[ok].astype(np.int32) * w + u[ok].astype(np.int32)
            values = d[ok]
            np.maximum.at(height, flat, values)
            if rgb is not None:
                keep = height[flat] == values
                index[flat[keep]] = np.flatnonzero(ok)[keep] + row * self.shape[1]
        grid = height.reshape(face.shape)
        valid = np.isfinite(grid)
        if not valid.any():
            return np.full(face.shape, np.nan, np.float32), None
        # Fill a single sampling hole only when the majority of its neighbors agree
        # that a surface is present. Larger unobserved areas stay unknown.
        if not valid.all():
            fill = ~valid & (
                ndimage.convolve(valid.astype(np.uint8), np.ones((3, 3)), mode="constant") >= 5
            )
            if fill.any():
                nearest = ndimage.distance_transform_edt(
                    ~valid, return_distances=False, return_indices=True
                )
                source = tuple(nearest[:, fill])
                grid[fill] = grid[source]
                index.reshape(face.shape)[fill] = index.reshape(face.shape)[source]
        grid[~np.isfinite(grid)] = np.nan
        color = None
        if rgb is not None:
            color = np.zeros((h * w, 3), np.uint8)
            pixels = index >= 0
            color[pixels] = rgb.reshape(-1, 3)[index[pixels]]
            color = color.reshape(h, w, 3)
        return grid, color


@dataclass(frozen=True)
class FaceCapture:
    """Grid heights in metres along the outward normal and optional aligned colors."""

    face: Face
    heights: np.ndarray
    colors: np.ndarray | None

    @classmethod
    def sample(cls, asset, frames, *, intrinsics, world_from_camera, face=None, resolution=192):
        """Consume (RGB or None, axial depth) pairs without retaining full video frames."""
        k, pose = check_projection(intrinsics, world_from_camera)
        heights = []
        colors = []
        for rgb, depth in frames:
            depth = np.asarray(depth)
            if not heights:
                if depth.ndim != 2:
                    raise ValueError("Use 2D axial depth frames")
                selected = _select(asset.bounds, k, pose, depth.shape, face, resolution)
                raster = _Raster(selected, k, pose, depth.shape)
            if (len(heights) + 1) * np.prod(selected.shape) > 24_000_000:
                raise ValueError("Use a shorter clip or reduce face resolution")
            height, color = raster(depth, rgb)
            if np.isfinite(height).mean() < 0.3:
                raise ValueError(
                    f"Insufficient depth support on the scan face at frame {len(heights)}"
                )
            if heights and bool(colors) != (color is not None):
                raise ValueError("Supply RGB for every depth frame or none")
            heights.append(height)
            if color is not None:
                colors.append(color)
        if len(heights) < 5:
            raise ValueError("Use at least five aligned depth frames")
        return cls(selected, np.stack(heights), np.stack(colors) if colors else None)


def rest_texture(asset, sample, *, intrinsics, world_from_camera, face, tolerance_m):
    """Rectify just the initial face at sensor resolution, bounded to 512 cells."""
    rgb, depth = sample
    if rgb is None:
        raise ValueError("Appearance export requires aligned RGB frames")
    k, pose = check_projection(intrinsics, world_from_camera)
    depth = np.asarray(depth)
    selected = _select(asset.bounds, k, pose, depth.shape, face, 512)
    height, texture = _Raster(selected, k, pose, depth.shape)(depth, rgb)
    if texture is None:
        raise ValueError("No visible samples to texture")
    # Avoid copying foreground occluders outside the measured rest envelope.
    valid = np.isfinite(height) & (height <= 2 * tolerance_m)
    if valid.mean() < 0.3:
        raise ValueError("Too little visible housing to export a surface texture")
    if not valid.all():
        distance, nearest = ndimage.distance_transform_edt(~valid, return_indices=True)
        holes = (~valid) & (distance <= 2)
        texture[~valid] = np.median(texture[valid], axis=0).astype(np.uint8)
        texture[holes] = texture[tuple(nearest[:, holes])]
    return texture

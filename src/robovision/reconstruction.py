"""Voxel carving in a common Z-up frame. The simulator uses a bounded box decomposition."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import roboassets as ra
from scipy import ndimage

from .image import _read, isolate
from .proposals import physical
from .texture import FINISHES, bake


class SurfaceError(ValueError):
    """The supplied evidence could not yield a usable closed surface."""


@dataclass(frozen=True)
class View:
    rgb: np.ndarray
    mask: np.ndarray
    projection: np.ndarray | str
    depth: np.ndarray | None = None

    @classmethod
    def capture(cls, image, projection, *, mask=None, depth=None):
        """Projection is K[R|t] or a named orthographic view filling the volume."""
        source = _read(image)
        subject = isolate(source, mask)
        x, y = subject.origin
        h, w = subject.mask.shape
        foreground = np.zeros(subject.frame_size[::-1], bool)
        foreground[y : y + h, x : x + w] = subject.mask
        if depth is not None:
            depth = np.asarray(depth, dtype=float)
            if depth.shape != foreground.shape or isinstance(projection, str):
                raise ValueError("Use aligned axial depth in metres with a pinhole projection")
        return cls(np.asarray(source.convert("RGB")), foreground, projection, depth)

    def matrix(self, size):
        if isinstance(self.projection, str):
            h, w = self.mask.shape
            x, y, z = size
            rows = {
                "front": ((w / x, 0, 0, -0.5), (0, 0, -h / z, h - 0.5)),
                "right": ((0, w / y, 0, -0.5), (0, 0, -h / z, h - 0.5)),
                "top": ((w / x, 0, 0, -0.5), (0, -h / y, 0, h - 0.5)),
            }
            if self.projection not in rows:
                raise ValueError("Choose front, right, top or a calibrated projection")
            return np.array([*rows[self.projection], (0, 0, 0, 1)])
        matrix = np.asarray(self.projection, dtype=float)
        if (
            matrix.shape != (3, 4)
            or not np.isfinite(matrix).all()
            or np.linalg.matrix_rank(matrix[:, :3]) != 3
            or not np.isclose(np.linalg.norm(matrix[2, :3]), 1)
        ):
            raise ValueError("Use a finite 3x4 pinhole projection K[R|t] with metric axial depth")
        return matrix


def _carve(points, view, matrix, tolerance):
    p = points @ matrix[:, :3].T + matrix[:, 3]
    z = p[:, 2]
    uv = p[:, :2] / np.where(z[:, None] > 0, z[:, None], 1)
    h, w = view.mask.shape
    selected = (z > 0) & (uv >= -0.5).all(axis=1) & (uv < [w - 0.5, h - 0.5]).all(axis=1)
    u, v = np.floor(uv[selected] + 0.5).astype(int).T
    valid = view.mask[v, u].copy()
    if view.depth is not None:
        d = view.depth[v, u]
        valid &= ~np.isfinite(d) | (d <= 0) | (z[selected] >= d - tolerance)
    selected[selected] = valid
    return selected


def _blocks(occupied):
    # Merge disjoint cuboids on a coarser grid to bound simulation cost.
    lo, hi = (
        np.array(np.nonzero(occupied)).min(axis=1),
        np.array(np.nonzero(occupied)).max(axis=1) + 1,
    )
    shape = np.minimum(hi - lo, 6)
    small = np.zeros(shape, bool)
    coords = np.array(np.nonzero(occupied)).T
    small[tuple(((coords - lo) * shape // (hi - lo)).T)] = True
    for start in np.argwhere(small):
        if not small[tuple(start)]:
            continue
        end = start + 1
        for axis in (0, 1, 2):
            while end[axis] < shape[axis]:
                nxt = end.copy()
                nxt[axis] += 1
                if not small[tuple(map(slice, start, nxt))].all():
                    break
                end = nxt
        small[tuple(map(slice, start, end))] = False
        yield start / shape, end / shape


@dataclass
class Scan:
    mesh: object
    asset: ra.Asset
    origin: np.ndarray
    size: np.ndarray
    volume: float
    views: tuple[View, ...]
    finish: str
    fusion: dict | None = None

    def _bake(self, texture, compact, stats):
        return bake(self, stats=stats, patches=texture == "patches", compact=compact)

    def _encode(self, texture, compact=True):
        from .materials import properties

        if texture not in (True, False, "local", "patches"):
            raise ValueError("Choose True, False, 'local' or 'patches' for texture")
        texture_info = {}
        mesh, coverage = (
            self._bake(texture, compact, texture_info) if texture else (self.mesh.copy(), 0.0)
        )
        mesh.apply_transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]))
        glb = mesh.export(file_type="glb")
        data = ra.ggg.dumps(self.asset, inline=True)
        report = {
            "schema": "robovision/scan/1",
            "projected_area_fraction": coverage,
            "texture": texture_info,
            "finish_preset": self.finish,
            "physics": properties(self),
            "base_color_srgb": self.asset.parts[0].finish.rgb,
            "origin_m": self.origin.tolist(),
            "size_m": np.ptp(self.asset.bounds, axis=0).tolist(),
            "volume_m3": self.volume,
            "mass_kg": asdict(self.asset.parts[0].mass_source),
            "material": asdict(self.asset.parts[0].material),
            "triangles": len(self.mesh.faces),
            "proxy_boxes": len(self.asset.parts) - 1,
            "views": len(self.views),
        }
        if self.fusion is not None:
            report["fusion"] = self.fusion
        return data, glb, report

    def node(self, name, bottom, *, yaw=0.0, label=None, texture=True, compact=True):
        """Create a rigid scene object with a matched GLB and GGG at its bottom center."""
        from .scene import Node

        data, glb, report = self._encode(texture, compact)
        return Node.aligned(
            name,
            label or (self.fusion or {}).get("object_label") or name,
            data,
            bottom,
            yaw,
            visual=glb,
            evidence={"geometry": "scan", "scan": report},
        )

    def save(self, directory, *, texture=True, compact=True, preview=False):
        """Write a portable GGG proxy and a co-registered Y-up GLB visual skin.

        Set preview=True to also save a masked input photo and its matching
        textured projection. Both images can contain sensitive source pixels.
        """
        from .recording import publish

        path = Path(directory)
        if path.exists():
            raise FileExistsError(path)
        with publish(path) as root:
            return self._write(root, texture=texture, compact=compact, preview=preview)

    def _write(self, root, *, texture=True, compact=True, preview=False):
        if preview and not texture:
            raise ValueError("Input previews require a texture")
        data, glb, report = self._encode(texture, compact)

        payloads = {"model.glb": glb, "model.ggg": data}
        report["sha256"] = {key: sha256(raw).hexdigest() for key, raw in payloads.items()}
        for name, raw in payloads.items():
            (root / name).write_bytes(raw)
        if preview:
            from .preview import save_pair

            report["preview"] = save_pair(root, self, glb)
        (root / "scan.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        return report


def reconstruct(
    views,
    *,
    size,
    mass=None,
    density=None,
    resolution=64,
    friction=None,
    max_misses=0,
    depth_tolerance=0.0,
    finish="matte",
):
    """Carve the intersection of silhouettes in [0,size] and discard observed free space."""
    views = tuple(views)
    size = np.asarray(size, dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Specify a positive finite XYZ volume in metres")
    if not views or type(resolution) is not int or not 16 <= resolution <= 160:
        raise ValueError("Supply at least one view and resolution 16 to 160")
    if (mass is not None and not 0 < mass < np.inf) or (
        friction is not None and not 0 <= friction < np.inf
    ):
        raise ValueError("Use positive mass and nonnegative friction")
    if type(max_misses) is not int or not 0 <= max_misses < len(views) / 2:
        raise ValueError("Miss allowance must be below half the number of views")
    shape = np.maximum(4, np.rint(size / size.max() * resolution).astype(int))
    step = size / shape
    if not 0 <= depth_tolerance < np.inf:
        raise ValueError("Depth tolerance must be nonnegative")
    matrices = [v.matrix(size) for v in views]
    flat = np.empty(int(np.prod(shape)), bool)
    for start in range(0, len(flat), 65536):
        batch = flat[start : start + 65536]
        points = (
            np.array(np.unravel_index(np.arange(start, start + len(batch)), shape)).T + 0.5
        ) * step
        misses = np.zeros(len(batch), np.int32)
        for view, matrix in zip(views, matrices, strict=True):
            misses += ~_carve(points, view, matrix, depth_tolerance + 0.5 * np.linalg.norm(step))
        batch[:] = misses <= max_misses
    return _surface(flat.reshape(shape), views, size, resolution, mass, density, friction, finish)


def _base_color(views):
    """Use independent view medians so one close or tinted frame cannot dominate."""
    if len(views) < 3 or any(isinstance(v.projection, str) for v in views):
        return tuple(np.median(views[0].rgb[views[0].mask], axis=0))
    samples = []
    for i in np.linspace(0, len(views) - 1, min(9, len(views)), dtype=int):
        view = views[i]
        valid = np.flatnonzero(view.mask)
        if valid.size:
            indices = valid[:: max(1, valid.size // 4096)]
            samples.append(np.median(view.rgb.reshape(-1, 3)[indices], axis=0))
    return tuple(np.median(samples, axis=0))


def _surface(grid, views, size, resolution, mass, density, friction, finish, metric_scale=None):
    import trimesh
    from skimage.measure import marching_cubes

    shape = np.asarray(grid.shape)
    step = size / shape
    labels, count = ndimage.label(grid)
    if not count:
        raise SurfaceError("Empty intersection. Check masks, calibration and volume")
    grid = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])
    if grid.sum() < 16:
        raise SurfaceError("Insufficient occupied volume")
    # A sloping depth plane crosses between voxel centers. Smooth the quantized
    # steps before extracting normals, with less blur across thin dimensions.
    field = np.pad(grid, 2).astype(np.float32)
    sigma = 0.55
    if len(views) == 1 and views[0].depth is not None:
        sigma = np.clip(np.minimum(shape / 9, resolution / 54), 0.55, 1.5)
    field = ndimage.gaussian_filter(field, sigma, mode="constant")
    if field.max() <= 0.5:
        raise SurfaceError("Surface is too thin at this resolution")
    vertices, faces, field_normals, _ = marching_cubes(field, 0.5, allow_degenerate=False)
    vertices = (vertices - 1.5) * step
    if metric_scale is not None:
        # Scale once before computing normals, volume, mass and proxy boxes.
        # The rotation is unchanged. K t scales with the metric coordinates.
        factor = metric_scale(vertices, views)
        if not 0 < factor < np.inf:
            raise ValueError("Invalid scale for the reconstructed surface")
        size = size * factor
        step = step * factor
        vertices *= factor
        views = tuple(View(v.rgb, v.mask, v.projection * [1, 1, 1, factor]) for v in views)
    low = vertices.min(axis=0)
    extent = np.ptp(vertices, axis=0)
    origin = low + extent * [0.5, 0.5, 0]
    mesh = trimesh.Trimesh(vertices - origin, faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    if not mesh.is_watertight:
        raise SurfaceError("Inconsistent surface at this resolution")
    # Tiny facets can fall below the area tolerance used for angle-weighted
    # normals. Recover their direction from the volume gradient in metric axes.
    normals = mesh.vertex_normals
    missing = np.linalg.norm(normals, axis=1) < 1e-8
    if missing.any():
        corrected = normals.copy()
        gradient = field_normals[missing] / step
        length = np.linalg.norm(gradient, axis=1, keepdims=True)
        if np.any(length < 1e-10):
            raise SurfaceError("Undefined surface normal at this resolution")
        corrected[missing] = gradient / length
        mesh.vertex_normals = corrected
    volume = float(grid.sum() * step.prod())
    asset = _proxy(extent, volume, _blocks(grid), views, finish, mass, density, friction)
    return Scan(mesh, asset, origin, size, volume, views, finish)


def _proxy(extent, volume, blocks, views, finish, mass, density, friction):
    """One mass envelope and the disjoint boxes used for display or compound contact."""
    color = _base_color(views)
    if finish not in FINISHES:
        raise ValueError("Unknown finish preset")
    preset = finish
    finish = ra.Finish(color, *FINISHES[preset])
    weight, material = physical(volume, preset, mass=mass, density=density, friction=friction)
    proxy = ra.Part(
        "envelope",
        (0, 0, extent[2] / 2),
        tuple(extent),
        finish,
        "body",
        weight.value,
        material.friction.value,
        material=material,
        mass_source=weight,
        visible=False,
    )
    parts = [proxy]
    for i, (a, b) in enumerate(blocks):
        center = ((a + b) / 2 - [0.5, 0.5, 0]) * extent
        parts.append(
            ra.Part(
                f"block_{i}",
                tuple(center),
                tuple((b - a) * extent),
                finish,
                "body",
                collision=False,
            )
        )
    return ra.Asset("scan", tuple(parts), compound=len(parts) > 2)


def from_manifest(path):
    path = Path(path)
    doc = json.loads(path.read_text())
    views = []
    for item in doc["views"]:
        mask = path.parent / item["mask"] if "mask" in item else None
        depth = (
            np.load(path.parent / item["depth"], allow_pickle=False) if "depth" in item else None
        )
        views.append(
            View.capture(path.parent / item["image"], item["projection"], mask=mask, depth=depth)
        )
    return reconstruct(
        views,
        size=doc["size_m"],
        mass=doc.get("mass_kg"),
        density=doc.get("density_kg_m3"),
        finish=doc.get("finish", "matte"),
        max_misses=doc.get("max_misses", 0),
        resolution=doc.get("resolution", 64),
        depth_tolerance=doc.get("depth_tolerance_m", 0.0),
        friction=doc.get("friction"),
    )

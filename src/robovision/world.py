"""Persistent metric surface memory for calibrated RGB-D scans and tracked demonstrations."""

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter

from .face_capture import check_projection
from .recording import Recording, encode, publish


def _camera(intrinsics, pose):
    k = np.asarray(intrinsics, dtype=float)
    if k.shape != (4,):
        raise ValueError("Use fx, fy, cx, cy")
    fx, fy, cx, cy = k
    _, pose = check_projection([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], pose)
    return k, pose


def _project(points, k, pose, shape):
    xyz = (points - pose[:3, 3]) @ pose[:3, :3]
    z = xyz[:, 2]
    uv = np.rint(xyz[:, :2] / np.maximum(z[:, None], 1e-8) * k[:2] + k[2:])
    valid = (z > 0) & ((uv >= 0) & (uv < shape[::-1])).all(axis=1)
    return np.flatnonzero(valid), uv[valid].astype(int).T, z[valid]


def _pool(points, colors, owners, weights, voxel):
    # Keep layers for distinct tracks separate, even in a shared voxel.
    grid = np.floor(points / voxel)
    if np.any(abs(grid) >= 2**20):
        raise ValueError("Scene exceeds voxel range")
    a, b, c = (grid.astype(np.int64) + 2**20).T
    code = (a << 42) | (b << 21) | c
    order = np.lexsort((code, owners))
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(code[order]) | np.diff(owners[order]))]
    total = np.add.reduceat(weights[order], starts)

    def mean(values):
        return np.add.reduceat((values * weights[:, None])[order], starts, axis=0) / total[:, None]

    return mean(points), mean(colors), owners[order[starts]], total


class World:
    """Fuse posed frames. Track IDs are supplied by the recording's association stage."""

    def __init__(self, voxel=0.004):
        if not 0 < voxel < np.inf:
            raise ValueError("Use a positive voxel size in metres")
        self.voxel = float(voxel)
        self.xyz = np.empty((0, 3))
        self.rgb = np.empty((0, 3))
        self.owners = np.empty(0, dtype=np.int64)
        self.views = np.empty(0, dtype=np.int64)
        self.objects = {}
        self.frames = 0

    def render(self, intrinsics, pose, shape, *, radius=2, offsets=None):
        """Predict a depth image from the nearest projected samples. Infinity means unknown."""
        k, pose = _camera(intrinsics, pose)
        if type(radius) is not int or radius < 0:
            raise ValueError("Use a non-negative pixel radius")
        depth = np.full(shape, np.inf)
        # Evaluate a hypothetical action without adding predicted evidence to the map.
        points = self.xyz.copy() if offsets else self.xyz
        for key, delta in (offsets or {}).items():
            delta = np.asarray(delta, dtype=float)
            if key not in self.objects or delta.shape != (3,) or not np.isfinite(delta).all():
                raise ValueError("Use a known object and a finite XYZ displacement")
            points[self.owners == self.objects[key]["id"]] += delta
        _, (u, v), z = _project(points, k, pose, shape)
        np.minimum.at(depth, (v, u), z)
        return minimum_filter(depth, 2 * radius + 1, mode="constant", cval=np.inf)

    def update(self, rgb, depth, intrinsics, pose, *, masks=None, moving=False):
        """Integrate one axial depth image. Mask keys must remain stable across views."""
        k, pose = _camera(intrinsics, pose)
        rgb, depth = np.asarray(rgb), np.asarray(depth, dtype=float)
        if depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
            raise ValueError("Use matching uint8 RGB and 2D depth images")
        v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
        if not len(v):
            raise ValueError("No valid depth")
        z = depth[v, u]
        rays = (np.column_stack((u, v)) - k[2:]) / k[:2]
        xyz = np.column_stack((rays * z[:, None], z)) @ pose[:3, :3].T + pose[:3, 3]
        owners = np.zeros(len(v), dtype=np.int64)
        tracks = self.objects.copy()
        replaced = []
        # Resolve overlapping masks in favor of the smaller region.
        for key, mask in sorted((masks or {}).items(), key=lambda p: -np.count_nonzero(p[1])):
            if not isinstance(key, str) or not key or np.shape(mask) != depth.shape:
                raise ValueError("Expected named, depth-aligned masks")
            hit = np.asarray(mask, dtype=bool)[v, u]
            if not hit.any():
                continue
            old = tracks.get(key)
            owner = old["id"] if old else len(tracks) + 1
            owners[hit] = owner
            if moving:
                replaced.append(owner)
            center = np.median(xyz[hit], axis=0)
            tracks[key] = {
                "id": owner,
                "last_seen": self.frames,
                "observations": old["observations"] + 1 if old else 1,
                "surface_m": center.tolist(),
                "median_radius_m": float(np.median(np.linalg.norm(xyz[hit] - center, axis=1))),
            }

        # Reject old surfaces in newly observed free space. Behind an occluder
        # or missing depth there is no negative evidence.
        ids, (x, y), old_z = _project(self.xyz, k, pose, depth.shape)
        observed = depth[y, x]
        remove = np.isfinite(observed) & (
            observed > old_z + np.maximum(3 * self.voxel, 0.02 * old_z)
        )
        keep = ~np.isin(self.owners, replaced)
        keep[ids[remove]] = False

        # First pool a view independently so a close-up gets one vote per cell.
        p, c, o, _ = _pool(xyz, rgb[v, u], owners, np.ones(len(v), dtype=np.int64), self.voxel)
        weights = np.ones(len(p), dtype=np.int64)
        if keep.any():
            p, c, o, weights = _pool(
                np.vstack((self.xyz[keep], p)),
                np.vstack((self.rgb[keep], c)),
                np.r_[self.owners[keep], o],
                np.r_[self.views[keep], weights],
                self.voxel,
            )
        self.xyz, self.rgb, self.owners, self.views = p, c, o, weights
        self.objects = tracks
        self.frames += 1
        return int((~keep).sum())

    def save(self, directory, *, source=None):
        if not self.frames:
            raise ValueError("Empty world")
        report = {
            "schema": "robovision/world/1",
            "frames": self.frames,
            "voxel_m": self.voxel,
            "cells": len(self.xyz),
            "objects": self.objects,
            "source": source,
        }
        with publish(directory) as root:
            np.savez_compressed(
                root / "world.npz",
                xyz=self.xyz,
                rgb=self.rgb,
                owners=self.owners,
                views=self.views,
                metadata=encode(report),
            )
            (root / "world.json").write_bytes(encode(report))
            cloud = np.empty(len(self.xyz), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
            cloud["xyz"] = self.xyz
            cloud["rgb"] = np.rint(self.rgb)
            with (root / "world.ply").open("wb") as stream:
                stream.write(
                    (
                        "ply\nformat binary_little_endian 1.0\n"
                        f"element vertex {len(cloud)}\n"
                        "property float x\nproperty float y\nproperty float z\n"
                        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
                    ).encode()
                )
                cloud.tofile(stream)
        return report

    @classmethod
    def load(cls, directory):
        with np.load(Path(directory) / "world.npz", allow_pickle=False) as data:
            meta = json.loads(data["metadata"].item())
            if meta["schema"] != "robovision/world/1":
                raise ValueError("Unknown world format")
            world = cls(meta["voxel_m"])
            world.frames, world.objects = meta["frames"], meta["objects"]
            world.xyz, world.rgb = data["xyz"], data["rgb"]
            world.owners, world.views = data["owners"], data["views"]
            n = meta["cells"]
            if (
                world.xyz.shape != (n, 3)
                or world.rgb.shape != (n, 3)
                or world.owners.shape != (n,)
                or world.views.shape != (n,)
                or not np.isfinite(world.xyz).all()
                or not np.isfinite(world.rgb).all()
                or not np.all((world.views >= 1) & (world.views <= world.frames))
            ):
                raise ValueError("Invalid world data")
            return world


def reconstruct(recording, output, voxel=0.004, anchor=None):
    from .surface import anchor_depth

    scale = 1.0
    take = Recording.load(recording)
    world = World(voxel)
    calibration = take.data.get("calibration") or {}
    for row in take.data["frames"]:
        intrinsics = row.get("intrinsics") or calibration.get("intrinsics")
        if not ("depth_m" in row and "world_from_camera" in row and intrinsics):
            raise ValueError("World fusion requires recorded depth, poses and intrinsics")

        def image(name):
            return Image.open(io.BytesIO(take.read(name)))

        masks = {
            key: np.asarray(image(item["mask"]).convert("L")) > 0
            for key, item in row["objects"].items()
        }
        depth = np.load(io.BytesIO(take.read(row["depth_m"])), allow_pickle=False)
        if anchor is not None and not world.frames:
            scale = anchor_depth(depth, anchor)
        pose = np.asarray(row["world_from_camera"], dtype=float)
        if calibration.get("scale_source") == "estimated":
            pose[:3, 3] *= scale
        world.update(
            np.asarray(image(row["rgb"]).convert("RGB")),
            depth * scale,
            intrinsics,
            pose,
            masks=masks,
            moving=take.data["kind"] == "action",
        )
    return world.save(
        output,
        source={
            "recording": take.id,
            "calibration": calibration,
            "depth_scale": scale,
            "anchor": anchor,
            "entities": {key: take.data["entities"][key].get("label") for key in world.objects},
        },
    )


def refine_depths(frames, poses):
    """Correct estimated depth using RGB correspondences and supplied metric camera motion."""
    from .photogrammetry import _guided_depth
    from .registration import _features, _matches, _sparse_depth

    if len(frames) != len(poses) or len(frames) < 2:
        raise ValueError("Supply at least two views with camera poses")
    cameras = [
        np.linalg.inv(_camera(f.intrinsics, p)[1]) for f, p in zip(frames, poses, strict=True)
    ]
    features = [_features(f, False) for f in frames]
    edges = (
        (i, j, *_matches(features[i], features[j]))
        for j in range(len(frames))
        for i in range(max(0, j - 3), j)
    )
    samples = _sparse_depth(frames, cameras, features, edges)
    result = []
    for frame, points in zip(frames, samples, strict=True):
        depth = frame.depth
        if depth is None or not np.isfinite(depth).all() or (depth <= 0).any():
            raise ValueError("Expected dense positive depth predictions")
        try:
            result.append(_guided_depth(depth, points))
        except ValueError as exc:
            result.append((depth, {"samples": 0, "fallback": str(exc)}))
    scales = [d["scale"] for _, d in result if d["samples"]]
    # Small baselines can leave a frame without triangulation. Borrow the
    # median correction in the same sweep, or retain raw depth if none fit.
    scale = float(np.median(scales)) if scales else 1.0
    return [(z, d) if d["samples"] else (z / scale, {**d, "scale": scale}) for z, d in result]

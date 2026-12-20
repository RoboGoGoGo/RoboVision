"""Reconstruct a stationary scene from overlapping RGB images with a shared model pass."""

import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .image import _read
from .registration import Frame
from .surface import anchor_depth
from .world import World, _camera


@dataclass(frozen=True)
class Sweep:
    """Per-view intrinsics, axial depth and CV poses in first-camera coordinates."""

    frames: tuple
    poses: np.ndarray

    def __post_init__(self):
        if len(self.frames) < 2 or len(self.frames) != len(self.poses):
            raise ValueError("Supply matching views and poses")
        for frame, pose in zip(self.frames, self.poses, strict=True):
            _camera(frame.intrinsics, pose)
            if frame.depth is None or not np.any(np.isfinite(frame.depth) & (frame.depth > 0)):
                raise ValueError("Missing depth for a view")
        if not np.allclose(self.poses[0], np.eye(4), atol=1e-5):
            raise ValueError("First pose must define the origin")

    def scale(self, anchor):
        return 1.0 if anchor is None else anchor_depth(self.frames[0].depth, anchor)

    def integrate(self, *, voxel=0.01, anchor=None, limit=None):
        factor = self.scale(anchor)
        world = World(voxel)
        for f, p in zip(self.frames[:limit], self.poses[:limit], strict=True):
            pose = p.copy()
            pose[:3, 3] *= factor
            world.update(f.rgb, f.depth * factor, f.intrinsics, pose)
        return world


class MultiView:
    """Optional MapAnything backend with local model weights."""

    def __init__(self, directory, device="cuda"):
        import torch
        from mapanything.models import MapAnything

        if not (Path(directory) / "model.safetensors").is_file():
            raise ValueError("Supply the MapAnything checkpoint directory")
        self.model = (
            MapAnything.from_pretrained(str(directory), local_files_only=True).to(device).eval()
        )
        self.amp = device.startswith("cuda") and torch.cuda.is_bf16_supported()

    def __call__(self, images, *, intrinsics=None):
        import torch
        from mapanything.utils.image import preprocess_inputs

        if not 2 <= len(images) <= 32:
            raise ValueError("Use 2 to 32 overlapping photographs")
        photos = [_read(image).convert("RGB") for image in images]
        w, h = photos[0].size
        if max(w, h) > 4 * min(w, h) or any(p.size != (w, h) for p in photos):
            raise ValueError("Use equal-size perspective views")
        # Preserve framing and get close to the model's native patch budget.
        scale = np.sqrt(1200 / (w * h))
        size = tuple(14 * round(n * scale) for n in (w, h))
        batch = preprocess_inputs(
            [{"img": p.resize(size, Image.Resampling.LANCZOS)} for p in photos],
            resize_mode="fixed_size",
            size=size,
        )
        if intrinsics is not None:
            fx, fy, cx, cy = _camera(intrinsics, np.eye(4))[0]
            k = np.array([[fx, 0, cx + 0.5], [0, fy, cy + 0.5], [0, 0, 1]], dtype=np.float32)
            k[:2] *= (np.array(size) / [w, h])[:, None]
            k[:2, 2] -= 0.5
            for view in batch:
                view["intrinsics"] = torch.from_numpy(k.copy())[None]
        with torch.inference_mode():
            results = self.model.infer(
                batch, use_amp=self.amp, apply_mask=False, mask_edges=False, minibatch_size=1
            )
        frames, poses = [], []
        for result, photo in zip(results, photos, strict=True):
            k = result["intrinsics"][0].double().cpu().numpy()
            k[:2, 2] += 0.5
            k[:2] *= (np.array([w, h]) / size)[:, None]
            k[:2, 2] -= 0.5
            z = result["depth_z"][0, :, :, 0].float().cpu().numpy()
            depth = np.asarray(Image.fromarray(z).resize((w, h), Image.Resampling.BILINEAR))
            pose = result["camera_poses"][0].double().cpu().numpy()
            if not np.isfinite(pose).all() or np.linalg.det(pose[:3, :3]) <= 0:
                raise ValueError("Model returned an invalid camera pose")
            pose[:3, :3] = Rotation.from_matrix(pose[:3, :3]).as_matrix()
            poses.append(pose)
            lens = tuple(k[[0, 1, 0, 1], [0, 1, 2, 2]]) if intrinsics is None else tuple(intrinsics)
            frames.append(Frame(np.asarray(photo), lens, depth=depth))
        return Sweep(tuple(frames), np.linalg.inv(poses[0]) @ np.stack(poses))


def register(commands):
    cmd = commands.add_parser(
        "room", help="Recover camera motion and a 3D map from overlapping RGB views"
    )
    cmd.add_argument("sources", nargs="+", type=Path, help="Ordered photos or one video")
    cmd.add_argument("-o", "--output", type=Path, required=True)
    cmd.add_argument("--model-dir", type=Path, required=True)
    cmd.add_argument("--device", default="cuda")
    cmd.add_argument("--limit", type=int, default=12, help="Maximum video keyframes")
    cmd.add_argument("--stride", type=int, default=1, help="Video sampling interval")
    cmd.add_argument("--intrinsics", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"))
    cmd.add_argument("--anchor", type=float, nargs=3, metavar=("U", "V", "Z"))
    cmd.add_argument("--voxel", type=float, default=0.01)


def _resize(rgb):
    image = _read(rgb).convert("RGB")
    original = image.size
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    return image, original


def inputs(sources, limit, stride):
    from .tracking import sample_video
    from .video import decode

    if not 2 <= limit <= 32 or stride < 1:
        raise ValueError("Use 2 to 32 keyframes and a positive stride")
    if len(sources) == 1:
        timing = []
        sizes = []

        def stream():
            for rgb in decode(sources[0], timing=timing):
                photo, size = _resize(rgb)
                if sizes and sizes[0] != size:
                    raise ValueError("Video resolution changed")
                sizes.append(size)
                yield np.asarray(photo)

        views = sample_video(stream(), limit=limit, stride=stride)
        ids = [v.index for v in views]
        return [Image.fromarray(v.frame.rgb) for v in views], sizes[0], ids, timing
    if len(sources) > 32:
        raise ValueError("Use at most 32 photos per scan")
    photos, sizes = zip(*map(_resize, sources), strict=True)
    if len(set(sizes)) != 1:
        raise ValueError("Use equal-size photos")
    return photos, sizes[0], list(range(len(photos))), None


def run(
    sources,
    output,
    *,
    model_dir,
    device="cuda",
    limit=12,
    stride=1,
    intrinsics=None,
    anchor=None,
    voxel=0.01,
):
    from .recording import Writer, publish

    if Path(output).exists() or not 0 < voxel < np.inf:
        raise ValueError("Use a new output path and a positive voxel size")
    photos, size, ids, timing = inputs(sources, limit, stride)
    ratio = np.array(photos[0].size) / size
    if intrinsics is not None:
        k = _camera(intrinsics, np.eye(4))[0]
        intrinsics = tuple(np.r_[k[:2] * ratio, (k[2:] + 0.5) * ratio - 0.5])
    if anchor is not None:
        uv = np.asarray(anchor[:2])
        if not (
            np.isfinite(uv).all()
            and np.all(uv == np.floor(uv))
            and (uv >= 0).all()
            and (uv < size).all()
            and 0 < anchor[2] < np.inf
        ):
            raise ValueError("Expected a valid first-frame pixel and positive axial depth")
        anchor = [*np.floor((uv + 0.5) * ratio).astype(int).tolist(), anchor[2]]
    with redirect_stdout(sys.stderr):
        sweep = MultiView(model_dir, device)(photos, intrinsics=intrinsics)
    factor = sweep.scale(anchor)
    with publish(output) as root:
        writer = Writer(root, "scan")
        if timing:
            writer.timing = timing
        for i, frame, pose in zip(ids, sweep.frames, sweep.poses, strict=True):
            transform = pose.copy()
            transform[:3, 3] *= factor
            row = writer.frame(i, frame.rgb, depth=frame.depth * factor, pose=transform)
            row["intrinsics"] = frame.intrinsics
        metadata = {
            "model": "MapAnything",
            "depth": "predicted",
            "scale_source": "anchor" if anchor else "estimated",
            "scale": float(factor),
            "anchor": anchor,
            "coordinate_frame": "first_camera_cv",
            "intrinsics": intrinsics,
            "input_size": size,
        }
        report = writer.finish(entities={}, calibration=metadata, fps=None if timing else 1)
        world = sweep.integrate(voxel=voxel, anchor=anchor)
        world.save(root / "map", source={"recording": report["recording"], "calibration": metadata})
    return {**report, "input_frames": ids, "cells": len(world.xyz), "scale": factor}

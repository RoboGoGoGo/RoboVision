"""Fit a single collection of 3D Gaussians to a short handheld video."""

import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from .rgbmap import MultiView, Sweep

# Binary sRGB vertex layout also accepted by Studio's single-photo viewer.
_FIELDS = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"
_FORMATS = {".mp4": "mov", ".mov": "mov", ".m4v": "mov", ".webm": "matroska", ".avi": "avi"}


def keyframes(source, views):
    """Sample sharp frames across the entire clip, even without a frame-count tag."""
    import av

    fmt = _FORMATS.get(Path(source).suffix.lower())
    if not fmt or not 3 <= views <= 32:
        raise ValueError("Choose an MP4, MOV, WebM or AVI video and 3 to 32 views")
    with (
        Path(source).open("rb") as handle,
        av.open(handle, format=fmt, options={"protocol_whitelist": "file"}) as video,
    ):
        if not video.streams.video:
            raise ValueError("Missing video stream")
        stream = video.streams.video[0]
        # Count compressed packets, not decoded 4K frames. WebM often omits nb_frames.
        count = stream.frames or sum(bool(p.size) for p in video.demux(stream))
        if not 3 <= count <= 1800:
            raise ValueError("Use a short video with 3 to 1800 frames")
        if not stream.frames:
            video.seek(0, stream=stream)
        stream.thread_count = 2
        w, h = stream.width, stream.height
        if min(w, h) < 64 or w * h > 4096 * 2160 or max(w, h) > 4 * min(w, h):
            raise ValueError("Use a perspective video up to 4K")
        scale = min(1, 768 / max(w, h))
        size = round(w * scale), round(h * scale)
        samples = {}
        for i, frame in enumerate(video.decode(stream)):
            if i >= 1800 or (frame.width, frame.height) != (w, h):
                raise ValueError("Video too long or frame dimensions changed")
            if i % max(1, count // (views * 6)) and i != count - 1:
                continue
            frame_rgb = frame.reformat(width=size[0], height=size[1], format="rgb24").to_ndarray()
            image = Image.fromarray(np.rot90(frame_rgb, round(frame.rotation / 90)))
            gray = np.asarray(image.convert("L").resize((128, 96)), dtype=np.float32)
            sharpness = np.diff(gray, n=2, axis=0).var() + np.diff(gray, n=2, axis=1).var()
            slot = min(views - 1, i * views // count)
            if slot not in samples or sharpness > samples[slot][0]:
                samples[slot] = sharpness, i, image, gray
    ids, photos = [], []
    last = None
    for _, i, image, gray in samples.values():
        if last is None or np.mean(np.abs(last - gray)) > 1.5:
            ids.append(i)
            photos.append(image)
            last = gray
    if len(ids) < 3:
        raise ValueError("Need three distinct views. Move the camera slowly past the scene")
    return ids, photos


def seeds(sweep, budget):
    """Back-project samples from each view into the first camera's coordinates."""
    rng = np.random.default_rng(0)
    xyz, colors, radii = [], [], []
    for frame, pose in zip(sweep.frames, sweep.poses, strict=True):
        z = frame.depth
        fx, fy, cx, cy = frame.intrinsics
        valid = np.flatnonzero(np.isfinite(z) & (z > 0.01) & (z < 1000))
        if not len(valid):
            raise ValueError("No usable scene depth")
        v, u = np.unravel_index(
            rng.choice(valid, min(len(valid), budget // len(sweep.frames)), replace=False), z.shape
        )
        d = z[v, u]
        local = np.column_stack(((u - cx) * d / fx, (v - cy) * d / fy, d))
        xyz.append(local @ pose[:3, :3].T + pose[:3, 3])
        colors.append(frame.rgb[v, u] / 255)
        radii.append(d / np.sqrt(fx * fy))
    return tuple(np.concatenate(a).astype(np.float32) for a in (xyz, colors, radii))


def optimize(sweep, steps, budget, *, fixed=False):
    """Train position, covariance, opacity and color with differentiable rasterization."""
    import torch
    from gsplat import rasterization

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float32, device="cuda")

    means, rgb, footprint = map(tensor, seeds(sweep, budget))
    photos = tensor(np.stack([f.rgb for f in sweep.frames])) / 255
    n, h, w, _ = photos.shape
    matrices = tensor(np.linalg.inv(sweep.poses))
    cameras = tensor(
        [
            [[fx, 0, cx + 0.5], [0, fy, cy + 0.5], [0, 0, 1]]
            for fx, fy, cx, cy in (f.intrinsics for f in sweep.frames)
        ]
    )
    footprint = footprint[:, None]
    offset = torch.zeros_like(means)
    logs = torch.log(footprint * 1.45).expand_as(means).clone()
    rotation = torch.zeros((len(means), 4), device="cuda")
    rotation[:, 0] = 1
    opacity = torch.zeros_like(means[:, 0])
    color = torch.logit(rgb, eps=0.02)
    # Small rigid corrections account for pose errors of a few pixels.
    # Keep view zero fixed so saved cameras and geometry share its coordinate system.
    corrections = [torch.zeros(6, device="cuda", requires_grad=True) for _ in range(n - 1)]
    scene_scale = float(np.nanmedian(sweep.frames[0].depth))

    def view(i):
        if fixed or i == 0:
            return matrices[i : i + 1]
        v = corrections[i - 1]
        x, y, z = v[:3].unbind()
        zero = x * 0
        skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero]).view(3, 3)
        # Rodrigues formula with continuous coefficients at the identity.
        angle = torch.linalg.vector_norm(v[:3]) / torch.pi
        r = (
            torch.eye(3, device="cuda")
            + torch.sinc(angle) * skew
            + 0.5 * torch.sinc(angle / 2).square() * (skew @ skew)
        )
        top = torch.cat((r, v[3:, None] * scene_scale), dim=1)
        transform = torch.cat((top, matrices[0, 3:]), dim=0)
        return (transform @ matrices[i])[None]

    optimizer = torch.optim.Adam(
        [
            {"params": [param.requires_grad_()], "lr": rate}
            for param, rate in [
                (offset, 0.11),
                (logs, 0.03),
                (rotation, 0.012),
                (opacity, 0.05),
                (color, 0.025),
            ]
        ]
        + ([] if fixed else [{"params": corrections, "lr": 0.0015}]),
        fused=True,
    )

    def render(i):
        return rasterization(
            means + offset * footprint,
            rotation,
            logs.exp(),
            opacity.sigmoid(),
            color.sigmoid(),
            view(i),
            cameras[i : i + 1],
            w,
            h,
            packed=False,
            eps2d=0.25,
        )[0][0]

    @torch.no_grad()
    def error():
        return float(torch.stack([(render(i) - photos[i]).abs().mean() for i in range(n)]).mean())

    before = error()
    rng = np.random.default_rng(0)
    for step in range(steps):
        if step % n == 0:
            order = rng.permutation(n)
        if step in (int(steps * 0.6), int(steps * 0.88)):
            for group in optimizer.param_groups:
                group["lr"] *= 0.25
        i = int(order[step % n])
        optimizer.zero_grad(set_to_none=True)
        loss = (render(i) - photos[i]).abs().mean() + 0.0001 * offset.abs().mean()
        loss.backward()
        optimizer.step()
    after = error()
    with torch.no_grad():
        vertices = torch.cat(
            (
                means + offset * footprint,
                (color.sigmoid() - 0.5) / 0.28209479177,
                opacity[:, None],
                logs,
                torch.nn.functional.normalize(rotation, dim=1),
            ),
            dim=1,
        )
        vertices = vertices[opacity.sigmoid() > 0.01].cpu().numpy()
    with torch.no_grad():
        poses = np.linalg.inv(torch.cat([view(i) for i in range(n)]).double().cpu().numpy())
    return vertices, Sweep(sweep.frames, poses), before, after


def write_scene(output, vertices, sweep, ids):
    """Publish one self-contained PLY with an optional camera path in comments."""
    if not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("Gaussian fitting failed to converge")
    h, w = sweep.frames[0].rgb.shape[:2]
    fx, fy, cx, cy = sweep.frames[0].intrinsics
    intrinsic = np.array([[fx, 0, cx + 0.5], [0, fy, cy + 0.5], [0, 0, 1]])
    header = ["ply", "format binary_little_endian 1.0"]
    for i, frame, pose in zip(ids, sweep.frames, sweep.poses, strict=True):
        quat = Rotation.from_matrix(pose[:3, :3]).as_quat()
        values = [*frame.intrinsics, *pose[:3, 3], *quat]
        header.append(f"comment robovision_view {i} " + " ".join(f"{v:.9g}" for v in values))
    header.append(f"element vertex {len(vertices)}")
    header.extend(f"property float {name}" for name in _FIELDS.split())
    for name, size, kind in (
        ("extrinsic", 16, "float"),
        ("intrinsic", 9, "float"),
        ("image_size", 2, "uint"),
        ("frame", 2, "int"),
        ("disparity", 2, "float"),
        ("color_space", 1, "uchar"),
        ("version", 3, "uchar"),
    ):
        header.extend([f"element {name} {size}", f"property {kind} {name}"])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        temporary = Path(folder) / "clip.ply"
        with temporary.open("wb") as f:
            f.write(("\n".join(header) + "\nend_header\n").encode("ascii"))
            vertices.astype("<f4", copy=False).tofile(f)
            np.eye(4, dtype="<f4").tofile(f)
            intrinsic.astype("<f4").tofile(f)
            np.array([w, h, 1, len(vertices)], dtype="<u4").tofile(f)
            disparity = 1 / np.maximum(vertices[:, 2], 0.01)
            np.quantile(disparity, [0.01, 0.99]).astype("<f4").tofile(f)
            f.write(bytes([0, 1, 5, 0]))
        output.hardlink_to(temporary)


def _split(ids, photos):
    """Reserve the middle keyframe before any depth, pose or appearance inference."""
    if len(ids) < 4:
        return ids, photos, None
    i = len(ids) // 2
    return ids[:i] + ids[i + 1 :], photos[:i] + photos[i + 1 :], (ids[i], photos[i])


def _interpolate(sweep, ids, frame):
    right = int(np.searchsorted(ids, frame))
    if not 0 < right < len(ids) or ids[right] == frame:
        raise ValueError("Use an unseen frame bracketed by training cameras")
    left = right - 1
    weight = (frame - ids[left]) / (ids[right] - ids[left])

    def between(values):
        return (1 - weight) * np.asarray(values[left]) + weight * np.asarray(values[right])

    pose = np.eye(4)
    pose[:3, :3] = Slerp([0, 1], Rotation.from_matrix(sweep.poses[[left, right], :3, :3]))(
        weight
    ).as_matrix()
    pose[:3, 3] = between(sweep.poses[:, :3, 3])
    k = between([f.intrinsics for f in sweep.frames])
    return pose, k, left if weight <= 0.5 else right


def _evaluate(vertices, sweep, ids, held):
    import torch
    from gsplat import rasterization

    frame, photo = held
    pose, (fx, fy, cx, cy), nearest = _interpolate(sweep, ids, frame)

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device="cuda")

    v = tensor(vertices)
    w, h = photo.size
    with torch.inference_mode():
        render = rasterization(
            v[:, :3],
            v[:, 10:],
            v[:, 7:10].exp(),
            v[:, 6].sigmoid(),
            v[:, 3:6] * 0.28209479177 + 0.5,
            tensor(np.linalg.inv(pose))[None],
            tensor([[fx, 0, cx + 0.5], [0, fy, cy + 0.5], [0, 0, 1]])[None],
            w,
            h,
            packed=False,
            eps2d=0.25,
        )[0][0]
        pixels = (render * 255).round().clamp(0, 255).byte().cpu().numpy()

    def mae(candidate):
        return float(np.mean(np.abs(np.asarray(photo, dtype=float) - candidate)) / 255)

    return (
        {
            "frame": frame,
            "nearest_frame": ids[nearest],
            "rgb_mae": mae(pixels),
            "nearest_rgb_mae": mae(sweep.frames[nearest].rgb),
        },
        photo,
        Image.fromarray(pixels),
    )


def reconstruct(
    source,
    output,
    *,
    model_dir,
    views=16,
    steps=1200,
    budget=300000,
    anchor=None,
    resolution=160,
    distance=None,
):
    import torch

    output = Path(output)
    if output.suffix.lower() not in {".ply", ".zip"} or output.exists():
        raise ValueError("Choose a new .ply or .zip output file")
    if not 32 <= resolution <= 320:
        raise ValueError("Use a mesh resolution between 32 and 320")
    if not (3 <= views <= 32 and views <= steps <= 10000 and 1000 <= budget <= 1500000):
        raise ValueError(
            "Use 3-32 views, at least one step per view up to 10000 and 1000-1500000 Gaussians"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Video reconstruction requires a CUDA GPU")
    combined = output.suffix.lower() == ".zip"
    rebuilding = Path(source).suffix.lower() == ".zip"
    refinement = None
    if rebuilding:
        from .survey.rebuild import adjust, correct_depth, inputs, restore

        if not combined or anchor is not None or distance is not None:
            raise ValueError("Refine into a new ZIP using the survey's original scale reference")
        doc, report, photos, held, originals = inputs(source)
        ids = report["frames"]
        observations = [t["obs"] for t in report["landmarks"]]
        anchor, distance = doc.get("anchor"), doc.get("distance")
    else:
        ids, photos = keyframes(source, min(32, views + 1) if combined else views)
        if combined:
            ids, photos, held = _split(ids, photos)
    with redirect_stdout(sys.stderr):
        sweep = MultiView(model_dir)(photos)
        torch.cuda.empty_cache()
        if rebuilding:
            sweep = restore(sweep, report, doc["scale_factor"])
            sweep, stats = adjust(sweep, observations)
            sweep, stats["depth_samples"] = correct_depth(sweep, observations)
            if not stats["depth_samples"]:
                raise ValueError("No consistent landmark depths")
            stats["input_scale"] = doc["scale_factor"]
            refinement = observations, stats, originals
        baseline = np.linalg.norm(sweep.poses[:, :3, 3], axis=1).max()
        if baseline < 0.005 * np.nanmedian(sweep.frames[0].depth):
            raise ValueError("Too little camera translation. Walk slowly past the scene")
        vertices, sweep, before, after = optimize(sweep, steps, budget, fixed=rebuilding)
    from .hybrid import build, rescale

    extra = {}
    if output.suffix.lower() == ".zip":
        with redirect_stdout(sys.stderr):
            holdout = _evaluate(vertices, sweep, ids, held) if held else None
            extra = build(
                output,
                vertices,
                sweep,
                ids,
                resolution=resolution,
                anchor=anchor,
                distance=distance,
                review=True,
                holdout=holdout,
                refinement=refinement,
            )
    else:
        sweep, vertices, _ = rescale(sweep, vertices, anchor, distance)
        write_scene(output, vertices, sweep, ids)
    if refinement is not None:
        extra["refinement"] = stats
    return {
        "output": str(output),
        "gaussians": len(vertices),
        "input_frames": ids,
        "steps": steps,
        "initial_rgb_mae": before,
        "fitted_rgb_mae": after,
        **extra,
    }

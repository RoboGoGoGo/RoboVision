"""Refine reviewed camera tracks and depth maps before fusing a new scan."""

import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from ..rgbmap import Sweep
from .video import cameras, triangulate


def _inputs(path):
    if Path(path).stat().st_size > 220 * 1024**2:
        raise ValueError("Survey ZIP exceeds 220 MiB")
    with ZipFile(path) as z:

        def read(key, limit):
            info = z.getinfo(key)
            if info.compress_type or info.file_size > limit:
                raise ValueError("Unsupported survey entry")
            data = z.read(info)
            if key != "scene.json" and hashlib.sha256(data).hexdigest() != doc["sha256"][key]:
                raise ValueError("Survey checksum mismatch")
            return data

        doc = json.loads(read("scene.json", 65536))
        report = json.loads(read("review.json", 512 * 1024))
        ids = report["frames"]
        w, h = report["size"]
        if (
            doc["schema"] != "robovision/hybrid/1"
            or report["schema"] != "robovision/video-survey/1"
            or not 3 <= len(ids) <= 32
            or ids != sorted(set(ids))
            or any(type(i) is not int or not 0 <= i < 1800 for i in ids)
            or ids != doc["input_frames"]
            or len(report["views"]) != len(ids)
            or not 8 <= min(w, h) <= max(w, h) <= 768
            or not 1e-6 < doc["scale_factor"] < 1e6
            or len(report["landmarks"]) > 96
        ):
            raise ValueError("Invalid survey metadata")
        for t in report["landmarks"]:
            obs = t["obs"]
            if not isinstance(obs, dict) or len(obs) > len(ids):
                raise ValueError("Invalid survey observations")
            for key, (x, y) in obs.items():
                if key not in {str(i) for i in range(len(ids))} or not (0 <= x < w and 0 <= y < h):
                    raise ValueError("Invalid survey pixel")

        originals = {}

        def photo(name):
            raw = read(name + ".jpg", 2 * 1024**2)
            originals[name + ".jpg"] = raw
            with Image.open(io.BytesIO(raw), formats=["JPEG"]) as image:
                if image.size != (w, h):
                    raise ValueError("Mismatched survey image")
                return image.convert("RGB")

        held = None
        if report["holdout"]:
            frame = report["holdout"]["frame"]
            if type(frame) is not int or frame in ids or not ids[0] < frame < ids[-1]:
                raise ValueError("Invalid withheld frame")
            held = (frame, photo("held"))
            photo("predicted")
        return doc, report, [photo(f"view-{i}") for i in range(len(ids))], held, originals


def inputs(path):
    try:
        return _inputs(path)
    except (
        BadZipFile,
        OSError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        ValueError,
    ) as exc:
        raise ValueError("Expected an intact video survey ZIP") from exc


def restore(estimate, report, scale):
    """Use the captured camera path. Only the dense depths need fresh inference."""
    frames = []
    poses = []
    for f, v in zip(estimate.frames, report["views"], strict=True):
        pose = np.eye(4)
        pose[:3, :3] = np.array(v["R"]).T
        pose[:3, 3] = v["pos"]
        poses.append(pose)
        frames.append(replace(f, intrinsics=tuple(v["k"]), depth=f.depth * scale))
    return Sweep(tuple(frames), np.stack(poses))


def adjust(sweep, observations):
    """Bundle adjustment with pose priors. Keep weakly observed cameras fixed."""
    views = cameras(sweep)
    tracks = []
    for obs in observations:
        fit = triangulate(views, obs)
        if not fit["issues"]:
            tracks.append((obs, fit["xyz"]))
    if len(tracks) < 6:
        raise ValueError("Need six screened landmarks to refine cameras")
    pairs = [(j, int(i), xy) for j, (obs, _) in enumerate(tracks) for i, xy in obs.items()]
    point, view = np.array([p[:2] for p in pairs]).T
    pixels = np.array([p[2] for p in pairs])
    k = np.array([f.intrinsics for f in sweep.frames])[view]
    ids = np.flatnonzero(np.bincount(view, minlength=len(views)) >= 6)
    ids = ids[ids != 0]
    if not len(ids):
        raise ValueError("Need six screened landmarks in a shared view")
    xyz = np.array([x for _, x in tracks])
    length = np.median(np.linalg.norm(xyz - sweep.poses[view[0], :3, 3], axis=1))
    n = len(ids) * 6

    # Optimize small local rotations and translations in units of scene depth.
    def unpack(x):
        delta = x[:n].reshape(-1, 6)
        poses = sweep.poses.copy()
        poses[ids, :3, :3] = poses[ids, :3, :3] @ Rotation.from_rotvec(delta[:, :3]).as_matrix()
        poses[ids, :3, 3] += delta[:, 3:] * length
        return poses, xyz + x[n:].reshape(-1, 3) * length

    def residual(x):
        poses, points = unpack(x)
        p = poses[view]
        local = np.einsum("nji,nj->ni", p[:, :3, :3], points[point] - p[:, :3, 3])
        uv = local[:, :2] / np.maximum(local[:, 2:], 1e-6) * k[:, :2] + k[:, 2:]
        return np.r_[(uv - pixels).ravel(), x[:n] / 0.005, x[n:] / 0.05]

    x = np.zeros(n + xyz.size)
    pattern = lil_matrix((pixels.size + len(x), len(x)), dtype=int)
    index = np.arange(len(x))
    pattern[pixels.size + index, index] = 1
    for row, (j, i, _) in enumerate(pairs):
        pattern[2 * row : 2 * row + 2, n + 3 * j : n + 3 * j + 3] = 1
        if i in ids:
            col = 6 * int(np.searchsorted(ids, i))
            pattern[2 * row : 2 * row + 2, col : col + 6] = 1
    solution = least_squares(
        residual,
        x,
        jac_sparsity=pattern.tocsr(),
        loss="soft_l1",
        bounds=(-0.03, 0.03),
        max_nfev=40,
        x_scale="jac",
    )

    def errors(scene):
        v = cameras(scene)
        fits = [triangulate(v, obs) for obs, _ in tracks]
        if any("errors" not in f for f in fits):
            raise ValueError("Refinement lost a visible landmark")
        err = [e for f in fits for e in f["errors"].values()]
        return float(np.sqrt(np.mean(np.square(err)))), fits

    before, _ = errors(sweep)
    for factor in (1.0, 0.5, 0.25, 0.125, 0.0625):
        poses, _ = unpack(solution.x * factor)
        candidate = Sweep(sweep.frames, poses)
        after, fits = errors(candidate)
        if after <= before + 1e-7 and not any(f["issues"] for f in fits):
            break
    else:
        raise ValueError("Refinement did not preserve screened tracks")
    stats = {
        "tracks": len(tracks),
        "adjusted_views": ids.tolist(),
        "before_px": before,
        "after_px": after,
        "max_shift_m": float(np.linalg.norm(poses[:, :3, 3] - sweep.poses[:, :3, 3], axis=1).max()),
    }
    return candidate, stats


def correct_depth(sweep, observations):
    """Blend local log-depth corrections on nearby surfaces, away from depth jumps."""
    views = cameras(sweep)
    samples = [[] for _ in views]
    for obs in observations:
        fit = triangulate(views, obs)
        if fit["issues"]:
            continue
        for key, (x, y) in obs.items():
            i = int(key)
            pose = sweep.poses[i]
            z = (np.asarray(fit["xyz"]) - pose[:3, 3]) @ pose[:3, 2]
            depth = sweep.frames[i].depth
            d = depth[min(round(y), depth.shape[0] - 1), min(round(x), depth.shape[1] - 1)]
            if np.isfinite(d) and d > 0 and 0.8 < z / d < 1.25:
                samples[i].append((x, y, d, np.log(z / d)))
    frames = []
    for f, marks in zip(sweep.frames, samples, strict=True):
        depth = f.depth
        h, w = depth.shape
        weight = np.full_like(depth, 0.5)
        delta = np.zeros_like(depth)
        radius = max(4, round(min(w, h) * 0.12))
        for x, y, d, shift in marks:
            ys = slice(max(0, int(y) - 2 * radius), min(h, int(y) + 2 * radius + 1))
            xs = slice(max(0, int(x) - 2 * radius), min(w, int(x) + 2 * radius + 1))
            v, u = np.ogrid[ys, xs]
            dz = depth[ys, xs] / d - 1
            spatial = ((u - x) ** 2 + (v - y) ** 2) / radius**2
            a = np.where(abs(dz) < 0.12, np.exp(-0.5 * (spatial + (dz / 0.05) ** 2)), 0)
            weight[ys, xs] += a
            delta[ys, xs] += a * shift
        frames.append(replace(f, depth=depth * np.exp(np.clip(delta / weight, -0.1, 0.1))))
    return Sweep(tuple(frames), sweep.poses), sum(map(len, samples))

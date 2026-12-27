"""Validate survey measurements and initialize cameras from a planar rectangle."""

import numpy as np

from ._solver import cam_R

CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))


def _pose(pixels, pitch, size, focal):
    # Map Z=0 into normalized image coordinates, then orthogonalize the two axes.
    uv = np.asarray(pixels, float)
    edges = np.roll(uv, -1, axis=0) - uv
    cross = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if not (cross < -1).all():
        raise ValueError(
            "Mark A, B, C, D counterclockwise in each image, starting at the same corner"
        )
    rows = []
    for (x, y), (u, v) in zip(np.array(CORNERS) * pitch, (uv - size / 2) / focal, strict=True):
        rows.extend([[x, y, 1, 0, 0, 0, -x * u, -y * u], [0, 0, 0, x, y, 1, -x * v, -y * v]])
    a, b, t = np.r_[np.linalg.solve(rows, ((uv - size / 2) / focal).ravel()), 1].reshape(3, 3).T
    scale = 2 / (np.linalg.norm(a) + np.linalg.norm(b))
    left, _, right = np.linalg.svd(np.column_stack((a, b, np.cross(a, b))))
    R = left @ right
    eye = -R.T @ (t * scale)
    yaw = np.arctan2(R[2, 1], R[2, 0])
    pitch_angle = np.arcsin(np.clip(R[2, 2], -1, 1))
    flat = cam_R([yaw, pitch_angle, 0])
    roll = np.arctan2(-R[0] @ flat[1], R[0] @ flat[0])
    return [*eye.tolist(), *np.degrees([yaw, pitch_angle, roll]).tolist()]


def prepare(data):
    cfg = dict(data)
    size = np.asarray(cfg["image_size"])
    if size.shape != (2,) or size.dtype.kind not in "iu" or min(size) < 8:
        raise ValueError("Expected image_size [width, height] in pixels")
    frames = set()
    omitted = []

    def mark(frame, px):
        if str(int(frame)) != str(frame) or int(frame) < 0:
            raise ValueError("Use nonnegative integer frame IDs")
        frames.add(str(frame))
        p = np.asarray(px)
        if p.shape != (2,) or p.dtype.kind not in "iuf" or not ((p >= 0) & (p < size)).all():
            raise ValueError(f"Mark outside image in frame {frame}")

    focal = cfg.get("focal_guess", 0.72 * max(size))
    if focal <= 0 or cfg.get("scale_hint", 1) <= 0:
        raise ValueError("Use positive focal_guess and scale_hint")
    if "reference" in cfg:
        if any(key in cfg for key in ("room", "grids", "surfaces", "cameras")):
            raise ValueError("Use reference alone or explicit grids and cameras")
        ref = cfg["reference"]
        pitch = np.asarray(ref["size_m"], float)
        if pitch.shape != (2,) or not (pitch > 0).all():
            raise ValueError("Supply two positive rectangle lengths in metres")
        observations = []
        cfg["cameras"] = {}
        for frame, pixels in ref["obs"].items():
            if len(pixels) != 4:
                raise ValueError(f"Mark all four reference corners on frame {frame}")
            for (i, j), px in zip(CORNERS, pixels, strict=True):
                mark(frame, px)
                observations.append({"frame": int(frame), "i": i, "j": j, "px": px})
            cfg["cameras"][frame] = _pose(pixels, pitch, size, focal)
        cfg["grids"] = [{"pitch": pitch.tolist(), "origin": [0, 0], "obs": observations}]
    for frame, pose in cfg.get("cameras", {}).items():
        if len(pose) not in (5, 6) or str(int(frame)) != frame:
            raise ValueError("Expected camera guesses [x, y, z, yaw, pitch, optional roll]")
    for grid in cfg.get("grids", []):
        if not (np.broadcast_to(np.asarray(grid["pitch"], float), (2,)) > 0).all():
            raise ValueError("Grid pitch must be positive")
        seen = set()
        for obs in grid["obs"]:
            mark(obs["frame"], obs["px"])
            key = (int(obs["frame"]), obs["i"], obs["j"])
            if key in seen:
                raise ValueError("Duplicate grid corner in one frame")
            seen.add(key)
    cfg["points"] = {name: dict(pt) for name, pt in cfg.get("points", {}).items()}
    for name, point in cfg["points"].items():
        if not name.strip():
            raise ValueError("Name every landmark")
        valid = {}
        for frame, px in point.get("obs", {}).items():
            # Some upstream fixtures include noisy marks beyond the image edge.
            xy = np.asarray(px)
            if xy.shape == (2,) and xy.dtype.kind in "iuf" and ((xy < 0) | (xy >= size)).any():
                omitted.append(
                    {"name": name, "frame": frame, "pixel": px, "reason": "outside image"}
                )
                continue
            mark(frame, px)
            valid[frame] = px
        point["obs"] = valid
    for r in cfg.get("relations", []):
        names = r["points"]
        if not names or len(set(names)) != len(names) or not set(names) <= cfg["points"].keys():
            raise ValueError("Use distinct, known landmarks in relations")
        if r.get("sigma", 0.02) <= 0:
            raise ValueError("Relation sigma must be positive")
        if r["type"] == "distance" and (len(names) != 2 or r["value"] <= 0):
            raise ValueError("Distances require two points and a positive length")
    if len(frames) < 2:
        raise ValueError("Mark at least two frames from different viewpoints")
    if "reference" in cfg and frames != set(cfg["cameras"]):
        raise ValueError("Mark the reference rectangle in every frame")
    return cfg, sorted(frames, key=int), omitted

"""Survey sparse landmarks with the fixed, refined cameras of a Gaussian scan."""

import io
import json

import numpy as np
from PIL import Image

from . import _baseline


def cameras(sweep):
    return [
        {"k": list(f.intrinsics), "pos": p[:3, 3].tolist(), "R": p[:3, :3].T.tolist()}
        for f, p in zip(sweep.frames, sweep.poses, strict=True)
    ]


def triangulate(views, obs):
    """Intersect measured rays, then minimize pixel error with fixed cameras.

    Pixel coordinates are zero-based and camera axes are right/down/forward.
    Uncertainty is conditional on camera poses, intrinsics and scale.
    """
    if not isinstance(obs, dict) or len(obs) < 2:
        return {"issues": ["Mark this point in two or more views"]}
    indices = np.array([int(i) for i in obs])
    if min(indices) < 0 or max(indices) >= len(views) or len(set(indices)) != len(obs):
        raise ValueError("Invalid view indices")
    used = [views[i] for i in indices]
    xy = np.array(list(obs.values()), float)
    R = np.array([v["R"] for v in used], float)
    pos = np.array([v["pos"] for v in used], float)
    k = np.array([v["k"] for v in used], float)
    n = len(used)
    if (
        xy.shape != (n, 2)
        or k.shape != (n, 4)
        or R.shape != (n, 3, 3)
        or pos.shape != (n, 3)
        or not all(np.isfinite(x).all() for x in (xy, k, R, pos))
        or (k[:, :2] <= 0).any()
    ):
        raise ValueError("Expected finite cameras and marks")
    rays = np.c_[(xy - k[:, 2:]) / k[:, :2], np.ones(n)]
    rays = np.einsum("nji,nj->ni", R, rays)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    normal = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    xyz = np.linalg.lstsq(normal.sum(0), np.einsum("nij,nj->i", normal, pos), rcond=None)[0]
    for step in range(6):
        camera = np.einsum("nij,nj->ni", R, xyz - pos)
        z = camera[:, 2:]
        if (z <= 1e-5).any():
            return {"issues": ["Point behind a camera"]}
        uv = camera[:, :2] / z
        predicted = uv * k[:, :2] + k[:, 2:]
        residual = predicted - xy
        J = ((R[:, :2] - uv[:, :, None] * R[:, 2:]) * (k[:, :2] / z)[:, :, None]).reshape(-1, 3)
        if step < 5:
            xyz -= np.linalg.lstsq(J, residual.ravel(), rcond=None)[0]
    errors = np.linalg.norm(residual, axis=1)
    angle = _baseline(xyz, used)
    issues = []
    if angle < 2 or np.linalg.matrix_rank(J) < 3:
        issues.append("Low parallax")
    if errors.max() > 5:
        issues.append("Check marks")
    if not issues and n < 3:
        issues.append("Needs a third view")
    sigma = max(1.0, np.sqrt(np.sum(errors**2) / max(1, 2 * n - 3)))
    stderr = np.linalg.norm(np.linalg.pinv(J), axis=1) * sigma
    if max(stderr) > 0.05:
        issues.append("High uncertainty")
    return {
        "issues": issues,
        "xyz": xyz.tolist(),
        "stderr": stderr.tolist(),
        "angle": float(angle),
        "errors": dict(zip(obs, errors.tolist(), strict=True)),
        "projected": dict(zip(obs, predicted.tolist(), strict=True)),
    }


def landmarks(sweep, views):
    """Follow textured corners with depth-guided forward/backward optical flow."""
    import cv2 as cv

    tracks = []
    previous = None
    active = []
    for i, (f, pose) in enumerate(zip(sweep.frames, sweep.poses, strict=True)):
        gray = cv.cvtColor(f.rgb, cv.COLOR_RGB2GRAY)
        h, w = gray.shape
        mask = np.full_like(gray, 255)
        retained = []
        if active:
            xy = np.float32([t[str(i - 1)] for t in active])
            old = sweep.frames[i - 1]
            z = old.depth[tuple(xy.astype(int).T[::-1])]
            old_k = np.array(old.intrinsics)
            rays = np.c_[(xy - old_k[2:]) / old_k[:2], np.ones(len(xy))]
            transform = np.linalg.inv(pose) @ sweep.poses[i - 1]
            cam = (rays * z[:, None]) @ transform[:3, :3].T + transform[:3, 3]
            expected = (
                cam[:, :2] / np.maximum(0.001, cam[:, 2:]) * f.intrinsics[:2] + f.intrinsics[2:]
            )
            valid = (
                (cam[:, 2] > 0)
                & np.isfinite(expected).all(1)
                & (expected >= 0).all(1)
                & (expected < [w, h]).all(1)
            )
            expected[~valid] = xy[~valid]
            options = {"winSize": (21, 21), "maxLevel": 2, "flags": cv.OPTFLOW_USE_INITIAL_FLOW}
            nxt, ok, err = cv.calcOpticalFlowPyrLK(
                previous, gray, xy, expected.astype(np.float32), **options
            )
            back, ok2, _ = cv.calcOpticalFlowPyrLK(gray, previous, nxt, xy.copy(), **options)
            valid &= (
                (ok[:, 0] > 0)
                & (ok2[:, 0] > 0)
                & (err[:, 0] < 24)
                & (np.linalg.norm(back - xy, axis=1) < 1.5)
            )
            valid &= (
                (np.linalg.norm(nxt - expected, axis=1) < max(12, 0.05 * w))
                & (nxt >= 2).all(1)
                & (nxt < [w - 2, h - 2]).all(1)
            )
            for j in np.flatnonzero(valid):
                track = active[j]
                track[str(i)] = nxt[j].tolist()
                retained.append(track)
                cv.circle(mask, tuple(nxt[j].astype(int)), 18, 0, -1)
        if i <= len(views) - 3 and len(retained) < 100:
            corners = cv.goodFeaturesToTrack(
                gray, 100 - len(retained), 0.012, 22, mask=mask, blockSize=5
            )
            if corners is not None:
                for p in corners[:, 0]:
                    track = {str(i): p.tolist()}
                    tracks.append(track)
                    retained.append(track)
        previous, active = gray, retained
    candidates = []
    for t in tracks:
        if len(t) < 3:
            continue
        obs = {key: np.round(p, 2).tolist() for key, p in t.items()}
        fit = triangulate(views, obs)
        if "xyz" in fit:
            candidates.append({"obs": obs, **fit})
    candidates.sort(key=lambda t: (bool(t["issues"]), -len(t["obs"]), max(t["errors"].values())))
    return candidates[:64]


def _jpeg(photo):
    buf = io.BytesIO()
    photo.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def review_files(sweep, ids, holdout, refinement=None):
    views = cameras(sweep)
    if refinement is None:
        tracks = landmarks(sweep, views)
    else:
        observations, stats, originals = refinement
        tracks = [{"obs": obs, **triangulate(views, obs)} for obs in observations]
    h, w = sweep.frames[0].rgb.shape[:2]
    report = {
        "schema": "robovision/video-survey/1",
        "size": [w, h],
        "frames": ids,
        "views": views,
        "landmarks": tracks,
        "holdout": None,
    }
    files = {f"view-{i}.jpg": _jpeg(Image.fromarray(f.rgb)) for i, f in enumerate(sweep.frames)}
    if holdout is not None:
        metrics, photo, render = holdout
        files["held.jpg"] = _jpeg(photo)
        files["predicted.jpg"] = _jpeg(render)
        report["holdout"] = metrics
    if refinement is not None:
        if holdout is not None:

            def jpeg_error(raw):
                with Image.open(io.BytesIO(raw)) as im:
                    return float(
                        np.mean(np.abs(np.asarray(photo, float) - np.asarray(im.convert("RGB"))))
                        / 255
                    )

            stats["before_rgb"] = jpeg_error(originals["predicted.jpg"])
            stats["after_rgb"] = jpeg_error(files["predicted.jpg"])
        files.update({k: v for k, v in originals.items() if k != "predicted.jpg"})
        report["refinement"] = stats
    files["review.json"] = json.dumps(report, allow_nan=False, separators=(",", ":")).encode()
    return files, {
        "landmarks": len(tracks),
        "screened": sum(not t["issues"] for t in tracks),
        "holdout": report["holdout"],
    }

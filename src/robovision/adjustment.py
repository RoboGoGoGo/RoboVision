"""Robust joint refinement of sparse feature tracks and calibrated camera poses."""

import numpy as np
from scipy.sparse import bsr_matrix
from scipy.spatial.transform import Rotation


def _tracks(edges, features, frames, poses):
    # A feature is identified by its image index and its local descriptor index.
    groups = {}
    for i, j, a, b in edges:
        for x, y in zip(a, b, strict=True):
            left, right = (i, int(x)), (j, int(y))
            first = groups.get(left, {i: left})
            second = groups.get(right, {j: right})
            if first.keys() & second.keys():
                continue
            group = {**first, **second}
            for key in group.values():
                groups[key] = group
    tracks = [g for key, g in groups.items() if key == next(iter(g.values()))]
    if not tracks:
        return None
    ids, views, keys = np.array([(n, i, k) for n, g in enumerate(tracks) for i, k in g.values()]).T
    uv = np.array([features[i][0][k] for i, k in zip(views, keys, strict=True)])
    intrinsics = np.array([f.intrinsics for f in frames])[views]
    rays = np.column_stack(((uv - intrinsics[:, 2:]) / intrinsics[:, :2], np.ones(len(uv))))
    z = np.zeros(len(uv))
    for i, f in enumerate(frames):
        if f.depth is not None:
            x, y = np.rint(uv[views == i]).astype(int).T
            h, w = f.depth.shape
            z[views == i] = f.depth[y.clip(0, h - 1), x.clip(0, w - 1)]
    z[~np.isfinite(z) | (z <= 0)] = 0
    r = poses[views, :3, :3]
    centers = -(r.transpose(0, 2, 1) @ poses[views, :3, 3, None])[:, :, 0]
    direction = (r.transpose(0, 2, 1) @ rays[:, :, None])[:, :, 0]
    point = centers + direction * z[:, None]
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    a = np.eye(3) - direction[:, :, None] * direction[:, None, :]
    a += (z > 0)[:, None, None] * 0.1 * np.eye(3)
    hess = np.zeros((len(tracks), 3, 3))
    rhs = np.zeros((len(tracks), 3))
    np.add.at(hess, ids, a)
    np.add.at(rhs, ids, (a @ point[:, :, None])[:, :, 0])
    xyz = (np.linalg.inv(hess + 1e-9 * np.eye(3)) @ rhs[:, :, None])[:, :, 0]
    return ids, views, uv, intrinsics, z, xyz


def _project(poses, xyz, ids, views, uv, k, z):
    r = poses[views, :3, :3]
    p = (r @ xyz[ids, :, None])[:, :, 0] + poses[views, :3, 3]
    inv = 1 / np.maximum(p[:, 2], 1e-6)
    pixels = p[:, :2] * inv[:, None] * k[:, :2] + k[:, 2:]
    residual = np.column_stack((pixels - uv, np.where(z > 0, (p[:, 2] - z) * 180, 0)))
    return p, residual


def refine_cameras(poses, frames, features, edges, baseline):
    """Use block elimination so the dense solve depends on cameras, not landmarks."""
    poses = np.stack(poses)
    dataset = _tracks(edges, features, frames, poses)
    if dataset is None:
        return poses, None
    ids, views, uv, k, z, xyz = dataset
    p, e = _project(poses, xyz, ids, views, uv, k, z)
    ok = (p[:, 2] > 0) & (np.linalg.norm(e[:, :2], axis=1) < 6)
    z[abs(e[:, 2]) > 6] = 0
    ok &= np.bincount(ids, weights=ok)[ids] >= 2
    ids, views, uv, k, z = (v[ok] for v in (ids, views, uv, k, z))
    if len(ids) < 20 or np.min(np.bincount(views, minlength=len(poses))) < 8:
        return poses, None
    ids, index = np.unique(ids, return_inverse=True)
    xyz = xyz[ids]
    ids = index
    n = len(poses) - 1

    # One 3x6 block per observed landmark-camera pair. BSR keeps storage
    # proportional to observations even on long trajectories with loop closures.
    active = np.flatnonzero(views > 0)
    active = active[np.argsort(ids[active], kind="stable")]
    columns = views[active] - 1
    ptr = np.r_[0, np.cumsum(np.bincount(ids[active], minlength=len(xyz)))]
    shape = (3 * len(xyz), 6 * n)

    # RGB has no independent axial constraints. Reduce the influence of
    # isolated mismatches with a Cauchy loss below one pixel. Retain the
    # softer loss for metric tracks with noisier depth residuals.
    rgb_only = baseline is not None and not np.any(z)
    width = 0.65

    # Each camera has six increments. Keep the first camera fixed.
    def loss(e):
        if rgb_only:
            return np.log1p((e / width) ** 2).sum()
        return np.sum(np.sqrt(1 + e**2) - 1)

    p, e = _project(poses, xyz, ids, views, uv, k, z)
    initial = float(np.median(np.linalg.norm(e[:, :2], axis=1)))
    damping = 1e-4
    for _ in range(20 if rgb_only else 12):
        j = np.zeros((len(ids), 3, 3))
        j[:, 0, 0] = k[:, 0] / p[:, 2]
        j[:, 1, 1] = k[:, 1] / p[:, 2]
        j[:, :2, 2] = -k[:, :2] * p[:, :2] / p[:, 2:] ** 2
        j[:, 2, 2] = 180 * (z > 0)
        weight = (1 + (e / width) ** 2) ** -0.5 if rgb_only else (1 + e * e) ** -0.25
        j *= weight[:, :, None]
        err = (e * weight)[:, :, None]
        ja = j @ poses[views, :3, :3]
        cross = np.zeros_like(j)
        cross[:, 0, 1], cross[:, 0, 2] = p[:, 2], -p[:, 1]
        cross[:, 1, 0], cross[:, 1, 2] = -p[:, 2], p[:, 0]
        cross[:, 2, 0], cross[:, 2, 1] = p[:, 1], -p[:, 0]
        jb = np.concatenate((j @ cross, j), axis=2)
        at = ja.transpose(0, 2, 1)
        bt = jb.transpose(0, 2, 1)
        aa = np.zeros((len(xyz), 3, 3))
        blocks = at[active] @ jb[active]
        ag = np.zeros((len(xyz), 3, 1))
        bb = np.zeros((6 * n, 6 * n))
        bg = np.zeros((6 * n, 1))
        np.add.at(aa, ids, at @ ja)
        np.add.at(ag, ids, at @ err)
        for i in range(n):
            s = slice(i * 6, i * 6 + 6)
            m = views == i + 1
            bb[s, s] = (bt[m] @ jb[m]).sum(0)
            bg[s] = (bt[m] @ err[m]).sum(0)
        inv = np.linalg.inv(aa + np.eye(3) * damping * 1e5)
        ab = bsr_matrix((blocks, columns, ptr), shape=shape)
        left = bsr_matrix((inv[ids[active]] @ blocks, columns, ptr), shape=shape).T
        system = bb - (left @ ab).toarray()
        delta = np.linalg.solve(
            system + np.diag(np.maximum(1, bb.diagonal()) * damping),
            left @ ag.reshape(-1, 1) - bg,
        )
        landmarks = xyz - (inv @ (ag + (ab @ delta).reshape(-1, 3, 1)))[:, :, 0]
        candidate = poses.copy()
        step = delta.reshape(n, 6)
        candidate[1:, :3] = Rotation.from_rotvec(step[:, :3]).as_matrix() @ poses[1:, :3]
        candidate[1:, :3, 3] += step[:, 3:]
        if baseline is not None:
            scale = baseline / np.linalg.norm(candidate[1, :3, 3])
            candidate[:, :3, 3] *= scale
            landmarks *= scale
        q, residual = _project(candidate, landmarks, ids, views, uv, k, z)
        if np.all(q[:, 2] > 0) and loss(residual) < loss(e):
            poses, xyz, p, e = candidate, landmarks, q, residual
            damping = max(1e-9, damping * 0.25)
            if np.linalg.norm(delta) < 1e-7:
                break
        else:
            damping *= 10
    return poses, {
        "landmarks": len(xyz),
        "loss": "cauchy" if rgb_only else "soft_l1",
        "initial_median_px": initial,
        "final_median_px": float(np.median(np.linalg.norm(e[:, :2], axis=1))),
    }

"""Source selection for texture atlases with CPU and CUDA visibility tests."""

import numpy as np

DIRECTIONS = {"front": (0, -1, 0), "right": (1, 0, 0), "top": (0, 0, 1)}


def _cpu(view, matrix, centers, normals, epsilon):
    q = centers @ matrix[:, :3].T + matrix[:, 3]
    if isinstance(view.projection, str):
        direction = np.array(DIRECTIONS[view.projection])
        facing = normals @ direction
        depth = -centers @ direction
    else:
        eye = np.linalg.solve(matrix[:, :3], -matrix[:, 3])
        ray = eye - centers
        facing = (normals * ray).sum(axis=1) / np.maximum(np.linalg.norm(ray, axis=1), 1e-9)
        depth = q[:, 2]
    h, w = view.mask.shape
    pixel = q[:, :2] / np.maximum(q[:, 2:], 1e-9)
    u, v = np.floor(np.clip(pixel + 0.5, 0, [w - 1, h - 1])).astype(int).T
    valid = (
        (q[:, 2] > 0)
        & (pixel >= -0.5).all(1)
        & (pixel < [w - 0.5, h - 0.5]).all(1)
        & view.mask[v, u]
    )
    zbuf = np.full((h, w), np.inf)
    np.minimum.at(zbuf, (v[valid], u[valid]), depth[valid])
    valid &= depth <= zbuf[v, u] + epsilon
    if view.depth is not None:
        d = view.depth[v, u]
        valid &= (d <= 0) | ~np.isfinite(d) | (depth <= d + epsilon + 0.005)
    return np.where(valid, facing, 0), v * w + u


def _cuda(views, matrices, centers, normals, epsilon, device):
    import torch

    def array(a):
        return torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)

    points = array(centers)
    normal = array(normals)
    h, w = views[0].mask.shape
    # Limit both dense frame buffers and batches of projected triangles.
    batch = min(8, max(1, 4_000_000 // (h * w)), max(1, 1_000_000 // len(centers)))
    for start in range(0, len(views), batch):
        group = views[start : start + batch]
        m = matrices[start : start + batch]
        matrix = array(m)
        q = points @ matrix[:, :, :3].transpose(1, 2) + matrix[:, None, :, 3]
        z = q[:, :, 2]
        xy = torch.floor(q[:, :, :2] / z.clamp_min(1e-9)[:, :, None] + 0.5).long()
        u, v = xy.unbind(2)
        idx = v.clamp(0, h - 1) * w + u.clamp(0, w - 1)
        valid = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        masks = torch.as_tensor(np.stack([view.mask for view in group]), device=device)
        valid &= masks.flatten(1).gather(1, idx)
        zbuf = points.new_full((len(group), h * w), float("inf"))
        zbuf.scatter_reduce_(1, idx, z.masked_fill(~valid, float("inf")), "amin")
        valid &= z <= zbuf.gather(1, idx) + epsilon
        if any(view.depth is not None for view in group):
            depth = array(
                [view.depth if view.depth is not None else np.zeros((h, w)) for view in group]
            )
            d = depth.flatten(1).gather(1, idx)
            valid &= (d <= 0) | ~d.isfinite() | (z <= d + epsilon + 0.005)
        eyes = np.linalg.solve(m[:, :, :3], -m[:, :, 3:])
        ray = array(eyes[:, :, 0])[:, None, :] - points
        facing = (torch.nn.functional.normalize(ray, dim=2) * normal).sum(2)
        yield from zip(
            facing.masked_fill(~valid, 0).cpu().numpy(), idx.int().cpu().numpy(), strict=True
        )


def _gains(samples):
    """Estimate exposure offsets from shared surface points, ignoring black and clipped pixels."""
    if len(samples) < 2:
        return np.ones(len(samples))
    # Use a robust per-face reference, avoiding a quadratic all-camera comparison.
    values = np.stack(samples)
    valid = (values > 12) & (values < 242)
    shared = valid.sum(0) >= 2
    if shared.sum() < 32:
        return np.ones(len(samples))
    observed = values[:, shared]
    good = valid[:, shared]
    logs = np.where(good, np.log(np.maximum(1, observed)), np.nan)
    target = np.nanmedian(logs, axis=0)
    gains = []
    for x, m in zip(logs, good, strict=True):
        delta = np.median((target - x)[m]) if m.sum() >= 32 else 0.0
        gains.append(float(np.exp(np.clip(delta, -0.30, 0.30))) if abs(delta) > 0.015 else 1.0)
    return np.array(gains)


def _balance(samples):
    """Bound channel corrections and require improvement on held-out shared faces."""
    values = np.stack(samples).astype(float)
    valid = (values.min(2) > 12) & (values.max(2) < 242)
    shared = valid.sum(0) >= 2
    balance = np.ones((len(samples), 3))
    if shared.sum() < 96:
        return balance
    good = valid[:, shared]
    colors = values[:, shared]
    log = np.log(np.maximum(colors, 1))
    chroma = log - log.mean(2, keepdims=True)
    target = np.nanmedian(np.where(good[:, :, None], chroma, np.nan), axis=0)
    for i, seen in enumerate(good):
        if seen.sum() < 96:
            continue
        delta = (target - chroma[i])[seen]
        train = np.median(delta[::2], axis=0)
        shift = np.clip(train - train.mean(), -0.12, 0.12)
        test = delta[1::2]
        before = np.median(np.linalg.norm(test, axis=1))
        after = np.median(np.linalg.norm(test - shift, axis=1))
        if before > 0.025 and after < 0.75 * before:
            # Keep the luminance scale already chosen by the exposure fit.
            gain = np.exp(shift)
            channel_mean = colors[i, seen][::2].mean(0) * [0.299, 0.587, 0.114]
            gain *= channel_mean.sum() / (gain @ channel_mean)
            balance[i] = np.clip(gain, 0.88, 1.14)
    return balance


def select(scan, device, *, color=False, patches=False, stats=None):
    mesh = scan.mesh
    views = scan.views
    matrices = np.stack([view.matrix(scan.size) for view in views])
    centers = mesh.triangles_center + scan.origin
    epsilon = 2 * np.sqrt(mesh.area / len(centers))
    gpu = str(device).startswith("cuda") and all(
        not isinstance(v.projection, str) and v.mask.shape == views[0].mask.shape for v in views
    )
    if gpu:
        results = _cuda(views, matrices, centers, mesh.face_normals, epsilon, device)
    else:
        results = (
            _cpu(view, m, centers, mesh.face_normals, epsilon)
            for view, m in zip(views, matrices, strict=True)
        )
    scores = None
    if patches:
        from .patches import MAX_FACES, MAX_SAMPLES, optimize

        n, m = len(centers), len(views)
        if n <= MAX_FACES and n * m <= MAX_SAMPLES:
            scores = np.empty((n, m), np.float32)
            samples_rgb = np.empty((n, m, 3), np.uint8)
        elif stats is not None:
            stats["fallback"] = "patch_memory_limit"
    best = np.full(len(centers), 0.08)
    owner = np.full(len(centers), len(views))
    samples = []
    colors = []
    stride = max(1, len(centers) // 4096)
    # Prefer neighboring triangles from the same camera, without blending the
    # high-frequency source pixels that carry lettering and small markings.
    a, b = mesh.face_adjacency.T
    for i, (score, pixel) in enumerate(results):
        source = views[i].rgb.reshape(-1, 3)
        if scores is not None:
            scores[:, i] = score
            samples_rgb[:, i] = source[pixel]
        rgb = source[pixel[::stride]]
        if color or patches:
            colors.append(np.where((score[::stride] > 0.35)[:, None], rgb, 0))
        luminance = rgb @ np.array([0.299, 0.587, 0.114])
        samples.append(np.where(score[::stride] > 0.35, luminance, 0))
        neighbor = np.bincount(a, weights=score[b], minlength=len(centers))
        neighbor += np.bincount(b, weights=score[a], minlength=len(centers))
        rank = 0.8 * score + 0.2 / 3 * neighbor
        use = (score > 0.08) & (rank > best)
        owner[use] = i
        best[use] = rank[use]
    gains = (
        np.ones(len(views))
        if any(isinstance(v.projection, str) for v in views)
        else _gains(samples)
    )
    backend = "cuda" if gpu else "cpu"
    balance = np.ones((len(views), 3))
    if (
        (color or patches)
        and len(views) > 1
        and all(not isinstance(v.projection, str) for v in views)
    ):
        balance = _balance(colors)
    if stats is not None:
        stats["selection"] = "patches" if scores is not None else "local"
    if scores is not None:
        owner, info = optimize(mesh, owner, scores, samples_rgb, gains[:, None] * balance)
        if stats is not None:
            stats.update(info)
    return (owner, gains, backend, balance) if color else (owner, gains, backend)

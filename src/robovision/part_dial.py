"""Find a rotating index on a raised circular cap in the rectified face movie."""

import numpy as np
from scipy import ndimage

from .part_motion import PartMotion


def _regions(capture, tolerance):
    heights, colors = capture.heights, capture.colors
    valid = np.isfinite(heights) if heights is not None else None
    support = valid.mean(axis=0) >= 0.8 if valid is not None else np.ones(capture.face.shape, bool)
    where = True if valid is None else valid
    if colors is not None:
        # Keep chromatic motion separate from brightness and depth. Resampling
        # an oblique view can make static, high-contrast edges flicker together.
        chroma = np.zeros(support.shape, bool)
        bright = np.zeros(support.shape, bool)
        for k in range(3):
            channel = colors[..., k]
            a = np.min(channel, axis=0, initial=255, where=where)
            b = np.max(channel, axis=0, initial=0, where=where)
            bright |= (b.astype(np.int16) - a) > 44
            if k < 2:
                diff = np.subtract(channel, colors[..., k + 1], dtype=np.int16)
                low = np.min(diff, axis=0, initial=255, where=where)
                high = np.max(diff, axis=0, initial=-255, where=where)
                # Compressed RGB often loses color resolution on small indices.
                chroma |= (high - low) > (56 if heights is not None else 32)
                del diff
        yield from _patches(chroma, support)
        yield from _patches(bright, support)
    if heights is None:
        return
    low = np.min(heights, axis=0, initial=np.inf, where=where)
    high = np.max(heights, axis=0, initial=-np.inf, where=where)
    yield from _patches((high - low) > 3 * tolerance, support)


def _patches(changed, support):
    changed &= support
    labels, count = ndimage.label(ndimage.binary_dilation(changed))
    if count:
        sizes = np.bincount(labels[changed], minlength=count + 1)[1:]
        for i in np.argsort(-sizes)[:32]:
            if sizes[i] < 12:
                break
            if sizes[i] < 0.25 * support.sum():
                yield changed & (labels == i + 1)


def _cap(capture, region, tolerance):
    """Require a raised disc with a measurable rim, independently of marker color."""
    face = capture.face
    h = capture.heights[0]
    plane = np.nanmedian(capture.heights[:, region])
    v, u = np.nonzero(region)
    span = max(np.ptp(u) * face.pitch[0], np.ptp(v) * face.pitch[1])
    margin = max(2.5 * tolerance, 0.12 * span)
    labels, count = ndimage.label((h > plane - margin) & (h < plane + 2 * margin))
    if count == 0:
        return None
    counts = np.bincount(labels[region], minlength=count + 1)[1:]
    if counts.max() < 0.65 * region.sum():
        return None
    mask = labels == np.argmax(counts) + 1
    v, u = np.nonzero(mask)
    pitch = face.pitch
    radius = float(np.sqrt(len(u) * np.prod(pitch) / np.pi))
    if radius < 5 * max(pitch):
        return None
    center = face.point(u.mean(), v.mean(), min(float(plane), 0.0))
    if (center[face.side] - radius < face.bounds[0, face.side]).any() or (
        center[face.side] + radius > face.bounds[1, face.side]
    ).any():
        return None
    v_grid, u_grid = np.ogrid[: face.shape[0], : face.shape[1]]
    dist = np.hypot((u_grid - u.mean()) * pitch[0], (v_grid - v.mean()) * pitch[1])
    disc = dist <= radius
    quality = (mask & disc).sum() / (mask | disc).sum()
    if quality < 0.78:
        return None
    ring = (dist > 1.1 * radius) & (dist < 1.45 * radius)
    outside = h[ring & np.isfinite(h)]
    if len(outside) < max(12, 0.3 * ring.sum()):
        return None
    thickness = float(plane - np.median(outside))
    if not max(1.5 * tolerance, 0.08 * radius) < thickness <= 4 * radius:
        return None
    return disc, center, radius, thickness, float(quality)


def _signals(colors, depths, tolerance):
    """Candidate contrasts for colored, printed and embossed indices."""
    valid = np.isfinite(depths) if depths is not None else None
    if colors is not None:
        for pixels in (colors - colors.mean(axis=2, keepdims=True), colors):
            background = np.median(
                pixels[valid] if valid is not None else pixels.reshape(-1, 3), axis=0
            )
            contrast = np.linalg.norm(pixels - background, axis=2)
            yield contrast, 36.0, "rgb_index"
    if depths is not None:
        yield depths - np.nanmedian(depths), 2 * tolerance, "depth_index"


def pointer_weights(signal, valid, threshold):
    """Isolate one distinct marker, rejecting partial and oversized observations."""
    high = np.percentile(signal[valid], 98.5)
    if high < threshold:
        return None
    points = valid & (signal >= max(threshold, 0.52 * high))
    weights = np.where(points, np.minimum(signal, high), 0)
    total = weights.sum(axis=1)
    seen = (
        (points.sum(axis=1) >= 3)
        & (total > 0.38 * np.median(total))
        & (total < 2.5 * np.median(total))
    )
    if not seen[0] or seen.mean() < 0.8:
        return None
    return points, weights, total, seen


def _track(z, signal, valid, radius, pitch, threshold):
    """Fit a common-radius arc. Missing markers leave gaps in the trace."""
    observation = pointer_weights(signal, valid, threshold)
    if observation is None:
        return None
    return track_arc(z, radius, pitch, *observation)


def track_arc(z, radius, pitch, points, weights, total, seen):
    centers = (weights @ z) / np.maximum(total, 1e-12)
    orbit = np.median(abs(centers[seen]))
    if not 0.23 * radius < orbit < 0.93 * radius:
        return None
    residual = abs(centers[seen]) - orbit
    rms = float(np.sqrt(np.mean(residual**2)))
    if rms > max(0.6 * pitch, 0.12 * orbit) or abs(residual).max() > max(1.4 * pitch, 0.28 * orbit):
        return None
    # Reject lighting changes around the entire rim and split pointers.
    spread = (weights @ (abs(z) ** 2)) / np.maximum(total, 1e-12) - abs(centers) ** 2
    if np.median(spread[seen]) > (0.36 * radius) ** 2:
        return None
    angle = np.unwrap(np.angle(centers[seen]))
    angle -= angle[0]
    sign = 1 if angle.max() >= -angle.min() else -1
    angle *= sign
    travel = angle.max()
    if not 0.45 <= travel <= 2 * np.pi or angle.min() < -min(0.18, 0.18 * travel):
        return None
    if np.max(abs(np.diff(angle))) > min(1.3, 0.65 * travel):
        return None
    if ((angle > 0.15 * travel) & (angle < 0.85 * travel)).sum() < 3:
        return None
    q = np.full(len(seen), np.nan)
    q[seen] = angle.clip(0)
    cost = rms / orbit + 0.5 * (1 - seen.mean())
    return cost, q, sign, centers[0], rms, points[0]


def dial_motions(capture, *, tolerance):
    """Identify the dial and its angle history without a box or a color preset."""
    face = capture.face
    a, b = face.side
    occupied = np.zeros(face.shape, bool)
    for region in _regions(capture, tolerance):
        if np.count_nonzero(region & occupied) > 0.5 * region.sum():
            continue
        cap = _cap(capture, region, tolerance)
        if cap is None:
            continue
        disc, center, radius, thickness, quality = cap
        if np.any(disc & occupied):
            continue
        pixels = region & disc
        if pixels.sum() < 8:
            continue
        v, u = np.nonzero(pixels)
        x = face.bounds[0, a] + (u + 0.5) * face.pitch[0] - center[a]
        y = face.bounds[1, b] - (v + 0.5) * face.pitch[1] - center[b]
        z = x + 1j * y
        colors = capture.colors[:, pixels].astype(float) if capture.colors is not None else None
        depths = capture.heights[:, pixels]
        best = None
        for signal, threshold, source in _signals(colors, depths, tolerance):
            fit = _track(z, signal, np.isfinite(depths), radius, max(face.pitch), threshold)
            if fit is not None and (best is None or fit[0] < best[0]):
                best = (*fit, source)
        if best is None:
            continue
        _, q, sign, index, rms, marked, source = best
        axis = sign * np.cross(np.eye(3)[a], np.eye(3)[b])
        detail = {
            "axis": axis.tolist(),
            "center_m": center.tolist(),
            "radius_m": radius,
            "thickness_m": thickness,
            "index_m": [float(index.real), float(index.imag)],
        }
        if colors is not None:
            detail["index_rgb"] = np.median(colors[0, marked], axis=0).astype(int).tolist()
        occupied |= disc
        yield PartMotion(
            "dial",
            disc,
            q,
            tuple(axis),
            rms,
            float(np.isfinite(q).mean()),
            pivot=tuple(center),
            estimator=source,
            dial=detail,
            outline_iou=quality,
        )

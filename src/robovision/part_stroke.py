"""Recover small, spatially coherent translations close to depth sensor noise."""

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def components(active, delta, peak, tolerance):
    """Link neighboring cells only when both follow the same stroke, including pauses."""
    ids = np.full(active.shape, -1, np.int32)
    ids[active] = np.arange(np.count_nonzero(active))
    if not active.any():
        return
    src, dst = [], []
    for ax in (0, 1):
        first, second = (slice(None, -1), slice(None)), (slice(1, None), slice(None))
        if ax:
            first, second = first[::-1], second[::-1]
        selected = active[first] & active[second]
        v, u = np.nonzero(selected)
        vv, uu = v + (ax == 0), u + (ax == 1)
        # Compare tracks in bounded chunks rather than materializing an N by N affinity.
        for i in range(0, len(u), 4096):
            f = slice(i, i + 4096)
            a, b = (v[f], u[f]), (vv[f], uu[f])
            limit = 2 * tolerance + 0.12 * np.maximum(peak[a], peak[b])
            diff = abs(delta[:, a[0], a[1]] - delta[:, b[0], b[1]])
            valid = np.isfinite(diff)
            count = valid.sum(axis=0)
            agree = ((diff > limit) & valid).sum(axis=0) <= 0.05 * count
            keep = (count >= max(3, 0.5 * len(delta))) & agree
            src.append(ids[a][keep])
            dst.append(ids[b][keep])
    if not src:
        return
    src, dst = np.concatenate(src), np.concatenate(dst)
    n = int(active.sum())
    graph = coo_matrix((np.ones(len(src), np.uint8), (src, dst)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    support = np.bincount(labels)
    for k in np.argsort(-support, kind="stable")[:64]:
        if support[k] < 20:
            break
        mask = np.zeros_like(active)
        mask[active] = labels == k
        rows, cols = np.nonzero(mask)
        if min(np.ptp(rows), np.ptp(cols)) >= 3:
            yield mask


def _estimate(heights, mask):
    """Aggregate relative to each cell's typical height, then anchor at the first frame."""
    data = heights[:, mask]
    data = data - np.nanmedian(data, axis=0)
    seen = np.isfinite(data).mean(axis=1) >= 0.7
    if not seen[0] or seen.mean() < 0.8:
        return None
    track = np.full(len(data), np.nan)
    track[seen] = np.nanmedian(data[seen], axis=1)
    track -= track[0]
    return track, data


def _refine(heights, mask, trace, available, tolerance):
    """Grow a smoothed seed only where the raw histories support its displacement."""
    region = ndimage.binary_dilation(mask, iterations=2) & available
    valid = np.isfinite(trace)
    series = heights[:, region][valid]
    # A unit regression slope means a pixel follows the estimated shared stroke.
    y = series - np.nanmean(series, axis=0)
    x = trace[valid] - trace[valid].mean()
    support = np.isfinite(series)
    energy = x**2 @ support
    good = (energy > 0.65 * (x @ x)) & (support.mean(axis=0) >= 0.7)
    gain = x @ np.nan_to_num(y) / np.maximum(energy, 1e-20)
    good &= (gain >= 0.45) & (gain <= 1.65)
    good &= (abs(y - x[:, None]) <= tolerance).mean(axis=0) >= 0.68
    result = np.zeros_like(mask)
    result[region] = good
    # Close isolated pinholes without bridging independent neighboring keys.
    result = ndimage.convolve(result.astype(np.uint8), np.ones((3, 3)), mode="constant") >= 5
    labels, count = ndimage.label(result & available)
    if not count:
        return None
    votes = np.bincount(labels[mask], minlength=count + 1)[1:]
    if votes.max() < max(12, 0.32 * mask.sum()):
        return None
    return labels == 1 + np.argmax(votes)


def _verify(heights, seed, available, tolerance):
    initial = _estimate(heights, seed)
    if initial is None:
        return None
    trace, _ = initial
    if np.nanmax(abs(trace)) < 0.39 * tolerance:
        return None
    mask = _refine(heights, seed, trace, available, tolerance)
    if mask is None or mask.sum() < 24 or mask.sum() > 0.75 * available.sum():
        return None
    final = _estimate(heights, mask)
    if final is None:
        return None
    trace, data = final
    sign = 1 if np.nanmax(trace) >= -np.nanmin(trace) else -1
    trace *= sign
    maximum = np.nanmax(trace)
    if not 0.42 * tolerance <= maximum < 4.5 * tolerance:
        return None
    if np.nanmin(trace) < -0.22 * maximum or np.count_nonzero(trace > maximum * 0.5) < 3:
        return None
    if np.count_nonzero((trace > maximum * 0.2) & (trace < maximum * 0.8)) < 2:
        return None
    centered = sign * data - trace[:, None]
    residual = centered - np.nanmedian(centered, axis=0)
    consistent = abs(residual) < tolerance
    if consistent.mean() < 0.8:
        return None
    rms = float(np.sqrt(np.mean(residual[consistent] ** 2)))
    if maximum < max(1.35 * rms, 9 * rms / np.sqrt(mask.sum())):
        return None
    return mask, trace.clip(0), sign, rms, float(consistent.mean())


def short_strokes(capture, delta, valid, reserved, tolerance):
    """Use pooling to propose motions, then score on the unsmoothed recording."""
    if len(delta) < 7:
        return
    available = valid & ~ndimage.binary_dilation(reserved, iterations=2)
    if available.sum() < 24:
        return
    # Cap large changes at occluding edges. A 3x3x3 average suppresses independent
    # sensor noise. Temporal centering removes a noisy reference observation.
    pooled = np.clip(delta, -3 * tolerance, 3 * tolerance)
    np.nan_to_num(pooled, copy=False)
    ndimage.uniform_filter(pooled, (3, 3, 3), mode="nearest", output=pooled)
    pooled -= np.mean(pooled, axis=0)
    peak = np.ptp(pooled, axis=0)
    active = available & (peak > 0.50 * tolerance)
    # A change in camera range can otherwise make the entire face move together.
    if np.count_nonzero(available & ~active) < 0.1 * available.sum():
        return
    for seed in components(active, pooled, peak, 0.08 * tolerance):
        if np.count_nonzero(seed & available) < 0.7 * seed.sum():
            continue
        fit = _verify(capture.heights, seed, available, tolerance)
        if fit is not None:
            available[fit[0]] = False
            yield fit

"""Estimate a common hinge from intersecting visible face planes in a depth movie."""

import numpy as np


def _line(x, y, span, pitch, tolerance):
    """Fit a dominant tilted surface, allowing the stationary back panel to reappear."""
    ids = np.linspace(0, len(x) - 1, min(len(x), 32), dtype=int)
    a, b = np.triu_indices(len(ids), k=1)
    a, b = ids[a], ids[b]
    slope = (y[b] - y[a]) / (x[b] - x[a])
    good = (
        (abs(x[b] - x[a]) > 0.16 * span) & (abs(slope) * span > 3 * tolerance) & (abs(slope) < 5.5)
    )
    if not good.any():
        return None
    slope = slope[good]
    bias = y[a[good]] - slope * x[a[good]]
    precision = 2 * tolerance + abs(slope) * pitch * 0.65
    distance = abs(y - (slope[:, None] * x + bias[:, None]))
    support = distance < precision[:, None]
    best = int(np.argmax(support.sum(axis=1)))
    keep = support[best]
    for _ in range(3):
        if keep.sum() < 6 or np.ptp(x[keep]) < 0.22 * span:
            return None
        matrix = np.column_stack((x[keep], np.ones(keep.sum())))
        m, c = np.linalg.lstsq(matrix, y[keep], rcond=None)[0]
        errors = abs(y - m * x - c)
        keep = errors < 2 * tolerance + abs(m) * pitch * 0.65
    if (
        abs(m) * span < 3 * tolerance
        or abs(m) > 5.5
        or keep.sum() < 6
        or np.ptp(x[keep]) < 0.22 * span
    ):
        return None
    return float(m), float(c), float(np.mean(errors[keep] ** 2)), int(keep.sum())


def _fit_axis(capture, mask, tolerance, column):
    """A tilted plane follows h = m*x + b. Joint rotation gives m = tan(q)."""
    face = capture.face
    xaxis = face.side[column]
    pitch = face.pitch[column]
    v, u = np.nonzero(mask)
    along = u if column == 0 else face.shape[0] - 1 - v
    x = face.bounds[0, xaxis] + (along + 0.5) * pitch
    lo, hi = int(along.min()), int(along.max())
    width = (hi + 1 - lo) * pitch
    if hi - lo < 12:
        return None
    data = capture.heights[:, mask]
    rest = data[0]
    # Use per-column medians across the long side of the hinge. This removes
    # small protruding grips without relying on their color or position.
    bins = [np.flatnonzero(along == i) for i in range(lo, hi + 1)]
    coords = face.bounds[0, xaxis] + (np.arange(lo, hi + 1) + 0.5) * pitch
    heights = np.full((len(data), len(bins)), np.nan)
    for k, idx in enumerate(bins):
        if len(idx) < 4:
            continue
        series = data[:, idx]
        seen = np.count_nonzero(np.isfinite(series), axis=1) > 0.35 * len(idx)
        if seen.any():
            heights[seen, k] = np.nanmedian(series[seen], axis=1)
    if np.isfinite(heights[0]).sum() < 8:
        return None
    initial = float(np.nanmedian(heights[0]))
    if np.nanmedian(abs(heights[0] - initial)) > 3 * tolerance:
        return None
    angles = np.full(len(data), np.nan)
    fits = []
    for t, line in enumerate(heights):
        if (abs(data[t] - rest) < 2 * tolerance).mean() > 0.68:
            angles[t] = 0
            continue
        valid = np.isfinite(line)
        if valid.sum() < 8:
            continue
        fit = _line(coords[valid], line[valid], width, pitch, tolerance)
        if fit is None:
            continue
        m, c, err, cells = fit
        # Suppress unrelated sloped surfaces and narrow edge streaks.
        agreement = abs(data[t] - m * x - c) < 3 * tolerance + abs(m) * pitch
        if agreement.mean() < 0.18:
            continue
        angles[t] = np.arctan(m)
        fits.append((m, c, err, cells))
    if len(fits) < 3 or np.isfinite(angles).mean() < 0.75:
        return None
    slopes, offsets, errors, counts = np.array(fits).T
    sign = 1 if np.median(slopes) > 0 else -1
    angles *= sign
    if np.nanmin(angles) < 0 or np.nanmax(angles) < 0.2 or np.ptp(np.arctan(slopes)) < 0.12:
        return None
    # Rotating a plane initially at height h0 around (x0,z0) gives
    # b = -m*x0 + (1-sec(q))*z0 + h0*sec(q).
    sec = np.hypot(1, slopes)
    matrix = np.column_stack((-slopes, 1 - sec))
    target = offsets - initial * sec
    weights = np.sqrt(counts)
    solution, _, rank, _ = np.linalg.lstsq(matrix * weights[:, None], target * weights, rcond=None)
    if rank < 2:
        return None
    pivot_x, pivot_h = solution
    residual = matrix @ solution - target
    limit = max(3 * tolerance, 0.01 * width)
    if abs(residual).max() > limit or abs(pivot_h - initial) > 0.18 * width:
        return None
    near = coords[0] if sign == 1 else coords[-1]
    if (
        abs(pivot_x - near) > 0.18 * width
        or not face.bounds[0, xaxis] - pitch <= pivot_x <= face.bounds[1, xaxis] + pitch
    ):
        return None
    # Recover the far edge from the projected span in early, nearly frontal
    # frames. Do not use the entire opening sweep as a closed footprint.
    footprint = mask.copy()
    support = face.rectangle(mask)
    transverse = face.side[1 - column]
    reference = np.arange(face.shape[column])
    original = (
        face.bounds[1, transverse] - (reference + 0.5) * face.pitch[1]
        if column == 0
        else face.bounds[0, transverse] + (reference + 0.5) * face.pitch[0]
    )
    strip = (original >= support[0, transverse]) & (original <= support[1, transverse])
    along_grid = face.bounds[0, xaxis] + (np.arange(face.shape[1 - column]) + 0.5) * pitch
    if column == 1:
        along_grid = along_grid[::-1]
    far = sign * (coords[-1 if sign > 0 else 0] - pivot_x) + pitch * 0.5
    for i in np.flatnonzero((angles > 0.05) & (angles < 0.42)):
        t = angles[i]
        z = capture.heights[i]
        z = (z if column == 0 else z.T)[strip]
        predicted = (
            pivot_h + (along_grid - pivot_x) * sign * np.tan(t) + (initial - pivot_h) / np.cos(t)
        )
        included = (abs(z - predicted) < max(limit, 0.02 * width)).mean(axis=0) > 0.4
        if included.any():
            x_rest = (along_grid - pivot_x) * sign / np.cos(t) + (initial - pivot_h) * np.tan(t)
            # The visible strip narrows at high angles. Expand through contiguous
            # planar support at low angles, stopping at the first large gap.
            distances = np.sort(x_rest[included])
            connected = distances[distances > width * 0.5]
            if not len(connected) or connected[0] > width:
                continue
            gaps = np.flatnonzero(np.diff(connected) > max(3 * pitch, 0.1 * width))
            end = connected[gaps[0]] if len(gaps) else connected[-1]
            far = max(far, end + 0.5 * pitch)
    dist = sign * (along_grid - pivot_x)
    inside = (dist >= -0.5 * pitch) & (dist < far)
    (footprint if column == 0 else footprint.T)[:] = strip[:, None] & inside[None, :]
    base = face.rectangle(footprint)
    pivot = base.mean(axis=0)
    pivot[xaxis] = pivot_x
    pivot[face.normal] = face.front + face.sign * pivot_h
    axis = np.cross(np.eye(3)[xaxis] * sign, face.outward)
    rms = float(np.sqrt(np.average(errors + residual**2, weights=counts)))
    return footprint, angles, tuple(axis), rms, float(np.isfinite(angles).mean()), tuple(pivot)


def hinge(capture, mask, tolerance):
    """Accept one supported hinge axis. Ambiguous orientations remain unresolved."""
    fits = []
    for column in range(2):
        fit = _fit_axis(capture, mask, tolerance, column)
        if fit is not None:
            fits.append(fit)
    if len(fits) == 1:
        return fits[0]
    return None


def hinge_details(sequence, motion, *, hollow):
    """Inspect closed depth for a protruding grip. Its hidden mounts are a prior."""
    from scipy.ndimage import label

    face = sequence.face
    rest = sequence.heights[0]
    height = float(np.nanmedian(rest[motion.mask]))
    surface = face.front + face.sign * min(0.0, height)
    result = {
        "axis": list(map(float, motion.axis)),
        "pivot_m": list(map(float, motion.pivot)),
        "surface_m": float(surface),
        "hollow": hollow,
    }
    v = np.cross(face.outward, motion.axis)
    transverse = int(np.argmax(abs(v)))
    region = face.rectangle(motion.mask)
    width = np.ptp(region[:, transverse])
    threshold = max(0.035 * width, 0.005)
    raised = motion.mask & (rest - height > threshold)
    labels, count = label(raised)
    if count:
        grip = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])
        bounds = face.rectangle(grip)
        dimensions = (bounds[1] - bounds[0])[face.side]
        ratio = grip.sum() / motion.mask.sum()
        lever = abs(bounds.mean(axis=0)[transverse] - motion.pivot[transverse])
        if (
            0.001 < ratio < 0.12
            and lever > 0.55 * width
            and min(dimensions) > 0
            and grip.sum() >= 8
        ):
            front = int(face.sign > 0)
            n = face.normal
            bounds[front, n] = face.front + face.sign * min(
                0.0, float(np.percentile(rest[grip], 95))
            )
            depth = abs(bounds[front, n] - surface)
            thickness = min(min(dimensions), 0.4 * depth)
            bounds[1 - front, n] = bounds[front, n] - face.sign * thickness
            if thickness > 0.001:
                result["grip_bounds_m"] = bounds.tolist()
    return result

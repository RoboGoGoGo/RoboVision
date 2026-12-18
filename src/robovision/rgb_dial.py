"""Propose turning controls from a pointer arc supported by an independent rim."""

from dataclasses import replace

import numpy as np

from .part_dial import _regions, _signals, pointer_weights, track_arc
from .part_motion import PartMotion, _rejection, independent
from .registration import _cv
from .rgb_face import ColorCapture


def _circle(observation, locations):
    """Fit the marker orbit in grid coordinates before looking for the cap."""
    _, weights, total, seen = observation
    path = (weights[seen] @ locations) / total[seen, None]
    origin = path.mean(axis=0)
    xy = path - origin
    # A line and an alternating pair of pixels do not identify a center.
    if np.linalg.svd(xy, compute_uv=False)[-1] < 0.36 * np.sqrt(len(path)):
        return None
    A = np.column_stack([2 * xy, np.ones(len(xy))])
    solution, _, rank, _ = np.linalg.lstsq(A, np.sum(xy**2, axis=1), rcond=None)
    if rank != 3:
        return None
    center = origin + solution[:2]
    r = np.linalg.norm(path - center, axis=1)
    orbit = float(np.median(r))
    if orbit < 2.5 or np.sqrt(np.mean((r - orbit) ** 2)) > max(0.45, 0.09 * orbit):
        return None
    return center, orbit


def _rim(image, center, orbit):
    """Require radial contrast along most of a larger circle in the rest frame."""
    cv = _cv()
    x, y = center
    h, w = image.shape[:2]
    limit = min(3.4 * orbit, min(h, w) * 0.48, x + 0.5, w - x - 0.5, y + 0.5, h - y - 0.5)
    radii = np.arange(max(5.0, 1.12 * orbit), limit, 0.25)
    if not len(radii):
        return None
    angles = np.arange(96) * np.pi / 48
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    def sample(offset):
        points = (center + (radii[:, None, None] + offset) * directions).astype("f4")
        return cv.remap(
            image, points, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
        ).astype(np.float32)

    contrast = np.linalg.norm(sample(0.9) - sample(-0.9), axis=2)
    score = np.minimum(1, contrast / 55).mean(axis=1)
    i = int(np.argmax(score))
    edge = contrast[i] > 28
    if (
        score[i] < 0.65
        or edge.mean() < 0.65
        or min(chunk.mean() for chunk in np.split(edge, 4)) < 0.25
    ):
        return None
    radius = float(radii[i])
    # Compare the fitted disc with the strongest nearby boundary on each ray.
    near = np.abs(radii - radius) <= max(1.0, 0.12 * radius)
    peaks = np.argmax(contrast[near], axis=0)
    measured = radii[near][peaks] ** 2
    measured[np.max(contrast[near], axis=0) < 28] = 0
    iou = np.minimum(radius**2, measured).sum() / np.maximum(radius**2, measured).sum()
    return radius, float(iou)


def _contrasts(pixels):
    for contrast, threshold, _ in _signals(pixels, None, 0):
        yield contrast, threshold
    # Subtract each location's persistent color so brushed finishes and static
    # legends cannot outweigh a small, compressed marker. Its direction of change
    # can be light-to-dark or dark-to-light. Check both polarities against the arc.
    for channels, threshold in (
        (pixels - pixels.mean(axis=2, keepdims=True), 17.0),
        (pixels, 21.0),
    ):
        centered = channels - channels.mean(axis=0)
        samples = centered.reshape(-1, 3)
        eigenvalues, vectors = np.linalg.eigh(samples.T @ samples)
        if eigenvalues[-1] <= 0 or eigenvalues[-1] < 0.6 * eigenvalues.sum():
            continue
        projection = centered @ vectors[:, -1]
        yield projection - projection.min(axis=0), threshold
        yield projection.max(axis=0) - projection, threshold


def _index(capture, mask):
    face = capture.face
    v, u = np.nonzero(mask)
    locations = np.column_stack([u, v])
    pixels = capture.colors[:, mask].astype(np.float32)
    best = None
    for signal, threshold in _contrasts(pixels):
        observed = pointer_weights(signal, np.broadcast_to(True, signal.shape), threshold)
        if observed is None or (circle := _circle(observed, locations)) is None:
            continue
        center, orbit = circle
        rim = _rim(capture.colors[0], center, orbit)
        if rim is None:
            continue
        radius, quality = rim
        if quality < 0.59:
            continue
        pitch = face.pitch
        offset = (u - center[0]) * pitch[0] + 1j * (center[1] - v) * pitch[1]
        radius *= min(pitch)
        fit = track_arc(offset, radius, max(pitch), *observed)
        if fit is None or np.nanmax(fit[1]) < 0.85:
            continue
        cost, q, sign, index, rms, marked = fit
        cost += 0.25 * (1 - quality)
        if best is not None and cost >= best[0]:
            continue
        axis = sign * np.cross(*np.eye(3)[face.side])
        origin = face.point(*center)
        y, x = np.ogrid[: face.shape[0], : face.shape[1]]
        disc = np.hypot((x - center[0]) * pitch[0], (y - center[1]) * pitch[1]) <= radius
        if np.count_nonzero(observed[0][:, disc[mask]]) < 0.9 * observed[0].sum():
            continue
        detail = {
            "axis": axis.tolist(),
            "center_m": origin.tolist(),
            "radius_m": float(radius),
            "index_m": [float(index.real), float(index.imag)],
            "index_rgb": np.median(pixels[0, marked], axis=0).astype(int).tolist(),
        }
        motion = PartMotion(
            "dial",
            disc,
            q,
            tuple(axis),
            rms,
            float(np.isfinite(q).mean()),
            pivot=tuple(origin),
            estimator="rgb_arc",
            dial=detail,
            outline_iou=quality,
        )
        best = (cost, motion)
    return None if best is None else best[1]


def color_dials(capture):
    rejected = []
    accepted = []
    occupied = np.zeros(capture.face.shape, bool)
    for region in _regions(capture, 0):
        if np.any(region & occupied):
            continue
        if region.sum() * len(capture.colors) > 1_000_000:
            rejected.append(_rejection(region, "oversized_marker_region"))
            continue
        dial = _index(capture, region)
        if dial is not None and not np.any(dial.mask & occupied):
            accepted.append(dial)
            occupied |= dial.mask
        else:
            rejected.append(_rejection(region, "no_consistent_arc_and_rim"))
    return independent(accepted, rejected), rejected


def discover_dials(
    node,
    images,
    *,
    face=None,
    face_pixels=None,
    intrinsics=None,
    world_from_camera=None,
    resolution=256,
    cap_depth_m=None,
    trials=None,
    appearance=False,
):
    """Use only color observations to recover one or more marked rotary controls.

    The rigid envelope sets scale. Cap depth and a physical circular mechanism
    are explicit simulation assumptions. An animated display can also trace an arc.
    """
    from .discover_parts import _assemble

    source = node.place.asset
    if source.joints or source.behavior or node.role not in ("object", "container"):
        raise ValueError("Choose a rigid scan before fitting mechanisms")
    movie = ColorCapture.sample(
        source,
        images,
        face=face,
        face_pixels=face_pixels,
        intrinsics=intrinsics,
        world_from_camera=world_from_camera,
        resolution=resolution,
    )
    candidates, rejected = color_dials(movie)
    front = movie.face
    limit = front.span[front.normal]
    supplied = cap_depth_m is not None
    if supplied and (type(cap_depth_m) not in (int, float) or not 1e-5 < cap_depth_m < 0.4 * limit):
        raise ValueError("Use a positive cap depth under 40% of the housing depth")
    level = None
    if candidates:
        if not supplied:
            cap_depth_m = min(
                0.2 * float(limit), 0.6 * float(np.median([m.dial["radius_m"] for m in candidates]))
            )
        level = float(front.front - front.sign * cap_depth_m)
        candidates = [replace(m, dial={**m.dial, "thickness_m": cap_depth_m}) for m in candidates]
    result = _assemble(
        node, movie, candidates, rejected, tolerance_m=None, panel_m=level, trials=trials
    )
    result.report["rgb_prior"] = {
        "kind": "rotary_cap",
        "depth_m": cap_depth_m,
        "depth_source": "supplied" if supplied else "radius_estimate",
        "projection": "face_pixels" if face_pixels is not None else "pinhole",
    }
    if result.node is not None and appearance:
        result = replace(result, texture=movie.colors[0].copy())
    return result

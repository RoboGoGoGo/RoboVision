"""Track a rigid foreground without pulling background flow into its silhouette."""

from contextlib import closing

import numpy as np
from PIL import Image
from scipy import ndimage

from .box_views import _contour
from .product_detection import image_digest
from .registration import Frame, _cv
from .video import decode


def _closed_path(cost):
    """Minimize color-edge and smoothness costs around the closed contour.

    Anchor the strongest edge, then use dynamic programming for the remaining
    normal offsets. Charge the last-to-first jump too.
    """
    n = cost.shape[1]
    jump = 0.078 * np.square(np.arange(n)[:, None] - np.arange(n))
    start, anchor = np.unravel_index(cost.argmin(), cost.shape)
    states = np.full(n, np.inf)
    states[anchor] = 0
    links = []
    for row in np.roll(cost, -start, axis=0)[1:]:
        choices = states[:, None] + jump
        links.append(choices.argmin(0))
        states = choices.min(0) + row
    indices = [np.argmin(states + jump[anchor])]
    for layer in reversed(links):
        indices.append(layer[indices[-1]])
    return np.roll(indices[::-1], start)


def _edges(rgb, predicted):
    cv = _cv()
    curve = _contour(predicted)[::2].astype(float)
    xy = ndimage.gaussian_filter1d(curve, 0.85, axis=0, mode="wrap")
    d = np.roll(xy, 1, axis=0) - np.roll(xy, -1, axis=0)
    normal = d[:, ::-1] * [1, -1] / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-8)
    radius = max(4, min(16, round(np.sqrt(predicted.sum()) * 0.05)))
    offsets = np.arange(-radius, radius + 1)
    search = xy[:, None, :] + normal[:, None, :] * offsets[None, :, None]
    blurred = cv.GaussianBlur(rgb, (5, 5), 0.9).astype(np.float32)

    def sample(sign):
        locations = search + normal[:, None, :] * sign
        return cv.remap(
            blurred,
            locations.astype(np.float32),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    edges = np.minimum(np.linalg.norm(sample(1.2) - sample(-1.2), axis=2) / 82, 1)
    choice = _closed_path(0.45 * np.square(offsets / radius) - edges)
    points = xy + normal * offsets[choice, None]
    a, b = np.linalg.eigvalsh(np.cov(np.nonzero(predicted)))
    if a > 0.18 * b:
        # In foreshortened views of round products the contrast between
        # cap and body often exceeds that between the body and the table.
        # Keep the outside contour rather than tracing the cap seam.
        points = cv.convexHull(points.astype(np.float32))[:, 0]
    result = cv.fillPoly(np.zeros_like(predicted, np.uint8), [points.round().astype(np.int32)], 1)
    return result.astype(bool), float(edges[np.arange(len(choice)), choice].mean())


def _advance(previous, current, mask, flow, image):
    # Estimate the warp only from motions on the object. Applying backward
    # flow to the background leaves a trail when the camera tilts down.
    cv = _cv()
    move = flow.calc(previous, current, None)
    y, x = np.nonzero(cv.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)))
    if len(y) < 96:
        raise ValueError("Too little foreground for product tracking")
    y, x = y[::9], x[::9]
    source = np.stack([x, y], axis=1).astype(np.float32)
    target = source + move[y, x]
    warp, inliers = cv.estimateAffine2D(source, target, ransacReprojThreshold=2.5)
    if warp is None or inliers.mean() < 0.38 or not 0.55 < np.linalg.det(warp[:, :2]) < 1.8:
        raise ValueError("Lost coherent foreground motion")
    predicted = cv.warpAffine(
        mask.astype(np.uint8), warp, previous.shape[::-1], flags=cv.INTER_NEAREST
    )
    updated, edge = _edges(image, predicted)
    if not 0.6 < updated.sum() / mask.sum() < 1.7:
        raise ValueError("Product changed size abruptly")
    return updated, float(inliers.mean()), edge


def _extent(mask):
    y, x = np.nonzero(mask)
    return np.array([x.mean(), y.mean(), np.ptp(x) / 2, np.ptp(y) / 2])


def product_views(path, mask, intrinsics):
    """Keep complete, distinct views and the corresponding original video indices."""
    cv = _cv()
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    frames, indices, diagnostics, timing = [], [], [], []
    clipped, stopped = [], None
    previous = anchor = None
    stride = 1
    with closing(decode(path, timing=timing)) as images:
        for index, rgb in enumerate(images):
            if index % stride:
                continue
            if not index:
                first = Frame.capture(rgb, intrinsics=intrinsics, mask=mask)
                fingerprint = image_digest(Image.fromarray(rgb))
                h, w = rgb.shape[:2]
                scale = min(1, 640 / max(w, h))
                size = (round(w * scale), round(h * scale))
                sx, sy = size[0] / w, size[1] / h
                fx, fy, cx, cy = first.intrinsics
                k = (fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5)
                region = cv.resize(
                    first.mask.astype(np.uint8), size, interpolation=cv.INTER_NEAREST
                ).astype(bool)
                fps = timing[0][1]
                if 0 < fps < 1000:
                    stride = max(1, min(3, round(fps / 10)))
            if rgb.shape[:2] != (h, w):
                raise ValueError("Video resolution changed")
            image = cv.resize(rgb, size, interpolation=cv.INTER_AREA)
            gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
            inliers, edge = None, None
            if index:
                try:
                    region, inliers, edge = _advance(previous, gray, region, flow, image)
                except ValueError as error:
                    stopped = {"frame": index, "reason": str(error)}
                    break
            previous = gray
            if region.sum() < 160:
                raise ValueError("Move closer to the product")
            if region[[0, -1]].any() or region[:, [0, -1]].any():
                clipped.append(index)
                continue
            extent = _extent(region)
            if frames and np.linalg.norm(extent - anchor) < 0.04 * max(size):
                continue
            frames.append(Frame(image, k, region))
            indices.append(index)
            diagnostics.append({"frame": index, "motion_inliers": inliers, "edge_strength": edge})
            anchor = extent
            if len(frames) == 10:
                break
    if len(frames) < 2:
        raise ValueError("Use a clear first mask and a clip with two complete, distinct views")
    info = {
        "method": "foreground_affine_edges",
        "first_frame_sha256": fingerprint,
        "keyframes": diagnostics,
        "clipped": clipped,
        "stop": stopped,
        "working_size": list(size),
        "source_size": [w, h],
    }
    return tuple(frames), tuple(indices), info

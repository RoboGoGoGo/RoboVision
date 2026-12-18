"""Locate a moving rectangular front on a calibrated rigid scan."""

import numpy as np

from .registration import _cv


def _projection(doc, bounds, normal, sign):
    """Face coordinates increase along the other two local axes, with image V down."""
    if "depth" not in doc:
        quad = np.asarray(doc.get("face_pixels"), dtype=float)
        if quad.shape != (4, 2):
            raise ValueError("Provide four face_pixels corners of the whole scan face")
        return quad
    pose = np.asarray(doc["world_from_camera"], dtype=float)
    if sign * (pose[normal, 3] - bounds[int(sign > 0), normal]) <= 0:
        raise ValueError("The camera cannot see the opening face")
    side = [i for i in range(3) if i != normal]
    corners = np.empty((4, 3))
    corners[:, normal] = bounds[int(sign > 0), normal]
    corners[:, side[0]] = bounds[[0, 1, 1, 0], side[0]]
    corners[:, side[1]] = bounds[[1, 1, 0, 0], side[1]]
    points = (corners - pose[:3, 3]) @ pose[:3, :3] @ np.asarray(doc["intrinsics"]).T
    if np.any(points[:, 2] <= 0):
        raise ValueError("Opening face behind camera")
    return points[:, :2] / points[:, 2, None]


def _depth_support(stroke, doc, depth, normal, front, size):
    """Reject flow leaking onto the background using closed-frame metric depth."""
    rows, cols = np.nonzero(stroke.mask)
    z = depth[rows, cols]
    rays = np.linalg.solve(
        np.asarray(doc["intrinsics"]), np.stack([cols, rows, np.ones_like(rows)])
    )
    pose = np.asarray(doc["world_from_camera"])
    axial = (pose[normal, :3] @ rays) * z + pose[normal, 3]
    valid = np.isfinite(z) & (z > 0) & (abs(axial - front) <= 0.2 * size)
    if valid.sum() < 0.5 * len(z):
        raise ValueError("Moving pixels disagree with depth on the opening face")
    mask = np.zeros_like(stroke.mask)
    mask[rows[valid], cols[valid]] = True
    return mask


def _region(stroke, quad, mask):
    """Robust bounds in a rectified face. Ignore thin optical flow tails."""
    cv = _cv()
    quad = quad.astype(np.float32)
    h, w = mask.shape
    if (
        not np.isfinite(quad).all()
        or (quad < 0).any()
        or (quad >= [w, h]).any()
        or not cv.isContourConvex(quad)
        or cv.contourArea(quad) < 256
    ):
        raise ValueError("Need a fully visible convex opening face")
    if cv.pointPolygonTest(quad, tuple(map(float, stroke.pixels[0])), False) < 0:
        raise ValueError("Tracked control lies outside the opening face")
    size = 256
    target = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]) * (size - 1)
    warp = cv.getPerspectiveTransform(quad, target)
    rect = cv.warpPerspective(mask.astype(np.uint8), warp, (size, size), flags=cv.INTER_NEAREST)
    rows, cols = np.nonzero(rect)
    face = np.zeros_like(mask, dtype=np.uint8)
    cv.fillConvexPoly(face, quad.round().astype(np.int32), 1)
    overlap = mask & (face > 0)
    if overlap.sum() < 64 or overlap.sum() < 0.55 * mask.sum() or len(rows) < 128:
        raise ValueError("Insufficient moving pixels on the opening face")
    lo, hi = np.percentile([cols, rows], [1, 99], axis=1).round().astype(int)
    if min(hi - lo) < 8:
        raise ValueError("Moving panel is under-resolved")
    # Flow bleeds across textureless seams. Trim a short fading tail at
    # half peak support, keeping broad gaps where only one edge is visible.
    for k in range(2):
        support = rect.sum(axis=k).astype(float)
        peak = np.percentile(support[lo[k] : hi[k] + 1], 90)
        for edge, step in ((lo, 1), (hi, -1)):
            band = edge[k] + step * np.arange(int(0.15 * (hi[k] - lo[k])) + 1)
            strong = np.flatnonzero(support[band] >= 0.5 * peak)
            if len(strong):
                edge[k] = band[strong[0]]
    inside = rect[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1].sum()
    iou = float(inside / (len(rows) + np.prod(hi - lo + 1) - float(inside)))
    if iou < 0.5:
        raise ValueError("Moving region has poor rectangular support")
    # Convert pixel coordinates to unit face coordinates with V pointing up.
    low, high = lo / size, (hi + 1) / size
    low[1], high[1] = 1 - high[1], 1 - low[1]
    return low, high, iou, int(overlap.sum())


def tray_depth(depth, travel):
    return min(0.94 * depth, max(0.65 * depth, 1.25 * travel))


def tray_layout(cut, normal, front, handle):
    """Hollow a sliding proxy and leave a horizontal U-pull at the tracked patch."""
    width = 1 - normal
    sign = 2 * front - 1
    wall = 0.06 * min(cut[1] - cut[0])
    inside = cut + np.array([[wall] * 3, [-wall] * 3])
    inside[1, 2] = cut[1, 2]
    # Reserve two posts, a finger gap behind the grip and a solid front wall.
    half_span = min(
        0.18 * (cut[1, width] - cut[0, width]), 0.85 * min(abs(cut[:, width] - handle[width]))
    )
    radius = min(
        0.04 * (cut[1, 2] - cut[0, 2]), 0.75 * min(abs(cut[:, 2] - handle[2])), 0.25 * half_span
    )
    if radius < 0.002:
        raise ValueError("Insufficient room around the tracked control for a tray pull")
    grip = cut.copy()
    grip[:, width] = handle[width] + np.array([-1, 1]) * half_span
    grip[:, 2] = handle[2] + np.array([-1, 1]) * radius
    grip[front, normal] = sign * min(sign * cut[front, normal], sign * handle[normal] + radius)
    grip[1 - front, normal] = grip[front, normal] - sign * 2 * radius
    fascia = grip[1 - front, normal] - sign * 2.5 * radius
    inside[front, normal] = fascia - sign * wall
    if sign * (inside[front, normal] - inside[1 - front, normal]) <= wall:
        raise ValueError("Insufficient depth behind the tray pull")
    return inside, grip, fascia, radius


def tray_front(face, row):
    """Surfaces in the local frame shared by the compiler and both renderers."""
    cut = face.bounds.copy()
    cut[:, face.side] = np.asarray(row["footprint_m"][0])
    front = int(face.sign > 0)
    thickness = tray_depth(
        face.span[face.normal], max(q for q in row["positions"] if q is not None)
    )
    cut[1 - front, face.normal] = face.front - face.sign * thickness
    handle = cut.mean(axis=0)
    handle[face.normal] = face.front
    _, grip, fascia, _ = tray_layout(cut, face.normal, front, np.asarray(row.get("grip_m", handle)))
    return float(grip[front, face.normal]), float(fascia)


def _tray_voids(cut, normal, front, handle):
    width = 1 - normal
    inside, grip, fascia, radius = tray_layout(cut, normal, front, handle)
    yield inside.tolist()
    # Remove material around the grip. Keep the two ends connected to the fascia.
    outer = cut.copy()
    outer[1 - front, normal] = fascia
    for k in (width, 2):
        for end in (0, 1):
            slab = outer.copy()
            slab[1 - end, k] = grip[end, k]
            yield slab.tolist()
        outer[:, k] = grip[:, k]
    if abs(outer[front, normal] - grip[front, normal]) > 1e-8:
        cap = outer.copy()
        cap[1 - front, normal] = grip[front, normal]
        yield cap.tolist()
    outer[front, normal] = grip[1 - front, normal]
    outer[:, width] += np.array([1, -1]) * 2 * radius
    yield outer.tolist()


def infer_panel(asset, stroke, doc, *, tray=False, depth=None):
    """Return cut bounds, optional clearance voids and evidence for one opening."""
    j = stroke.motion.joint
    hinge = j.pivot is not None
    if tray and hinge:
        raise ValueError("A tray needs a slide")
    direction = np.cross(j.axis, np.subtract(j.handle, j.pivot)) if hinge else np.asarray(j.axis)
    normal = int(np.argmax(abs(direction)))
    sign = int(np.sign(direction[normal]))
    if not sign or abs(direction[normal]) < 0.97 * np.linalg.norm(direction):
        raise ValueError("Opening direction is not aligned with a scan face")
    side = [k for k in range(3) if k != normal]
    if hinge and abs(j.axis[normal]) > 0.03:
        raise ValueError("Hinge axis must lie along the opening face")
    extent = asset.bounds
    size = extent[1] - extent[0]
    front = int(sign > 0)
    distance = sign * (extent[front, normal] - j.handle[normal])
    if not -0.000001 <= distance <= 0.2 * size[normal]:
        raise ValueError("Control is not on the expected opening face")
    quad = _projection(doc, extent, normal, sign)
    mask = stroke.mask
    if depth is not None:
        mask = _depth_support(stroke, doc, depth, normal, extent[front, normal], size[normal])
    low, high, iou, count = _region(stroke, quad, mask)
    cut = extent.copy()
    cut[:, side] = extent[0, side] + np.array([low, high]) * size[side]
    handle = np.asarray(j.handle)
    if np.any(
        np.maximum(cut[0, side] - handle[side], handle[side] - cut[1, side]) > 0.03 * size[side]
    ):
        raise ValueError("Motion patch disagrees with the fitted handle")
    cut[0] = np.minimum(cut[0], handle)
    cut[1] = np.maximum(cut[1], handle)
    # A vertical door or lid needs its hinge-side edge at the measured axis.
    if hinge:
        edge = side[int(np.argmin(np.abs(np.asarray(j.axis)[side])))]
        edge_end = int(j.pivot[edge] > handle[edge])
        if abs(j.pivot[edge] - cut[edge_end, edge]) > 0.1 * size[edge]:
            raise ValueError("Hinge pivot disagrees with moving panel edge")
        cut[edge_end, edge] = np.clip(j.pivot[edge], *extent[:, edge])
    # Thickness and tray depth cannot be measured from the visible front.
    thickness = max(0.06 * size[normal], distance + 0.025 * size[normal])
    if tray:
        if normal == 2 or not 0.15 <= j.travel / size[normal] <= 0.95:
            raise ValueError("Tray requires a horizontal slide with plausible travel")
        thickness = tray_depth(size[normal], j.travel)
    cut[1 - front, normal] = cut[front, normal] - sign * thickness
    voids = []
    if hinge:
        # The outer back corner sweeps past the closed latch edge.
        far = 1 - edge_end
        width = cut[1, edge] - cut[0, edge]
        gap = np.hypot(width, thickness) - width + 0.001
        if abs(cut[far, edge] - extent[far, edge]) > 1e-8:
            slot = cut.copy()
            slot[edge_end, edge] = cut[far, edge]
            slot[far, edge] += gap * (2 * far - 1)
            voids.append(slot.tolist())
    else:
        # Carve rail clearances for transverse drift in the measured direction.
        for k in side:
            gap = abs(j.axis[k]) * j.travel + 0.001
            if gap > 0.08 * (cut[1, k] - cut[0, k]):
                raise ValueError("Slide drifts too far across the panel")
            if tray:
                # Keep the rails inside the housing even if flow reaches a silhouette.
                margin = gap + 0.025 * size[k]
                cut[:, k] = np.clip(cut[:, k], extent[0, k] + margin, extent[1, k] - margin)
                if not cut[0, k] < handle[k] < cut[1, k]:
                    raise ValueError("No room for a tray housing around this control")
            for end in (0, 1):
                if abs(cut[end, k] - extent[end, k]) < 1e-8:
                    continue
                slot = cut.copy()
                slot[1 - end, k] = slot[end, k]
                slot[end, k] += gap * (2 * end - 1)
                # Extend across the other rail so diagonal motion clears corners.
                other = next(a for a in side if a != k)
                slot[:, other] += np.array([-1, 1]) * (abs(j.axis[other]) * j.travel + 0.001)
                voids.append(slot.tolist())
    if tray:
        voids.extend(_tray_voids(cut, normal, front, handle))
    evidence = {
        "projection": "depth" if "depth" in doc else "face_pixels",
        "mask_iou": iou,
        "moving_pixels": count,
        "geometry_prior": "tray" if tray else "panel",
        "distinct_poses": int(stroke.distinct),
    }
    return cut.tolist(), voids, evidence

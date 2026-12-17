"""Multi-instance tracking for overlapping camera views of a static scene."""

import json
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .grounded import suppress
from .registration import Frame, _cv
from .segment import Instance
from .video import Keyframe


def sample_video(images, *, intrinsics=None, stride=1, min_motion=0.045, limit=48):
    """Select keyframes by median tracked pixel motion, retaining original frame numbers."""
    if (
        type(limit) is not int
        or not 2 <= limit <= 128
        or type(stride) is not int
        or stride < 1
        or not 0 < min_motion < 1
    ):
        raise ValueError("Use 2 to 128 views, positive stride and motion fraction in (0,1)")
    cv = _cv()
    selected = []
    previous = points = None
    for i, image in enumerate(images):
        if i % stride:
            continue
        frame = Frame.capture(image, intrinsics=intrinsics)
        if not selected:
            intrinsics = frame.intrinsics
            h, w = frame.rgb.shape[:2]
            scale = min(1.0, 640 / w)
            size = (round(w * scale), round(h * scale))
        if frame.rgb.shape[:2] != (h, w):
            raise ValueError("Video resolution changed")
        gray = cv.resize(cv.cvtColor(frame.rgb, cv.COLOR_RGB2GRAY), size)
        motion, fraction = 0.0, 1.0
        if selected:
            nxt, ok, _ = cv.calcOpticalFlowPyrLK(previous, gray, points, None)
            valid = ok.ravel().astype(bool)
            if valid.sum() < 10:
                continue
            delta = (nxt - points).reshape(-1, 2)[valid]
            motion = float(np.median(np.linalg.norm(delta, axis=1)) / scale)
            fraction = float(valid.mean())
            if motion < w * min_motion:
                continue
        corners = cv.goodFeaturesToTrack(gray, 500, 0.01, 6)
        if corners is None or len(corners) < 10:
            if not selected:
                raise ValueError("First frame needs more texture")
            continue
        previous, points = gray, corners
        selected.append(Keyframe(i, frame, motion, fraction))
        if len(selected) == limit:
            break
    if len(selected) < 2:
        raise ValueError("Move the camera to obtain at least two distinct views")
    return tuple(selected)


def detections(views, detector, *, threshold=None, batch_size=2, cache=None, namespace=None):
    """Cache packed masks by RGB content and caller-specified detector configuration."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Use a positive detector batch size")
    results = [None] * len(views)
    pending = []
    if cache is not None:
        if not namespace:
            raise ValueError("Provide a detector cache namespace")
        root = Path(cache)
        root.mkdir(exist_ok=True, parents=True)
    for j, view in enumerate(views):
        pixels = view.frame.rgb
        path = None
        if cache is not None:
            digest = sha256(
                json.dumps(["masks-1", namespace, threshold, pixels.shape], sort_keys=True).encode()
            )
            digest.update(np.ascontiguousarray(pixels))
            path = root / (digest.hexdigest() + ".npz")
            if path.is_file():
                with np.load(path, allow_pickle=False) as data:
                    masks = np.unpackbits(data["masks"], axis=-1, count=pixels.shape[1]).astype(
                        bool
                    )
                    results[j] = [
                        Instance(str(label), float(score), mask)
                        for label, score, mask in zip(
                            data["labels"], data["scores"], masks, strict=True
                        )
                    ]
                continue
        pending.append((j, path))
    for start in range(0, len(pending), batch_size):
        group = pending[start : start + batch_size]
        found = detector.batch([views[j].frame.rgb for j, _ in group], threshold=threshold)
        for (j, path), items in zip(group, found, strict=True):
            items = suppress(items, overlap=0.55)[:32]
            results[j] = items
            if path is not None:
                h, w = views[j].frame.rgb.shape[:2]
                masks = np.array([x.mask for x in items], np.uint8).reshape(-1, h, w)
                with NamedTemporaryFile(dir=root, delete=False) as tmp:
                    np.savez_compressed(
                        tmp,
                        labels=np.array([x.label for x in items], dtype=str),
                        scores=[x.score for x in items],
                        masks=np.packbits(masks, axis=-1),
                    )
                Path(tmp.name).replace(path)
    return results


@dataclass
class Track:
    name: str
    observations: dict[int, Instance] = field(default_factory=dict)
    recovered: list[int] = field(default_factory=list)
    revisits: list[dict] = field(default_factory=list)

    @property
    def label(self):
        return Counter(item.label for item in self.observations.values()).most_common(1)[0][0]


def _appearance(rgb, mask):
    colors = rgb[mask].astype(int) // 32
    bins = colors @ [64, 8, 1]
    return np.sqrt(np.bincount(bins, minlength=512) / len(bins))


def associate(views, detections, *, max_gap=4, registration=None, revisit=False):
    """Match static objects by appearance, flow and optional registered depth evidence."""
    if registration is not None:
        views = tuple(views)
        if len(views) != len(registration.poses):
            raise ValueError("Supply one camera pose per selected view")
        for pose in registration.poses:
            p = np.asarray(pose)
            if (
                p.shape != (4, 4)
                or not np.isfinite(p).all()
                or not np.allclose(p[3], [0, 0, 0, 1])
                or not np.allclose(p[:3, :3].T @ p[:3, :3], np.eye(3), atol=1e-4)
                or np.linalg.det(p[:3, :3]) < 0
            ):
                raise ValueError("Expected rigid camera poses")
    tracks = {}
    for i, (_, matches) in enumerate(
        assign(zip(views, detections, strict=True), max_gap=max_gap, registration=registration)
    ):
        for name, item, recovered in matches:
            if name not in tracks:
                tracks[name] = Track(name)
            tracks[name].observations[i] = item
            if recovered:
                tracks[name].recovered.append(i)
    if revisit:
        from .revisit import reconnect

        return reconnect(tracks.values(), views, registration, max_gap)
    return list(tracks.values())


def _chroma(rgb, mask):
    # Normalize intensity so opposite shaded sides of a colored object can match.
    colors = rgb[mask].astype(float)
    bins = (colors[:, :2] * 12 / np.maximum(colors.sum(axis=1, keepdims=True), 1)).astype(int)
    return np.sqrt(np.bincount(bins @ [13, 1], minlength=169) / len(bins))


@dataclass
class _Surface:
    tree: cKDTree
    radius: float

    def agreement(self, other):
        """Symmetric fraction of measured samples near the other visible surface."""
        radius = max(self.radius, other.radius)
        a, b = self.tree, other.tree
        if np.any(a.mins > b.maxes + radius) or np.any(b.mins > a.maxes + radius):
            return 0.0
        left = np.isfinite(a.query(b.data, distance_upper_bound=radius)[0]).mean()
        right = np.isfinite(b.query(a.data, distance_upper_bound=radius)[0]).mean()
        return float(2 * left * right / max(1e-8, left + right))


def _surface(frame, mask, registration, i):
    if frame.depth is None or registration is None:
        return None
    v, u = np.nonzero(mask)
    # Bound the active memory even on large foreground masks.
    ids = np.linspace(0, len(v) - 1, min(len(v), 512), dtype=int)
    v, u = v[ids], u[ids]
    z = frame.depth[v, u]
    valid = np.isfinite(z) & (z > 0)
    if valid.sum() < max(24, 0.4 * len(ids)):
        return None
    u, v, z = u[valid], v[valid], z[valid]
    fx, fy, cx, cy = frame.intrinsics
    p = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
    pose = np.asarray(registration.poses[i])
    xyz = (p - pose[:3, 3]) @ pose[:3, :3]
    allowance = 0.014 if registration.scale_source == "depth" else 0.04
    spacing = np.sqrt(mask.sum() / len(p)) * np.median(z) / min(fx, fy)
    return _Surface(cKDTree(xyz), max(0.004, float(np.median(z)) * allowance, spacing * 1.5))


@dataclass
class _State:
    name: str
    mask: np.ndarray
    color: np.ndarray
    last: int
    center: np.ndarray
    velocity: np.ndarray
    area: float
    age: int
    chroma: np.ndarray | None
    surface: _Surface | None


def _dynamic_score(track, center, area, gap, iou, similarity, same, span, chroma):
    # Predict in the background's reference frame. Limit extrapolation during
    # long occlusions and do not resurrect a similar object across the image.
    mature = track.age >= 5 and np.linalg.norm(track.velocity) > 0.005 * span
    expected = track.center + track.velocity * min(12 if mature else 4, gap)
    distance = np.linalg.norm(center - expected)
    size = np.sqrt(max(area, track.area))
    radius = min(0.35 * span, max(1.35 * size, 0.08 * span) + 0.035 * span * (gap - 1))
    ratio = min(area, track.area) / max(area, track.area)
    near = max(0, 1 - distance / radius)
    if gap > 1:
        if mature and near > 0.51 and similarity > 0.4 and track.chroma @ chroma > 0.85:
            similarity = max(similarity, 0.9 * (track.chroma @ chroma))
        if not same or distance > radius or similarity < 0.68 or ratio < 0.32:
            return 0.0
        if iou < 0.08 and (track.age < 2 or similarity < 0.82 or near < 0.22):
            return 0.0
    elif not (iou > 0.2 and (same or iou > 0.53) and (similarity > 0.24 or iou > 0.65)):
        if not (same and near > 0.3 and similarity > 0.78 and ratio > 0.4):
            return 0.0
    return 0.39 * iou + 0.31 * similarity + 0.2 * near + 0.06 * ratio + 0.04 * same


def assign(samples, *, max_gap=4, dynamic=False, stabilizer=None, registration=None):
    """Stream assignments without retaining full-size masks from earlier frames."""
    if type(max_gap) is not int or max_gap < 0:
        raise ValueError("Use a nonnegative gap in selected views")
    if dynamic and registration is not None:
        raise ValueError("Rigid surface association requires a stationary scene")
    cv = _cv()
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    labels = {}
    active = {}
    previous = None
    for i, (view, instances) in enumerate(samples):
        rgb = view.frame.rgb
        h, w = rgb.shape[:2]
        scale = min(1.0, 480 / w)
        size = (round(w * scale), round(h * scale))
        gray = cv.resize(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), size)
        if previous is not None and active:
            if previous.shape != gray.shape:
                raise ValueError("Video resolution changed")
            y, x = np.indices(gray.shape, dtype=np.float32)
            delta = flow.calc(gray, previous, None)
            x += delta[:, :, 0]
            y += delta[:, :, 1]
            for name, track in list(active.items()):
                if i - track.last > max_gap + 1:
                    del active[name]
                else:
                    track.mask = cv.remap(track.mask, x, y, cv.INTER_NEAREST)
        previous = gray
        reset = False
        if stabilizer is not None:
            stabilizer.update(gray, instances, (w, h))
            reset = stabilizer.report["status"] == "reset"
        items = []
        for item in instances:
            if item.mask.shape != (h, w) or item.mask.sum() < 32:
                raise ValueError("Expected full-size object masks of at least 32 pixels")
            mask = cv.resize(item.mask.astype(np.uint8), size, interpolation=cv.INTER_NEAREST)
            box = np.asarray(item.box)
            center = (box[:2] + box[2:]) / 2
            if stabilizer is not None:
                center = stabilizer.center(center)
            items.append(
                (
                    item,
                    mask,
                    _appearance(rgb, item.mask),
                    center,
                    float(item.mask.sum()),
                    _chroma(rgb, item.mask) if dynamic else None,
                    _surface(view.frame, item.mask, registration, i),
                )
            )
        choices = list(active.values())
        scores = np.zeros((len(choices), len(items)))
        for a, state in enumerate(choices):
            track, pred, color, last = state.name, state.mask, state.color, state.last
            for b, (item, mask, hist, center, area, chroma, surface) in enumerate(items):
                common = np.count_nonzero(pred & mask)
                iou = common / max(1, np.count_nonzero(pred | mask))
                similarity = color @ hist
                same = item.label == labels[track].most_common(1)[0][0]
                if reset:
                    if last == i - 1 and iou > 0.35 and similarity > 0.55 and (same or iou > 0.65):
                        scores[a, b] = 0.65 * iou + 0.35 * similarity
                elif dynamic:
                    scores[a, b] = _dynamic_score(
                        state, center, area, i - last, iou, similarity, same, min(w, h), chroma
                    )
                elif state.surface is not None and surface is not None:
                    shared = state.surface.agreement(surface)
                    # Reprojection can recover a large camera displacement even
                    # when the flow mask no longer overlaps the object.
                    if shared > 0.28 and (same or similarity > 0.28 or shared > 0.66):
                        scores[a, b] = 0.58 * shared + 0.20 * similarity + 0.14 * iou + 0.08 * same
                    elif shared > 0.04 and iou > 0.25 and (same or iou > 0.5) and similarity > 0.25:
                        scores[a, b] = 0.45 * iou + 0.25 * similarity + 0.15 * shared
                elif (iou > 0.22 and (same or iou > 0.5) and (similarity > 0.24 or iou > 0.65)) or (
                    same and similarity > 0.84 and (iou > 0.04 or i - last > 1)
                ):
                    scores[a, b] = 0.62 * iou + 0.32 * similarity + 0.06 * same
        if dynamic:
            # Abstain when the appearance and trajectory cannot resolve two
            # competing re-identifications after a gap.
            candidates = scores.copy()
            for a, state in enumerate(choices):
                if i - state.last <= 1:
                    continue
                for b in np.flatnonzero(scores[a] > 0):
                    if (
                        np.count_nonzero(candidates[a] >= candidates[a, b] - 0.045) > 1
                        or np.count_nonzero(candidates[:, b] >= candidates[a, b] - 0.045) > 1
                    ):
                        scores[a, b] = 0
        rows, cols = linear_sum_assignment(scores, maximize=True)
        matched = {b: choices[a] for a, b in zip(rows, cols, strict=True) if scores[a, b] > 0}
        if reset:
            active.clear()
        output = []
        for b, (item, mask, hist, center, area, chroma, surface) in enumerate(items):
            recovered = False
            velocity = np.zeros(2)
            age = 1
            if b in matched:
                state = matched[b]
                track, color, last = state.name, state.color, state.last
                if not reset:
                    velocity = (center - state.center) / (i - last)
                    if state.age > 1:
                        velocity = 0.6 * velocity + 0.4 * state.velocity
                    if dynamic:
                        if (
                            state.age >= 4
                            and 0.30 * state.area < area < 0.84 * state.area
                            and i - last == 1
                        ):
                            # Occlusion shrinks the visible mask toward its trailing side.
                            # Only the predictor uses this extrapolation.
                            velocity = state.velocity
                            center = state.center + velocity
                            area = state.area * 0.96
                        chroma = 0.3 * chroma + 0.7 * state.chroma
                        chroma /= np.linalg.norm(chroma)
                    age = state.age + 1
                if i - last > 1:
                    recovered = True
                hist = hist * 0.35 + color * 0.65
                hist /= np.linalg.norm(hist)
            else:
                track = f"object_{len(labels) + 1:03d}"
                labels[track] = Counter()
            labels[track][item.label] += 1
            active[track] = _State(
                track, mask, hist, i, center, velocity, area, age, chroma, surface
            )
            output.append((track, item, recovered))
        yield view, output

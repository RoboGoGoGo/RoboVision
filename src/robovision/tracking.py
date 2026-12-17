"""Multi-instance tracking for overlapping camera views of a static scene."""

import json
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.optimize import linear_sum_assignment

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

    @property
    def label(self):
        return Counter(item.label for item in self.observations.values()).most_common(1)[0][0]


def _appearance(rgb, mask):
    colors = rgb[mask].astype(int) // 32
    bins = colors @ [64, 8, 1]
    return np.sqrt(np.bincount(bins, minlength=512) / len(bins))


def associate(views, detections, *, max_gap=4):
    """One assignment per view, with motion-warped masks and color-based re-identification."""
    tracks = {}
    for i, (_, matches) in enumerate(assign(zip(views, detections, strict=True), max_gap=max_gap)):
        for name, item, recovered in matches:
            if name not in tracks:
                tracks[name] = Track(name)
            tracks[name].observations[i] = item
            if recovered:
                tracks[name].recovered.append(i)
    return list(tracks.values())


def assign(samples, *, max_gap=4):
    """Stream assignments without retaining full-size masks from earlier frames."""
    if type(max_gap) is not int or max_gap < 0:
        raise ValueError("Use a nonnegative gap in selected views")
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
            for name, (track, mask, color, last) in list(active.items()):
                if i - last > max_gap + 1:
                    del active[name]
                else:
                    active[name] = (track, cv.remap(mask, x, y, cv.INTER_NEAREST), color, last)
        previous = gray
        items = []
        for item in instances:
            if item.mask.shape != (h, w) or item.mask.sum() < 32:
                raise ValueError("Expected full-size object masks of at least 32 pixels")
            mask = cv.resize(item.mask.astype(np.uint8), size, interpolation=cv.INTER_NEAREST)
            items.append((item, mask, _appearance(rgb, item.mask)))
        choices = list(active.values())
        scores = np.zeros((len(choices), len(items)))
        for a, (track, pred, color, last) in enumerate(choices):
            for b, (item, mask, hist) in enumerate(items):
                common = np.count_nonzero(pred & mask)
                iou = common / max(1, np.count_nonzero(pred | mask))
                similarity = color @ hist
                same = item.label == labels[track].most_common(1)[0][0]
                if (iou > 0.22 and (same or iou > 0.5) and (similarity > 0.24 or iou > 0.65)) or (
                    same and similarity > 0.84 and (iou > 0.04 or i - last > 1)
                ):
                    scores[a, b] = 0.62 * iou + 0.32 * similarity + 0.06 * same
        rows, cols = linear_sum_assignment(scores, maximize=True)
        matched = {b: choices[a] for a, b in zip(rows, cols, strict=True) if scores[a, b] > 0}
        output = []
        for b, (item, mask, hist) in enumerate(items):
            recovered = False
            if b in matched:
                track, _, color, last = matched[b]
                if i - last > 1:
                    recovered = True
                hist = hist * 0.35 + color * 0.65
                hist /= np.linalg.norm(hist)
            else:
                track = f"object_{len(labels) + 1:03d}"
                labels[track] = Counter()
            labels[track][item.label] += 1
            active[track] = (track, mask, hist, i)
            output.append((track, item, recovered))
        yield view, output

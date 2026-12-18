"""Bounded keyframe selection and one-object tracking for a moving camera."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .registration import Frame, _cv, _matches, _sift


@dataclass(frozen=True)
class Keyframe:
    index: int
    frame: Frame
    motion_px: float
    consistency: float


def _track(previous, current, mask, flow):
    """Warp the foreground with backward flow and check the round trip."""
    cv = _cv()
    backward = flow.calc(current, previous, None)
    forward = flow.calc(previous, current, None)
    v, u = np.indices(mask.shape, dtype=np.float32)
    x, y = u + backward[:, :, 0], v + backward[:, :, 1]
    pulled = cv.remap(mask.astype(np.uint8), x, y, cv.INTER_NEAREST).astype(bool)
    count = pulled.sum()
    if count < 32 or not 0.55 < count / mask.sum() < 1.85:
        raise ValueError("Foreground changed size abruptly")
    cycle = backward + cv.remap(forward, x, y, cv.INTER_LINEAR)
    error = np.linalg.norm(cycle[pulled], axis=1)
    confidence = float(np.mean(error <= max(1.5, min(mask.shape) * 0.005)))
    if confidence < 0.55:
        raise ValueError("Inconsistent foreground motion")
    return pulled, confidence


def _recover_plane(previous, current, mask, flow):
    """Bridge a large step using distributed matches on the target, then refine with flow."""
    cv = _cv()
    a = _sift(previous, mask.astype(np.uint8) * 255)
    b = _sift(current)
    i, j = _matches(a, b)
    if len(i) < 10:
        raise ValueError("Too few matching features")
    transform, ok = cv.findHomography(a[0][i], b[0][j], cv.RANSAC, 3)
    if transform is None or not np.isfinite(transform).all() or ok.sum() < max(10, len(i) * 0.3):
        raise ValueError("No consistent planar matches")
    support = a[0][i[ok[:, 0].astype(bool)]]
    if cv.contourArea(cv.convexHull(support.astype(np.float32))) < 0.12 * mask.sum():
        raise ValueError("Matches are too localized")
    size = mask.shape[::-1]
    warped = cv.warpPerspective(previous, transform, size)
    fg = cv.warpPerspective(mask.astype(np.uint8), transform, size, flags=cv.INTER_NEAREST)
    if not 0.55 < fg.sum() / mask.sum() < 1.85:
        raise ValueError("Unreliable mask projection")
    updated, score = _track(warped, current, fg.astype(bool), flow)
    if score < 0.7 or not 0.55 < updated.sum() / mask.sum() < 1.85:
        raise ValueError("Unreliable motion after planar alignment")
    return updated, score, int(ok.sum())


def keyframes(
    images,
    mask,
    *,
    intrinsics=None,
    min_motion=0.06,
    limit=10,
    stride=1,
    plane_recoveries=None,
    tracking_stop=None,
):
    """Stream RGB images, keeping distinct tracked views. Motion is a fraction of image width."""
    cv = _cv()
    if (
        not 0 < min_motion < 1
        or type(limit) is not int
        or not 2 <= limit <= 16
        or type(stride) is not int
        or stride < 1
    ):
        raise ValueError("Use positive stride, a motion fraction in (0,1), and 2 to 16 keyframes")
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    result = []
    for i, image in enumerate(images):
        if i % stride:
            continue
        if not result:
            frame = Frame.capture(image, intrinsics=intrinsics, mask=mask)
            if frame.mask is None:
                raise ValueError("Provide a first-frame mask")
            result.append(Keyframe(i, frame, 0.0, 1.0))
            h, w = frame.mask.shape
            scale = min(1.0, 768 / w)
            size = (round(w * scale), round(h * scale))
            current_mask = cv.resize(
                frame.mask.astype(np.uint8), size, interpolation=cv.INTER_NEAREST
            ).astype(bool)
            previous = cv.resize(cv.cvtColor(frame.rgb, cv.COLOR_RGB2GRAY), size)
            reference = previous
            confidence = 1.0
            continue
        frame = Frame.capture(image, intrinsics=result[0].frame.intrinsics)
        if frame.rgb.shape[:2] != (h, w):
            raise ValueError("Video resolution changed")
        gray = cv.resize(cv.cvtColor(frame.rgb, cv.COLOR_RGB2GRAY), size)
        recovered = False
        try:
            current_mask, score = _track(previous, gray, current_mask, flow)
        except ValueError as error:
            if plane_recoveries is None:
                raise ValueError(f"Lost foreground at frame {i}: {error}") from error
            try:
                current_mask, score, count = _recover_plane(previous, gray, current_mask, flow)
            except ValueError as failure:
                if tracking_stop is not None and len(result) >= 3:
                    tracking_stop.update(frame=i, reason=str(failure))
                    break
                raise ValueError(f"Lost foreground at frame {i}: {failure}") from failure
            plane_recoveries.append({"frame": i, "inliers": count, "flow_consistency": score})
            recovered = True
        previous = gray
        confidence = min(confidence, score)
        motion = flow.calc(gray, reference, None)
        pixels = float(np.median(np.linalg.norm(motion[current_mask], axis=1)) / scale)
        if not recovered and pixels < min_motion * w:
            continue
        full = cv.resize(
            current_mask.astype(np.uint8), (w, h), interpolation=cv.INTER_NEAREST
        ).astype(bool)
        tracked = Frame(frame.rgb, frame.intrinsics, full)
        result.append(Keyframe(i, tracked, pixels, confidence))
        if len(result) >= limit:
            break
        reference = gray
        confidence = 1.0
    if len(result) < 2:
        raise ValueError("Need two distinct views. Move the camera or reduce the motion threshold")
    return tuple(result)


def decode(path, *, timing=None):
    """Decode one frame at a time so long videos need no full-frame buffer."""
    cv = _cv()
    stream = cv.VideoCapture(str(path))
    try:
        if not stream.isOpened():
            raise ValueError("Could not open video")
        while True:
            ok, bgr = stream.read()
            if not ok:
                return
            if timing is not None:
                timing.append(
                    (
                        float(stream.get(cv.CAP_PROP_POS_MSEC)) / 1000,
                        float(stream.get(cv.CAP_PROP_FPS)),
                    )
                )
            yield cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
    finally:
        stream.release()


def extract(video, output, *, mask, baseline=None, up=(0, -1, 0), **options):
    output = Path(output)
    if output.exists():
        raise ValueError("Use a new keyframe directory")
    if baseline is not None and not 0 < baseline < np.inf:
        raise ValueError("Use a positive camera baseline in metres")
    stream = decode(video)
    try:
        selected = keyframes(stream, mask, **options)
    finally:
        stream.close()
    doc = {"up": list(up), "intrinsics": list(selected[0].frame.intrinsics), "views": []}
    if baseline is not None:
        doc["baseline_m"] = baseline
    output.mkdir(parents=True, exist_ok=False)
    for key in selected:
        stem = f"{key.index:06d}"
        Image.fromarray(key.frame.rgb).save(output / (stem + ".png"))
        Image.fromarray(key.frame.mask).save(output / (stem + "-mask.png"))
        doc["views"].append(
            {
                "image": stem + ".png",
                "mask": stem + "-mask.png",
                "frame_index": key.index,
                "motion_px": key.motion_px,
                "flow_consistency": key.consistency,
            }
        )
    (output / "views.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    return doc


def register_cli(commands):
    parser = commands.add_parser(
        "keyframes", help="Track a first-frame mask and select views from a video"
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--mask", type=Path, required=True, help="White foreground in the first frame"
    )
    parser.add_argument("--intrinsics", type=float, nargs=4)
    parser.add_argument("--up", type=float, nargs=3, default=(0, -1, 0))
    parser.add_argument(
        "--baseline", type=float, help="Metres between first two selected camera centers"
    )
    parser.add_argument("--min-motion", type=float, default=0.06, help="Fraction of image width")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--limit", type=int, default=10)

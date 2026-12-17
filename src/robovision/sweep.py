"""Reconstruct one stationary subject from a short camera orbit."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from .fusion import fuse
from .labels import recognize_views, sweep_labels
from .metric import MetricDepth
from .pose import CameraMotion
from .recognition import Recognizer, object_vocabulary
from .registration import _cv
from .subject import ObjectMasker, ObjectMasks
from .texture import FINISHES, texture_options


def sweep_frames(path, *, samples=16, long_edge=640, start=0, stop=None):
    """Sample a bounded number of RGB frames from [start, stop) without retaining the movie."""
    if type(samples) is not int or not 3 <= samples <= 32:
        raise ValueError("Choose 3 to 32 samples for an object sweep")
    if type(long_edge) is not int or not 128 <= long_edge <= 2048:
        raise ValueError("Choose a long edge of 128 to 2048 pixels")
    cv = _cv()
    video = cv.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError("Could not open object video")
        count = round(video.get(cv.CAP_PROP_FRAME_COUNT))
        if stop is None:
            stop = count
        if (
            type(start) is not int
            or type(stop) is not int
            or not 0 <= start < stop <= count
            or stop - start < samples
        ):
            raise ValueError("Choose an interval in the video with at least one frame per sample")
        indices = np.linspace(start, stop - 1, samples).round().astype(int).tolist()
        images = []
        for i in indices:
            if i and not video.set(cv.CAP_PROP_POS_FRAMES, i):
                raise ValueError("Use a seekable video file")
            ok, frame = video.read()
            if not ok or round(video.get(cv.CAP_PROP_POS_FRAMES)) != i + 1:
                raise ValueError(f"Cannot read video frame {i}")
            h, w = frame.shape[:2]
            if max(w, h) > long_edge:
                ratio = long_edge / max(w, h)
                frame = cv.resize(
                    frame, (round(w * ratio), round(h * ratio)), interpolation=cv.INTER_AREA
                )
            images.append(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
        return tuple(images), tuple(indices)
    finally:
        video.release()


def _subset(views, alignment, foreground, up):
    """Rebase poses and the gravity direction if the first mask was rejected."""
    ids = foreground.retained
    if len(ids) < 3 or tuple(sorted(set(ids))) != ids or ids[0] < 0 or ids[-1] >= len(views):
        raise ValueError("Expected at least three ordered foreground indices")
    poses = np.asarray(alignment.poses, float)
    first = poses[ids[0]]
    if up is None:
        # Assumes a handheld sweep with limited roll. This is an orientation prior.
        up = np.median(-poses[:, 1, :3], axis=0)
    direction = np.asarray(up, float)
    if direction.shape != (3,) or not 1e-8 < np.linalg.norm(direction) < np.inf:
        raise ValueError("Supply a world up vector in the first camera")
    selected = tuple(replace(views[i], mask=foreground.masks[i]) for i in ids)
    relative = poses[list(ids)] @ np.linalg.inv(first)
    relative[0] = np.eye(4)
    return selected, replace(alignment, poses=tuple(relative)), first[:3, :3] @ direction


class ObjectScanner:
    """Reuse models across many single-object sweeps. The models load only when needed."""

    def __init__(
        self,
        *,
        device="cpu",
        pose_model="base",
        refine=False,
        pose_dir=None,
        sam_dir=None,
        depth_dir=None,
        motion=None,
        masker=None,
        scale_predictor=None,
        recognize=False,
        labels=None,
        clip_dir=None,
        recognizer=None,
    ):
        self.device = device
        self.pose_model = pose_model
        self.refine = refine
        self.pose_dir, self.sam_dir, self.depth_dir = pose_dir, sam_dir, depth_dir
        self.motion = motion
        self.masker = masker
        self.scale_predictor = scale_predictor
        if recognizer is not None and (clip_dir is not None or labels is not None):
            raise ValueError("Configure labels and weights on the supplied recognizer")
        self.recognizer = recognizer
        self.clip_dir = clip_dir
        self.labels = object_vocabulary(labels) if labels is not None else None
        self.recognize = recognize or any(x is not None for x in (labels, recognizer, clip_dir))

    def __call__(self, images, *, baseline=None, **options):
        """Estimate camera intrinsics and poses directly from 3 to 32 ordered RGB views."""
        if baseline is not None and options.get("extent") is not None:
            raise ValueError("Choose one measured baseline or object extent")
        if self.motion is None:
            self.motion = CameraMotion(
                device=self.device, model=self.pose_model, model_dir=self.pose_dir
            )
        views, alignment = self.motion(images, baseline=baseline)
        if self.refine:
            from .refinement import refine_cameras

            motion = self.motion if isinstance(self.motion, CameraMotion) else None
            views, alignment = refine_cameras(views, alignment, motion=motion)
        return self.scan(views, alignment, **options)

    def video(self, path, *, samples=16, long_edge=640, start=0, stop=None, **options):
        """Sample an orbit around a single stationary object. Return a Scan for saving or placement."""
        images, indices = sweep_frames(
            path, samples=samples, long_edge=long_edge, start=start, stop=stop
        )
        scan = self(images, **options)
        scan.fusion["sweep"]["video_frames"] = list(indices)
        return scan

    def foreground(self, views, alignment):
        """Use supplied masks if complete. Otherwise select the subject from the RGB observations."""
        if not 3 <= len(views) <= 32 or len(views) != len(alignment.poses):
            raise ValueError("Expected 3 to 32 registered views")
        if any(f.mask is not None for f in views):
            if not all(f.mask is not None for f in views):
                raise ValueError("Provide a mask on every view or leave all masks unspecified")
            return ObjectMasks(tuple(f.mask for f in views), tuple(range(len(views))), ())
        if self.masker is None:
            self.masker = ObjectMasker(
                device=self.device, model_dir=self.sam_dir, recover=self.refine
            )
        return self.masker(views, alignment)

    def scan(
        self,
        views,
        alignment,
        *,
        foreground=None,
        up=None,
        extent=None,
        label="",
        resolution=64,
        mass=None,
        density=None,
        friction=None,
        finish=None,
        material_estimator=None,
        max_misses=None,
        flat_base=False,
    ):
        """Fuse registered frames, with optional input masks or a reviewed foreground selection."""
        views = tuple(views)
        if not 3 <= len(views) <= 32 or len(views) != len(alignment.poses):
            raise ValueError("Expected 3 to 32 registered views")
        if extent is not None and (
            not 0 < extent < np.inf or alignment.scale_source != "arbitrary"
        ):
            raise ValueError("Use a positive object extent with an unscaled camera path")
        if foreground is None:
            foreground = self.foreground(views, alignment)
            method = (
                "supplied"
                if views[0].mask is not None
                else ("slimsam" if isinstance(self.masker, ObjectMasker) else "custom")
            )
        else:
            method = "provided_selection"
        if len(foreground.masks) != len(views):
            raise ValueError("The foreground selection must match the input views")
        selected, registration, direction = _subset(views, alignment, foreground, up)
        predictor = None
        if alignment.scale_source == "arbitrary" and extent is None:
            if self.scale_predictor is None:
                self.scale_predictor = MetricDepth(device=self.device, model_dir=self.depth_dir)
            predictor = self.scale_predictor
        if max_misses is None:
            max_misses = max(1, len(selected) // 6)
        scan = fuse(
            selected,
            alignment=registration,
            up=direction,
            extent=extent,
            scale_predictor=predictor,
            resolution=resolution,
            mass=mass,
            density=density,
            friction=friction,
            finish=finish,
            material_estimator=material_estimator,
            label=label,
            device=self.device,
            max_misses=max_misses,
            flat_base=flat_base,
        )
        scan.fusion["sweep"] = {
            "inputs": len(views),
            "retained": list(foreground.retained),
            "masks": method,
            "agreement": list(foreground.agreement),
            "up": "image_vertical" if up is None else "supplied",
            "up_in_retained_camera": (direction / np.linalg.norm(direction)).tolist(),
        }
        if getattr(foreground, "recovered", False):
            scan.fusion["sweep"]["edge_recovery"] = True
        if self.recognize:
            if self.recognizer is None:
                self.recognizer = Recognizer(
                    device=self.device,
                    model_dir=self.clip_dir,
                    object_labels=sweep_labels(self.labels),
                )
            result = recognize_views(
                scan.views, self.recognizer, input_indices=foreground.retained, labels=self.labels
            )
            # Only a supplied label can inform density and other physical priors.
            if label:
                result["source"] = "supplied"
            elif result["label"]:
                result["source"] = "predicted"
                scan.fusion["object_label"] = result["label"].replace("_", " ")
            else:
                result["source"] = "unknown"
            scan.fusion["recognition"] = result
        return scan


def register_cli(commands):
    parser = commands.add_parser(
        "object",
        help="Build a textured GGG and GLB pair from a single-object video or ordered photos",
    )
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--label", default="", help="Object label for the catalog and physical priors"
    )
    parser.add_argument(
        "--recognize",
        action="store_true",
        help="Compare retained masks to catalog and everyday object names with CLIP",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        help="Recognize objects using a custom text file with one name per line",
    )
    parser.add_argument("--clip-dir", type=Path, help="Enable recognition with local CLIP weights")
    parser.add_argument("--pose-model", choices=("base", "small"), default="base")
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Check camera geometry with feature tracks and retry weak foreground selections",
    )
    parser.add_argument(
        "--flat-base",
        action="store_true",
        help="Trim hidden geometry under an object known to rest on a flat horizontal base",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Save a masked input crop and a matching GLB preview for Studio",
    )
    texture_options(parser)
    parser.add_argument("--pose-dir", type=Path)
    parser.add_argument("--sam-dir", type=Path)
    parser.add_argument("--depth-dir", type=Path)
    parser.add_argument("--resolution", type=int, default=64, help="Voxel resolution, 16 to 160")
    parser.add_argument("--samples", type=int, help="Number of video frames, default 16")
    parser.add_argument("--start", type=int, help="First video frame to consider")
    parser.add_argument("--stop", type=int, help="Exclusive video frame limit")
    parser.add_argument("--long-edge", type=int, help="Maximum video frame dimension, default 640")
    parser.add_argument("--up", nargs=3, type=float, help="World up in the first camera")
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument(
        "--extent", type=float, help="Longest side of the aligned bounding box in metres"
    )
    scale.add_argument(
        "--baseline", type=float, help="Distance between first two sampled cameras in metres"
    )
    parser.add_argument("--mass", type=float, help="Mass in kilograms")
    parser.add_argument("--friction", type=float)
    parser.add_argument("--finish", choices=sorted(FINISHES))


def run(
    inputs,
    output,
    *,
    device,
    pose_model,
    pose_dir,
    sam_dir,
    depth_dir,
    refine=False,
    texture=True,
    compact=True,
    preview=False,
    recognize=False,
    labels=None,
    clip_dir=None,
    **options,
):
    if Path(output).exists():
        raise FileExistsError("Use a new output directory")
    if preview and not texture:
        raise ValueError("Input previews require a texture")
    if labels is not None:
        if labels.stat().st_size > 1024 * 1024:
            raise ValueError("Object names file exceeds one MiB")
        labels = [
            s.strip() for s in labels.read_text(encoding="utf-8-sig").splitlines() if s.strip()
        ]
    scanner = ObjectScanner(
        recognize=recognize,
        labels=labels,
        clip_dir=clip_dir,
        device=device,
        pose_model=pose_model,
        refine=refine,
        pose_dir=pose_dir,
        sam_dir=sam_dir,
        depth_dir=depth_dir,
    )
    video = {k: options.pop(k) for k in ("samples", "start", "stop", "long_edge")}
    video = {k: v for k, v in video.items() if v is not None}
    if len(inputs) == 1:
        scan = scanner.video(inputs[0], **video, **options)
    elif len(inputs) >= 3 and not video:
        scan = scanner(inputs, **options)
    else:
        raise ValueError("Pass a video file or 3 to 32 photos without video sampling options")
    report = scan.save(output, texture=texture, compact=compact, preview=preview)
    summary = {
        "size_m": report["size_m"],
        "scale_source": report["fusion"]["scale_source"],
        "triangles": report["triangles"],
        "views": report["views"],
        "input_frames": report["fusion"]["sweep"]["inputs"],
        "projected_area_fraction": report["projected_area_fraction"],
        "texture": report["texture"].get("selection", "off"),
    }
    if "recognition" in scan.fusion:
        result = scan.fusion["recognition"]
        summary.update(
            object_label=scan.fusion["object_label"] or None,
            label_source=result["source"],
            recognition=result["decision"],
            candidates=result["candidates"],
        )
    return summary

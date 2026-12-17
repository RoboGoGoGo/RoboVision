"""Temporal sampling for demonstrations. Stationary camera intervals are retained."""

from collections import Counter, defaultdict
from contextlib import closing
from itertools import islice
from pathlib import Path

import numpy as np

from .capture import capture
from .movie import _sensor
from .recording import Writer, entities_for, publish, world_from_first
from .registration import Frame
from .scene import Scene
from .segment import Segmenter
from .stabilization import Stabilizer
from .tracking import assign, detections
from .video import Keyframe, decode


def _samples(
    images, detector, *, stride, batch_size, intrinsics, sensor_dir, depth_scale, threshold
):
    if type(stride) is not int or stride < 1 or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Use a positive stride and batch size")
    selected = islice(enumerate(images), 0, None, stride)
    while batch := list(islice(selected, batch_size)):
        views = []
        for index, rgb in batch:
            frame = Frame.capture(rgb, intrinsics=intrinsics)
            if intrinsics is None:
                intrinsics = frame.intrinsics
            views.append(Keyframe(index, frame, 0.0, 1.0))
        if sensor_dir is not None:
            views = _sensor(views, sensor_dir, depth_scale)
        found = detections(views, detector, threshold=threshold, batch_size=batch_size)
        yield from zip(views, found, strict=True)


def record_actions(
    video,
    output,
    *,
    stride=1,
    batch_size=2,
    max_gap=4,
    fps=None,
    sensor_dir=None,
    depth_scale=0.001,
    intrinsics=None,
    up=None,
    height=None,
    backend="hybrid",
    device="cpu",
    labels=None,
    threshold=None,
    detector_dir=None,
    sam_dir=None,
    detector=None,
    snapshot=False,
    interactions=False,
    layout=None,
    stabilize=False,
):
    """Keep timed observations, with an optional fixed-camera RGB-D starting layout."""
    if stabilize and (layout is not None or snapshot):
        raise ValueError("Do not combine stabilization with a fixed-camera layout")
    stabilizer = Stabilizer() if stabilize else None
    if layout is not None:
        if snapshot or any(x is not None for x in (intrinsics, up, height)):
            raise ValueError(
                "A supplied layout already defines the fixed camera and starting scene"
            )
        if sensor_dir is None:
            raise ValueError("Supply aligned depth with the layout")
    if (up is not None or height is not None) and not snapshot:
        raise ValueError("Use --snapshot to calibrate a fixed camera")
    if snapshot and any(x is None for x in (sensor_dir, intrinsics, up, height)):
        raise ValueError("A fixed-camera snapshot requires depth, intrinsics, up and camera height")
    if interactions:
        from .interaction import PROMPTS

        if backend not in ("hybrid", "grounded"):
            raise ValueError("Interaction prompts require the grounded detector")
        backend = "grounded"
        labels = list(dict.fromkeys([*PROMPTS, *(labels or [])]))
    votes = defaultdict(Counter)
    scene = None
    pose = None
    with publish(output) as root:
        writer = Writer(root, "action")
        if layout is not None:
            scene = Scene.load(layout)
            scene._write(root)
            pose = world_from_first(scene.camera)
            intrinsics = scene.camera.intrinsics
            reserved = {n.name for n in scene.nodes}
        if detector is None:
            detector = Segmenter(
                backend,
                labels=labels,
                device="cpu" if backend == "components" else device,
                detector_dir=detector_dir,
                sam_dir=sam_dir,
            )
        with closing(decode(video, timing=writer.timing)) as images:
            samples = _samples(
                images,
                detector,
                stride=stride,
                batch_size=batch_size,
                intrinsics=intrinsics,
                sensor_dir=sensor_dir,
                depth_scale=depth_scale,
                threshold=threshold,
            )
            for view, items in assign(
                samples, max_gap=max_gap, dynamic=True, stabilizer=stabilizer
            ):
                frame = view.frame
                if snapshot and not view.index:
                    scene = capture(
                        frame.rgb,
                        depth=frame.depth,
                        instances=[item for _, item, _ in items],
                        instance_names=[key for key, _, _ in items],
                        intrinsics=intrinsics,
                        up=up,
                        height=height,
                    )
                    scene._write(root)
                    pose = world_from_first(scene.camera)
                row = writer.frame(view.index, frame.rgb, depth=frame.depth, pose=pose)
                if stabilizer:
                    row["stabilization"] = stabilizer.report
                for key, item, recovered in items:
                    if layout is not None:
                        # Existing models and detected tracks have independent identities.
                        key = "track_" + key
                        if key in reserved:
                            raise ValueError(f"Rename the model {key} to avoid a track collision")
                    votes[key][item.label] += 1
                    obs = writer.observe(row, key, item, recovered=recovered)
                    if stabilizer:
                        obs["stabilized_px"] = stabilizer.center(obs["center_px"]).tolist()
                    if frame.depth is not None and intrinsics is not None:
                        z = frame.depth
                        v, u = np.nonzero(item.mask & (z > 0) & np.isfinite(z))
                        if len(v) >= 16:
                            fx, fy, cx, cy = intrinsics
                            xyz = (
                                np.column_stack([(u - cx) / fx, (v - cy) / fy, np.ones(len(v))])
                                * z[v, u, None]
                            )
                            obs["surface_camera_m"] = np.median(xyz, axis=0).tolist()
                            if pose is not None:
                                obs["surface_world_m"] = np.median(
                                    xyz @ pose[:3, :3].T + pose[:3, 3], axis=0
                                ).tolist()
        if len(writer.frames) < 2:
            raise ValueError("Select at least two video frames")
        entities = {k: {"label": counts.most_common(1)[0][0]} for k, counts in votes.items()}
        if scene:
            entities = entities_for(scene, [(k, v["label"]) for k, v in entities.items()])
        return writer.finish(
            entities=entities,
            calibration={
                "intrinsics": intrinsics,
                "fixed_camera": snapshot or layout is not None,
                "supplied_layout": layout is not None,
                "snapshot_frame": 0 if snapshot else None,
            },
            fps=fps,
        )


def register_cli(commands):
    from .scene_cli import detector_options

    cmd = commands.add_parser(
        "record", help="Track demonstrations at a fixed frame stride, retaining pauses"
    )
    cmd.add_argument("video", type=Path)
    cmd.add_argument("-o", "--output", required=True, type=Path)
    detector_options(cmd)
    cmd.set_defaults(backend="hybrid")
    cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cmd.add_argument(
        "--interactions",
        action="store_true",
        help="Use grounded actor, object and part prompts plus any --label",
    )
    cmd.add_argument(
        "--stabilize",
        action="store_true",
        help="Estimate image motion from tracked background features",
    )
    cmd.add_argument("--fps", type=float)
    cmd.add_argument("--stride", type=int, default=1)
    cmd.add_argument("--max-gap", type=int, default=4)
    cmd.add_argument("--batch-size", type=int, default=2)
    cmd.add_argument("--sensor-dir", type=Path)
    cmd.add_argument(
        "--layout", type=Path, help="Use a calibrated scene directory with aligned depth"
    )
    cmd.add_argument("--depth-scale", type=float, default=0.001)
    cmd.add_argument("--intrinsics", type=float, nargs=4)
    cmd.add_argument("--up", type=float, nargs=3)
    cmd.add_argument("--camera-height", dest="height", type=float)
    cmd.add_argument(
        "--snapshot",
        action="store_true",
        help="Recover first-frame placements using a fixed RGB-D camera",
    )

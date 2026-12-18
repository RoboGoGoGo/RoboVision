"""Read a photo, orbit video or existing masked track without changing the source."""

from contextlib import closing
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .box import _measurements, fit_box
from .box_views import _camera_poses, fit_box_views
from .camera import Camera
from .recording import Recording, Writer, _digest, entities_for, publish, world_from_first
from .registration import Frame, Registration, register
from .scene import Node, Scene
from .segment import Instance
from .video import decode, keyframes


def _track_frames(take, select):
    if take.data["kind"] not in ("photo", "scan"):
        raise ValueError("Use a static photo or a stationary-object scan")
    if select not in take.data["entities"]:
        raise ValueError("Use --select with a track name from recording.json")
    rows = [r for r in take.data["frames"] if "mask" in r["objects"].get(select, {})]
    if not rows:
        raise ValueError("No masks for the selected track")
    if len(rows) > 64:
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, 64, dtype=int)]
    calib = take.data["calibration"]
    if not calib or not calib.get("intrinsics"):
        raise ValueError("A saved track needs camera intrinsics")
    k = calib["intrinsics"]
    frames = []
    for row in rows:
        obs = row["objects"][select]
        depth = None
        if "depth_m" in row and calib.get("scale_source") == "depth":
            depth = np.load(BytesIO(take.read(row["depth_m"])), allow_pickle=False)
        with (
            Image.open(BytesIO(take.read(row["rgb"]))) as rgb,
            Image.open(BytesIO(take.read(obs["mask"]))) as mask,
        ):
            frames.append(Frame.capture(rgb, mask=mask, intrinsics=k, depth=depth))
    return rows, frames


def _recording(path, select, options):
    take = Recording.load(path)
    rows, frames = _track_frames(take, select)
    calib = take.data["calibration"]
    if take.data["kind"] == "photo":
        frame = frames[0]
        scan = fit_box(frame.rgb, mask=frame.mask, intrinsics=frame.intrinsics, **options)
    else:
        world = _camera_poses([r.get("world_from_camera") for r in rows], len(rows))
        alignment = Registration(
            tuple(np.linalg.inv(world) @ world[0]), (), calib.get("scale_source", "unknown")
        )
        scan = fit_box_views(frames, alignment=alignment, up=world[0, 2, :3], **options)
        scan.fusion["sweep"].update(
            video_frames=[r["frame"] for r in rows],
            masks="recording",
            recovered_frames=[r["frame"] for r in rows if r["objects"][select].get("recovered")],
        )
    scan.fusion.update(
        source_recording=take.id,
        source_track=select,
        source_label=take.data["entities"][select]["label"],
        intrinsics_source="recording",
    )
    timing = {row["frame"]: (row["time_s"], None) for row in rows}
    return scan, timing, take.data["clock"]


def _register_keys(keys):
    if len(keys) < 3:
        raise ValueError("Move around the box to capture at least three distinct views")
    # Close first pairs sometimes have rotation but no triangulable baseline.
    # Keep frame zero as the mask and gravity reference on every retry.
    for second in range(1, min(len(keys) - 1, 6)):
        selected = (keys[0], *keys[second:])
        frames = tuple(item.frame for item in selected)
        try:
            registration, samples = register(frames, baseline=1.0, return_samples=True)
            return selected, replace(registration, scale_source="arbitrary"), samples
        except ValueError:
            if second == min(len(keys) - 2, 5):
                raise


def _video(path, mask, intrinsics, up, options, **sampling):
    if mask is None:
        raise ValueError("Supply a mask of the stationary box in the first frame")
    _measurements(
        options["longest"], options["size"], options["mass"], options["friction"], options["label"]
    )
    if type(sampling["limit"]) is not int or not 3 <= sampling["limit"] <= 16:
        raise ValueError("Use a limit of 3 to 16 video frames")
    timing, recoveries, stop = [], [], {}
    with closing(decode(path, timing=timing)) as images:
        keys = keyframes(
            images,
            mask,
            intrinsics=intrinsics,
            plane_recoveries=recoveries,
            tracking_stop=stop,
            **sampling,
        )
    selected, alignment, samples = _register_keys(keys)
    scan = fit_box_views(
        [item.frame for item in selected],
        alignment=alignment,
        samples=samples,
        up=up,
        **options,
    )
    scan.fusion["sweep"].update(
        video_frames=[item.index for item in selected],
        masks="first_mask_flow",
        flow_consistency=[item.consistency for item in selected],
        plane_recoveries=recoveries,
    )
    if stop:
        scan.fusion["sweep"]["stop"] = stop
    scan.fusion["intrinsics_source"] = "supplied" if intrinsics is not None else "estimated"
    return scan, timing, "decoder"


def _record(root, scan, timing, clock):
    """Place the box on its local support plane, retaining measured frame IDs."""
    data = scan.fusion
    pose = np.asarray(data["first_camera_from_asset"])
    normal = pose[:3, 2]
    camera = Camera(data["intrinsics"][0], normal, float(-normal @ pose[:3, 3]))
    world = world_from_first(camera)
    model = world @ pose
    name = data.get("source_track", "box")
    node = Node.from_scan(
        root, name=name, bottom=(*model[:2, 3], 0), yaw=np.arctan2(model[1, 0], model[0, 0])
    )
    scene = Scene(
        camera,
        (node,),
        {
            "source": "box",
            "image_size": list(scan.views[0].mask.shape[::-1]),
            "scale_source": data["scale_source"],
            "support": "assumed_box_base",
        },
    )
    scene._write(root)
    writer = Writer(root, "photo" if len(scan.views) == 1 else "scan")
    writer.timing = timing
    sweep = data.get("sweep", {})
    for view, relative, i in zip(
        scan.views, data["camera_from_first"], sweep.get("retained", [0]), strict=True
    ):
        index = sweep.get("video_frames", [0])[i]
        row = writer.frame(index, view.rgb, pose=world @ np.linalg.inv(relative), depth=view.depth)
        score = sweep["agreement"][i] if sweep else data["box"]["mask_iou"]
        item = Instance(node.label, score, view.mask)
        recovered = index in sweep.get("recovered_frames", []) or any(
            r["frame"] == index for r in sweep.get("plane_recoveries", [])
        )
        obs = writer.observe(row, name, item, recovered=recovered)
        obs.update(
            score_source="box_mask_iou",
            world_from_asset=node.place.root.tolist(),
            pose_source="stationary_box_fit",
        )
    entities = entities_for(scene, [(name, node.label)])
    entities[name].update(visual_sha256=_digest(node.visual), size_m=scan.size.tolist())
    if "source_recording" in data:
        entities[name].update(source_recording=data["source_recording"], source_track=name)
    return writer.finish(
        entities=entities,
        calibration={
            "intrinsics": camera.intrinsics,
            "scale_source": data["scale_source"],
            "support": "assumed_box_base",
        },
        clock=clock,
    )


def export_box(
    source,
    output,
    *,
    label="box",
    select=None,
    mask=None,
    intrinsics=None,
    up=None,
    longest=None,
    size=None,
    mass=None,
    finish="paperboard",
    friction=None,
    preview=False,
    record=False,
    stride=None,
    limit=None,
    min_motion=None,
):
    """Publish a scan, optionally including a scene and timed source observations."""
    path = Path(source)
    options = {
        "longest": longest,
        "size": size,
        "mass": mass,
        "finish": finish,
        "friction": friction,
        "label": label,
    }
    sampling = {
        k: v
        for k, v in (("stride", stride), ("limit", limit), ("min_motion", min_motion))
        if v is not None
    }
    with publish(output) as root:
        if path.is_dir():
            if mask is not None or intrinsics is not None or up is not None or sampling:
                raise ValueError("Use the masks and calibration saved with the recording")
            scan, timing, clock = _recording(path, select, options)
        elif select is not None:
            raise ValueError("--select requires a recording")
        elif path.suffix.lower() in {".avi", ".mp4", ".mov", ".mkv", ".webm", ".m4v"}:
            sampling.setdefault("limit", 16)
            sampling.setdefault("min_motion", 0.045)
            scan, timing, clock = _video(path, mask, intrinsics, up, options, **sampling)
        else:
            if up is not None or sampling:
                raise ValueError("Use --up and sampling options only with video")
            scan = fit_box(path, mask=mask, intrinsics=intrinsics, **options)
            timing, clock = [], "still"
        report = scan._write(root, preview=preview)
        if record:
            report = {**report, **_record(root, scan, timing, clock)}
    return report

"""Convert overlapping views into an editable scene in a shared metric frame."""

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

from .camera import Camera, _reference_scale, calibrate
from .capture import SUPPORTS
from .depth import DepthFrame
from .fusion import fuse
from .monocular import depth_model as load_depth
from .monocular import estimate_depth
from .photogrammetry import register_rgb
from .recording import Writer, entities_for, world_from_first
from .registration import Registration, register
from .scene import Scene
from .segment import Segmenter
from .support import distinct, seat
from .tracking import associate, detections, sample_video
from .validation import refine, validate
from .video import decode


def _measured(frame, mask):
    """Keep boundary pixels for silhouettes, using robust interior depths for bounds."""
    if frame.depth is None:
        return replace(frame, mask=mask)
    interior = binary_erosion(mask, iterations=2)
    z = frame.depth
    valid = interior & np.isfinite(z) & (z > 0)
    if valid.sum() < 32:
        raise ValueError("Insufficient interior depth")
    low, mid, high = np.percentile(z[valid], [15, 50, 85])
    radius = max(0.025, 2.5 * min(high - mid, mid - low), 0.025 * mid)
    keep = valid & (abs(z - mid) <= max(radius, min(0.20, high - low)))
    if keep.sum() < 32:
        raise ValueError("No consistent depth cluster")
    return replace(frame, mask=mask, depth=np.where(~mask | keep, z, 0))


def _support_height(first, tracks, up):
    surfaces = [
        t.observations[0].mask for t in tracks if t.label in SUPPORTS and 0 in t.observations
    ]
    if not surfaces or first.depth is None:
        return None
    mask = max(surfaces, key=np.count_nonzero)
    v, u = np.nonzero(mask & (first.depth > 0) & np.isfinite(first.depth))
    if len(v) < 128:
        return None
    z = first.depth[v, u]
    camera = Camera(first.intrinsics, up, 1)
    heights = 1 - camera.unproject(u, v, z)[:, 2]
    h = float(np.median(heights))
    if h > 0.01 and np.median(abs(heights - h)) < 0.03:
        return h
    return None


def _scan(track, views, registration, camera, options):
    indices = sorted(track.observations)
    if indices[0] < 0 or indices[-1] >= len(views):
        raise ValueError("Invalid track view index")
    # The track may first appear partway through the clip. Express every
    # participating camera relative to that first observation for fusion.
    anchor = registration.poses[indices[0]]
    inverse = np.linalg.inv(anchor)
    frames = [_measured(views[i].frame, track.observations[i].mask) for i in indices]
    local = Registration(
        tuple(registration.poses[i] @ inverse for i in indices), (), registration.scale_source
    )
    scan = fuse(
        frames,
        alignment=local,
        up=anchor[:3, :3] @ camera.up,
        label=track.label if options["material_estimator"] is not None else "",
        **options,
    )
    transform = inverse @ np.asarray(scan.fusion["first_camera_from_asset"])
    bottom = camera.basis @ transform[:3, 3] + [0, 0, camera.height_m]
    right = camera.basis @ transform[:3, 0]
    node = scan.node(track.name, bottom, yaw=np.arctan2(right[1], right[0]), label=track.label)
    node.evidence.update(view_indices=indices, track=track.name)
    if track.revisits:
        node.evidence["revisits"] = track.revisits
    return node


def assemble(
    views,
    tracks,
    registration,
    *,
    up,
    height=None,
    min_views=3,
    resolution=64,
    device="cpu",
    completion=False,
    budget=0.03,
    tabletop=False,
    material_estimator=None,
):
    """Fuse detections in one Z-up frame, reporting rejected tracks alongside the scene."""
    tracks = tuple(tracks)
    if len(views) != len(registration.poses) or len(views) < 2:
        raise ValueError("Supply one camera pose per selected view")
    if (
        type(min_views) is not int
        or min_views < 2
        or type(resolution) is not int
        or not 16 <= resolution <= 160
    ):
        raise ValueError("Use at least two observations and a resolution of 16 to 160")
    if device not in ("cpu", "cuda") or not 0 <= budget < np.inf:
        raise ValueError("Choose cpu or cuda and a nonnegative finite adjustment budget")
    height_source = "supplied"
    if height is None and tabletop:
        height = _support_height(views[0].frame, tracks, up)
        height_source = "detected_table_depth"
    camera = Camera(views[0].frame.intrinsics, up, 1 if height is None else height)
    options = {
        "material_estimator": material_estimator,
        "resolution": resolution,
        "device": device,
        "completion": completion,
    }
    h, w = views[0].frame.rgb.shape[:2]
    nodes = []
    rejected = {}
    for track in tracks:
        if len(track.observations) < min_views:
            rejected[track.name] = "too_few_views"
            continue
        if track.label in SUPPORTS and (tabletop or height is None):
            rejected[track.name] = "reference_surface"
            continue
        if tabletop and all(
            x == 0 or y == 0 or r == w or b == h
            for x, y, r, b in (item.box for item in track.observations.values())
        ):
            rejected[track.name] = "always_truncated"
            continue
        try:
            nodes.append(_scan(track, views, registration, camera, options))
        except ValueError as error:
            rejected[track.name] = str(error)
    nodes = distinct(
        nodes,
        tracks,
        rejected,
        measured_views=views if registration.scale_source == "depth" else None,
    )
    if not nodes:
        raise ValueError(f"No usable tracks. Check detections and camera motion. {rejected}")
    if height is None:
        # With no measured support plane assume the median bottom lies on the table.
        offset = float(np.median([n.translation[2] for n in nodes]))
        if offset >= 1:
            raise ValueError("Could not infer support height. Supply up and camera height")
        camera = replace(camera, height_m=1 - offset)
        nodes = [
            replace(n, translation=(*n.translation[:2], n.translation[2] - offset)) for n in nodes
        ]
    if tabletop:
        nodes = seat(nodes, tracks, camera, registration, height is not None, rejected)
    scene = Scene(
        camera,
        tuple(nodes),
        {
            "source": "video",
            "tabletop": tabletop,
            "scale_source": registration.scale_source,
            "image_size": [w, h],
            "rejected_tracks": rejected,
            "height_source": "median_bottom" if height is None else height_source,
            "adjustment_budget_m": budget,
        },
    )
    if not budget:
        return scene
    result = refine(scene, limit=budget, joint=True)
    if tabletop and sum(v.frame.depth is not None for v in views) >= 3:
        return _retry_contacts(scene, result, views, tracks, registration, options, budget)
    return result


def _retry_contacts(initial, result, views, tracks, registration, options, budget):
    """Retry unresolved groups with yaw-aligned fusion, retaining every original object."""

    def collisions(scene):
        return [
            (i["object"], i["other"])
            for i in validate(scene)["issues"]
            if i["kind"] == "intersection"
        ]

    active = set()
    for pair in collisions(result):
        active.update(pair)
    if not active:
        return result
    # Include the entire chain before positional refinement. Otherwise one
    # neighbor may already have consumed the remaining adjustment budget.
    pairs = collisions(initial)
    while True:
        neighbors = {k for pair in pairs if active.intersection(pair) for k in pair}
        if neighbors <= active:
            break
        active.update(neighbors)
    by_name = {track.name: track for track in tracks}
    replacements = []
    for node in initial.nodes:
        if node.name not in active:
            replacements.append(node)
            continue
        try:
            candidate = _scan(
                by_name[node.name], views, registration, initial.camera, {**options, "orient": True}
            )
        except ValueError:
            return result
        z = node.translation[2]
        evidence = {
            **candidate.evidence,
            "tabletop_shift_m": z - candidate.translation[2],
            "support_candidate": node.evidence["support_candidate"],
        }
        replacements.append(
            replace(candidate, translation=(*candidate.translation[:2], z), evidence=evidence)
        )
    alternate = refine(replace(initial, nodes=tuple(replacements)), limit=budget, joint=True)
    if not validate(alternate)["ok"]:
        return result
    for old, new in zip(initial.nodes, alternate.nodes, strict=True):
        if np.linalg.norm(np.subtract(old.translation, new.translation)) > budget:
            return result
    return replace(alternate, evidence={**initial.evidence, "oriented_refit": sorted(active)})


def _aligned(views, baseline, depth, *, dense=False):
    # With unknown baseline the second selected view can be too close for
    # triangulation. Never silently change the pair a user measured.
    attempts = min(5, len(views)) if depth is not None else 2
    for second in range(1, attempts):
        sample = (views[0], *views[second:])
        try:
            registration = register(
                [k.frame for k in sample],
                baseline=baseline,
                scale_depth=depth,
                return_samples=dense,
            )
            return sample, registration
        except ValueError:
            if second == attempts - 1:
                raise
    raise ValueError("Need overlapping images")


def _guided_views(views, samples, predictor, first_depth):
    from .photogrammetry import _guided_depth

    result = []
    details = []
    for i, (v, points) in enumerate(zip(views, samples, strict=True)):
        f = v.frame
        raw = (
            first_depth
            if i == 0 and first_depth is not None
            else estimate_depth(predictor, f.rgb, f.intrinsics)
        )
        try:
            z, stats = _guided_depth(raw, points)
        except ValueError as error:
            raise ValueError(f"Cannot align depth at video frame {v.index}: {error}") from error
        result.append(replace(v, frame=replace(f, depth=z.astype(np.float32))))
        details.append(stats)
    return tuple(result), details


def _sensor(views, folder, scale):
    if not 0 < scale < np.inf:
        raise ValueError("Use positive metres per depth unit")
    result = []
    for view in views:
        path = Path(folder) / f"{view.index:06d}.png"
        if not path.exists():
            path = path.with_suffix(".npy")
        z = DepthFrame.read(path, view.frame.intrinsics).depth.astype(float) * scale
        if not (np.isfinite(z) & (z > 0)).any():
            raise ValueError(f"No depth for frame {view.index}")
        result.append(replace(view, frame=replace(view.frame, depth=z)))
    return tuple(result)


def _save(path, scene, views, registration, tracks, check, preview, timing, fps):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        root = Path(folder) / "scene"
        scene.save(root)
        writer = None
        if timing is not None:
            writer = Writer(root, "scan")
            writer.timing = timing
            for v, p in zip(views, registration.poses, strict=True):
                writer.frame(
                    v.index,
                    v.frame.rgb,
                    depth=v.frame.depth,
                    pose=world_from_first(scene.camera) @ np.linalg.inv(p),
                )
        (root / "masks").mkdir()
        manifest = []
        for track in tracks:
            row = {
                "name": track.name,
                "label": track.label,
                "recovered_views": track.recovered,
                "revisits": track.revisits,
                "observations": [],
            }
            for i, item in track.observations.items():
                mask = f"masks/{track.name}_{views[i].index:06d}.png"
                Image.fromarray(item.mask).save(root / mask)
                if writer:
                    writer.observe(
                        writer.frames[i],
                        track.name,
                        item,
                        mask=mask,
                        recovered=i in track.recovered,
                    )
                row["observations"].append(
                    {"view": i, "mask": mask, "label": item.label, "score": item.score}
                )
            manifest.append(row)
        cameras = {
            **registration.report(),
            "intrinsics": scene.camera.intrinsics,
            "frame_indices": [v.index for v in views],
            "motion_px": [v.motion_px for v in views],
            "world_from_first": world_from_first(scene.camera).tolist(),
        }
        for filename, doc in [("cameras", cameras), ("tracks", manifest), ("validation", check)]:
            (root / (filename + ".json")).write_text(
                json.dumps(doc, indent=2, allow_nan=False) + "\n"
            )
        if preview:
            from .replay import movie

            movie(root, views, tracks, simulate=preview == "physics")
        summary = {}
        if writer:
            summary = writer.finish(
                entities=entities_for(scene, [(t.name, t.label) for t in tracks]),
                calibration={
                    "intrinsics": scene.camera.intrinsics,
                    "scale_source": registration.scale_source,
                    **{
                        k: scene.evidence[k]
                        for k in ("depth", "depth_model", "registration")
                        if k in scene.evidence
                    },
                },
                fps=fps,
            )
        root.rename(path)
        return summary


class _LazyDetector:
    def __init__(self, factory):
        self.factory = factory
        self.model = None

    def batch(self, *args, **kwargs):
        if self.model is None:
            self.model = self.factory()
        return self.model.batch(*args, **kwargs)


def video_scene(
    video,
    output,
    *,
    intrinsics=None,
    up=None,
    height=None,
    baseline=None,
    anchors=None,
    distances=None,
    registration="native",
    sensor_dir=None,
    depth_scale=0.001,
    depth_dir=None,
    depth_model=None,
    predictor=None,
    device="cpu",
    backend="hybrid",
    labels=None,
    detector_dir=None,
    sam_dir=None,
    threshold=None,
    batch_size=2,
    cache=None,
    limit=48,
    min_motion=0.045,
    stride=1,
    max_gap=4,
    tracking="auto",
    min_views=3,
    resolution=64,
    completion=False,
    budget=0.03,
    tabletop=False,
    steps=0,
    preview="tracks",
    detector=None,
    materials=False,
    clip_dir=None,
    record=False,
    fps=None,
):
    """Decode a recording, estimate a single camera trajectory and save a portable scene."""
    output = Path(output)
    if cache is not None and output.resolve() in (
        Path(cache).resolve(),
        *Path(cache).resolve().parents,
    ):
        raise ValueError("Keep the cache outside the scene directory")
    if output.exists():
        raise ValueError("Use a new scene directory")
    if registration not in ("native", "colmap"):
        raise ValueError("Choose native or colmap registration")
    if sum(x is not None for x in (baseline, sensor_dir, anchors, distances)) > 1:
        raise ValueError("Choose one baseline, sensor depth, depth anchors or measured distances")
    if sensor_dir is not None and registration == "colmap":
        raise ValueError("Use native registration with sensor depth")
    dense = tracking == "revisit" and sensor_dir is None and registration == "native"
    predict = sensor_dir is None and (dense or registration == "colmap" or baseline is None)
    if not predict and any(x is not None for x in (depth_model, depth_dir, predictor)):
        raise ValueError("A depth model cannot be used with sensor depth or a native baseline")
    if predictor is not None and (depth_dir is not None or depth_model is not None):
        raise ValueError("Choose an external predictor or a depth model")
    if tracking not in ("auto", "flow", "revisit"):
        raise ValueError("Choose auto, revisit or flow for video tracking")
    if preview not in ("tracks", "physics", None):
        raise ValueError("Choose tracks or physics preview")
    timing = [] if record else None
    if fps is not None and not record:
        raise ValueError("Use --record with --fps")
    with closing(decode(video, timing=timing)) as images:
        views = sample_video(
            images, intrinsics=intrinsics, stride=stride, min_motion=min_motion, limit=limit
        )
    initial = views
    if predict and predictor is None:
        predictor = load_depth(depth_model, device=device, model_dir=depth_dir)
    evidence = {
        "intrinsics": "estimated" if intrinsics is None else "supplied",
        "up": "supplied",
        "limit_reached": len(views) == limit,
        "registration": registration,
    }
    if registration == "colmap":
        frames, alignment, details = register_rgb(
            (v.frame for v in views),
            predictor=predictor,
            refine_focal=intrinsics is None,
            baseline=baseline,
            anchors=anchors,
            distances=distances,
        )
        evidence.update(details)
        views = tuple(replace(v, frame=f) for v, f in zip(views, frames, strict=True))
        depth = frames[0].depth
    else:
        predicted = None
        if sensor_dir is not None:
            views = _sensor(views, sensor_dir, depth_scale)
        elif predict and baseline is None:
            frame = views[0].frame
            predicted = estimate_depth(predictor, frame.rgb, frame.intrinsics)
            evidence["depth_model"] = getattr(predictor, "backend", "custom")
            if anchors is not None or distances is not None:
                factor, reference = _reference_scale(
                    predicted, frame.intrinsics, anchors, distances
                )
                predicted = predicted * factor
                evidence.update(depth_multiplier=factor, **reference)
        views, alignment = _aligned(views, baseline, predicted, dense=dense)
        if dense:
            alignment, samples = alignment
            views, stats = _guided_views(views, samples, predictor, predicted)
            evidence.update(
                depth="monocular",
                depth_model=getattr(predictor, "backend", "custom"),
                depth_guidance=stats,
            )
        if anchors is not None or distances is not None:
            alignment = replace(alignment, scale_source=next(iter(reference)))
        depth = views[0].frame.depth if dense or not predict else predicted
    # Release any locally loaded depth weights before allocating the detector.
    del predictor
    first = views[0].frame
    evidence["skipped_bootstrap_frames"] = [
        v.index for v in initial[1 : len(initial) - len(views) + 1]
    ]
    if up is None:
        if depth is not None:
            try:
                estimated, _, detail = calibrate(first.rgb, depth, intrinsics=first.intrinsics)
                up = estimated.up
                evidence.update(
                    up="support_plane", plane_inlier_fraction=detail["plane_inlier_fraction"]
                )
            except ValueError:
                pass
        if up is None:
            up = (0, -1, 0)
            evidence.update(up="assumed_level")
    if detector is not None and cache is not None:
        raise ValueError("Use detections() with a custom cache namespace for an external detector")
    if detector is None:
        # A complete mask cache should not require loading detector weights.
        from functools import partial

        detector_factory = partial(
            Segmenter,
            backend,
            device="cpu" if backend == "components" else device,
            labels=labels,
            detector_dir=detector_dir,
            sam_dir=sam_dir,
        )
        detector = _LazyDetector(detector_factory)
    namespace = [backend, labels, device]
    for directory in (detector_dir, sam_dir):
        if directory is not None:
            namespace.append(
                [
                    (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
                    for p in sorted(Path(directory).rglob("*"))
                    if p.is_file()
                ]
            )
    found = detections(
        views,
        detector,
        threshold=threshold,
        batch_size=batch_size,
        cache=cache,
        namespace=namespace,
    )
    use_depth = tracking != "flow" and all(v.frame.depth is not None for v in views)
    tracks = associate(
        views,
        found,
        max_gap=max_gap,
        registration=alignment if use_depth else None,
        revisit=tracking == "revisit",
    )
    evidence["tracking"] = "registered_surfaces" if use_depth else "flow"
    if tracking == "revisit":
        evidence["tracking"] = "revisit"
        evidence["rejoined_fragments"] = sum(len(t.revisits) for t in tracks)
    from .materials import MaterialEstimator

    estimator = (
        MaterialEstimator(device=device, model_dir=clip_dir) if materials or clip_dir else None
    )
    scene = assemble(
        views,
        tracks,
        alignment,
        up=up,
        height=height,
        min_views=min_views,
        resolution=resolution,
        device=device,
        completion=completion,
        budget=budget,
        tabletop=tabletop,
        material_estimator=estimator,
    )
    scene.evidence.update(evidence)
    check = validate(scene, steps=steps)
    summary = _save(output, scene, views, alignment, tracks, check, preview, timing, fps)
    return {
        **summary,
        "views": len(views),
        "tracks": len(tracks),
        "objects": len(scene.nodes),
        "scale_source": alignment.scale_source,
        "validation": check,
    }


def registration_options(cmd, *, direct=False):
    cmd.add_argument(
        "--registration",
        choices=("native", "colmap"),
        default=None if direct else "native",
        help="Use colmap for multi-view depth correction on a fixed-lens RGB clip",
    )
    cmd.add_argument(
        "--baseline", type=float, help="Distance in metres between first two selected views"
    )
    cmd.add_argument("--sensor-dir", type=Path, help="Depth frames named 000000.png or 000000.npy")
    cmd.add_argument(
        "--limit", type=int, default=None if direct else 48, help="Maximum selected views"
    )
    cmd.add_argument("--min-views", type=int, default=None if direct else 3)


def register_cli(commands):
    from .scene_cli import detector_options, scale_options

    cmd = commands.add_parser(
        "video", help="Reconstruct multiple stationary objects from a moving camera"
    )
    cmd.add_argument("video", type=Path)
    cmd.add_argument("-o", "--output", type=Path, required=True)
    cmd.add_argument(
        "--record",
        action="store_true",
        help="Keep a reusable recording with timed RGB and depth observations",
    )
    cmd.add_argument(
        "--fps", type=float, help="Override video timestamps for constant-rate recordings"
    )
    detector_options(cmd)
    cmd.set_defaults(backend="hybrid")
    cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cmd.add_argument("--intrinsics", type=float, nargs=4)
    cmd.add_argument("--up", type=float, nargs=3)
    cmd.add_argument("--camera-height", dest="height", type=float)
    registration_options(cmd)
    scale_options(cmd)
    cmd.add_argument("--depth-model", choices=("indoor", "da3"))
    cmd.add_argument("--depth-scale", type=float, default=0.001)
    cmd.add_argument("--depth-dir", type=Path, help="Local indoor scale model")
    cmd.add_argument("--stride", type=int, default=1)
    cmd.add_argument("--min-motion", type=float, default=0.045)
    cmd.add_argument("--max-gap", type=int, default=4)
    cmd.add_argument(
        "--tracking",
        choices=("auto", "flow", "revisit"),
        default="auto",
        help="Use registered surfaces, also check long revisits, or restrict tracking to flow",
    )
    cmd.add_argument("--resolution", type=int, default=64)
    cmd.add_argument("--batch-size", type=int, default=2)
    cmd.add_argument("--materials", action="store_true")
    cmd.add_argument("--clip-dir", type=Path)
    cmd.add_argument("--cache", type=Path)
    priors = cmd.add_mutually_exclusive_group()
    priors.add_argument("--complete", dest="completion", action="store_true")
    priors.add_argument(
        "--detailed",
        dest="completion",
        action="store_const",
        const="detailed",
        help="Experimental depth-conditioned completion",
    )
    cmd.add_argument("--refine", dest="budget", type=float, default=0.03)
    cmd.add_argument(
        "--tabletop", action="store_true", help="Use a shared support plane for isolated objects"
    )
    cmd.add_argument("--steps", type=int, default=0)
    cmd.add_argument("--preview", choices=("tracks", "physics", "none"), default="tracks")

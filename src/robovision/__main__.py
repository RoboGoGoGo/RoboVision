"""Command line entry point."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import action, kitchen_agent, kitchen_worker, movie, scene_cli, surface, sweep, twin, video
from .box_source import export_box
from .convert import fit, revolve
from .demonstration import export_demonstration
from .depth import DepthFrame
from .discover_parts import discover_source
from .discover_parts import register_cli as register_discovery
from .exports import export_assets, export_scenario
from .graph import export_graph
from .image import isolate
from .mechanism import export_mechanism
from .monocular import depth_model, estimate_depth
from .motion import export_motion
from .parts import prepare_parts
from .recognition import Recognizer, propose
from .reconstruction import from_manifest
from .retrack import retrack
from .scene import Scene
from .search import Matcher
from .segment import Segmenter
from .texture import FINISHES, texture_options
from .validation import validate


def _raw_options(options, names):
    values = {key: options.pop(key) for key in names}
    return {k: v for k, v in values.items() if v is not None and v is not False}


def _convert(command, output, options):
    """Direct inputs use the same recording path as the reusable two-step commands."""
    sources = options.pop("recordings") if command == "asset" else [options.pop("recording")]
    keep = options.pop("keep_recording")
    detector = {
        key: options.pop(key)
        for key in ("device", "backend", "labels", "threshold", "detector_dir", "sam_dir")
    }
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    if command != "demonstration":
        shared = _raw_options(
            options,
            (
                "materials",
                "resolution",
                "depth_scale",
                "depth_model",
                "depth_dir",
                "intrinsics",
                "up",
                "height",
                "anchors",
                "distances",
                "tabletop",
            ),
        )
        photo = _raw_options(options, ("mesh", "scan_all", "depth", "plane_mask", "instances"))
        video_options = _raw_options(
            options, ("registration", "baseline", "sensor_dir", "min_views", "limit")
        )
        for path in sources:
            if not path.is_file() or path.suffix.lower() == ".json":
                if photo or video_options or shared:
                    raise ValueError("Use raw image and video options only with raw inputs")
            elif path.suffix.lower() in extensions:
                if video_options:
                    raise ValueError("Raw video options require video inputs")
            elif photo:
                raise ValueError("Raw photo options require image inputs")
            elif "depth_scale" in shared and "sensor_dir" not in video_options:
                raise ValueError("Use --depth-scale with --sensor-dir for video")
        if len(sources) > 1 and (
            {"depth", "instances", "plane_mask"} & photo.keys()
            or {"anchors", "distances"} & shared.keys()
            or {"sensor_dir", "baseline"} & video_options.keys()
        ):
            raise ValueError("Use one input per depth source, mask or scale reference")
        if detector["backend"] is None:
            detector["backend"] = "maskrcnn" if "instances" in photo else "hybrid"
        detector.update(shared)
        if command == "asset":
            photo["allow_unanchored"] = True
    if output.exists():
        raise ValueError("Use a new output path")
    if keep and (
        len(sources) != 1 or not sources[0].is_file() or keep.resolve() == output.resolve()
    ):
        raise ValueError("--keep-recording requires one raw input and a separate directory")
    with TemporaryDirectory() as folder:
        prepared = []
        for index, path in enumerate(sources):
            if path.is_dir():
                prepared.append(path)
                continue
            if not path.is_file():
                raise ValueError(f"Missing input {path}")
            dest = keep or Path(folder) / str(index)
            if path.suffix.lower() == ".json":
                export_mechanism(path, dest, record=True)
            elif path.suffix.lower() in extensions:
                if command == "demonstration":
                    raise ValueError("Supply video for a demonstration")
                scene_cli.run(path, dest, record=True, **detector, **photo)
            elif command == "demonstration":
                action.record_actions(path, dest, **detector)
            else:
                movie.video_scene(
                    path, dest, preview=None, record=True, **detector, **video_options
                )
            prepared.append(dest)
        if command == "asset":
            return export_assets(prepared, output, **options)
        if command == "scenario":
            return export_scenario(prepared[0], output, **options)
        return export_demonstration(prepared[0], output, **options)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="robovision", description="Build 3D scenes and GGG assets from RGB and RGB-D images."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    twin.register_cli(commands)
    splats = commands.add_parser(
        "gaussian", help="Predict a 3D Gaussian PLY from one photo (research)"
    )
    splats.add_argument("source", type=Path)
    splats.add_argument("--output", "-o", type=Path, required=True)
    splats.add_argument("--checkpoint", type=Path, default=argparse.SUPPRESS)
    splats.add_argument("--focal-px", type=float)
    splats.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    supports = commands.add_parser(
        "scan-support", help="Refit local support surfaces and object boxes from a video survey ZIP"
    )
    supports.add_argument("source", type=Path)
    supports.add_argument("-o", "--output", type=Path, required=True)
    clip = commands.add_parser("gaussian-video", help="Fit a 3D Gaussian scene to a handheld video")
    clip.add_argument(
        "source", type=Path, help="Handheld video or edited survey ZIP for refinement"
    )
    clip.add_argument("--output", "-o", type=Path, required=True)
    clip.add_argument("--model-dir", type=Path, default=Path("build/room-model"))
    scale = clip.add_mutually_exclusive_group()
    scale.add_argument(
        "--distance",
        type=float,
        nargs=5,
        metavar=("U1", "V1", "U2", "V2", "METRES"),
        default=argparse.SUPPRESS,
        help="Known segment on the first selected resized frame",
    )
    scale.add_argument(
        "--anchor",
        type=float,
        nargs=3,
        metavar=("U", "V", "Z"),
        default=argparse.SUPPRESS,
        help="Pixel in first selected resized view and measured axial depth in metres",
    )
    clip.add_argument(
        "--resolution",
        type=int,
        default=argparse.SUPPRESS,
        help="Mesh grid resolution for .zip output (32-320)",
    )
    clip.add_argument("--views", type=int, default=16)
    clip.add_argument("--steps", type=int, default=1200)
    clip.add_argument("--budget", type=int, default=300000)
    box = commands.add_parser(
        "box", help="Rebuild a closed box from a photo, orbit video or recorded track"
    )
    box.add_argument("source", type=Path)
    box.add_argument("--select", help="Track name in a saved recording")
    box.add_argument(
        "--label", default="box", help="Object name to use in the catalog and recordings"
    )
    box.add_argument("--up", type=float, nargs=3, help="World up in the first video camera")
    box.add_argument("--stride", type=int)
    box.add_argument("--limit", type=int, help="Maximum selected video frames, 3 to 16")
    box.add_argument(
        "--min-motion", type=float, help="Keyframe motion as a fraction of image width"
    )
    box.add_argument(
        "--record",
        action="store_true",
        help="Also include full RGB frames, masks and a single-object scene",
    )
    box.add_argument("--mask", type=Path, help="White foreground on black")
    box.add_argument("--intrinsics", nargs=4, type=float, metavar=("FX", "FY", "CX", "CY"))
    scale = box.add_mutually_exclusive_group()
    scale.add_argument(
        "--longest", type=float, help="Longest edge in metres, requires three visible faces"
    )
    scale.add_argument(
        "--size",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Measured dimensions in metres, Z vertical",
    )
    box.add_argument("--mass", type=float, help="Mass in kg")
    box.add_argument("--friction", type=float)
    box.add_argument("--finish", choices=FINISHES, default="paperboard")
    box.add_argument(
        "--preview", action="store_true", help="Include masked photo and reloaded model comparison"
    )
    box.add_argument("-o", "--output", required=True, type=Path)
    sweep.register_cli(commands)
    register_discovery(commands)
    asset = commands.add_parser(
        "asset", help="Export GGG or a catalog from photos, scans or saved recordings"
    )
    asset.add_argument("recordings", nargs="+", type=Path)
    asset.add_argument("--select", help="One track name")
    asset.add_argument(
        "--review",
        dest="reviews",
        type=Path,
        action="append",
        default=[],
        help="Use a Studio name review in a catalog. Repeat for additional scans",
    )
    asset.add_argument("-o", "--output", type=Path, required=True)
    scenario = commands.add_parser(
        "scenario", help="Export placements and task goals from a recording"
    )
    scenario.add_argument("recording", type=Path)
    scenario.add_argument("--steps", type=int, default=0)
    scenario.add_argument("-o", "--output", type=Path, required=True)
    for exporter in (asset, scenario):
        exporter.add_argument(
            "--parts", type=Path, help="Reviewed functional part regions and motion"
        )
    parts = commands.add_parser(
        "parts", help="Prepare a checked parts plan from a scan or recording"
    )
    parts.add_argument("source", type=Path)
    parts.add_argument("--select", help="Object name in a recording")
    parts.add_argument("--reference", help="Reviewed articulated RoboAssets model")
    parts.add_argument("--quarter-turns", type=int, choices=range(4), default=0)
    parts.add_argument(
        "--stroke", type=Path, help="Video calibration JSON in the source object's frame"
    )
    parts.add_argument("--link", help="Joint name for the observed stroke")
    parts.add_argument(
        "--infer-panel",
        dest="infer",
        action="store_true",
        help="Locate a moving rectangular part on a calibrated scan face",
    )
    parts.add_argument(
        "--tray", action="store_true", help="Assume an open tray behind an inferred sliding panel"
    )
    parts.add_argument("--mass-kg", type=float, help="Moving mass for a cut region")
    parts.add_argument("--bounds-m", type=float, nargs=6, help="Lower then upper XYZ in metres")
    parts.add_argument(
        "--void-m",
        type=float,
        nargs=6,
        action="append",
        default=[],
        help="Remove a cavity before cutting. Repeat as needed",
    )
    parts.add_argument("-o", "--output", type=Path, required=True)
    demo = commands.add_parser(
        "demonstration", help="Export a timed visual episode, optionally paired with robot commands"
    )
    demo.add_argument("recording", type=Path)
    demo.add_argument("-o", "--output", required=True, type=Path)
    demo.add_argument("--instruction", required=True)
    demo.add_argument("--controls", type=Path, help="Frame-aligned robot or simulation command log")
    lerobot = commands.add_parser(
        "lerobot", help="Inspect a local LeRobot v3 dataset or export a robot episode"
    )
    lerobot.add_argument("directory", type=Path)
    lerobot.add_argument("--episode", type=int)
    lerobot.add_argument("--camera", help="Full RGB video feature key")
    lerobot.add_argument("--source", choices=("robot", "simulation"))
    lerobot.add_argument("--controller", help="Source controller or command encoding")
    lerobot.add_argument("--instruction", help="Supply a verified instruction for the episode")
    lerobot.add_argument("-o", "--output", type=Path)
    for cmd in (asset, scenario, demo):
        cmd.add_argument("--graph", type=Path, help="Attach graph evidence from the same recording")
        cmd.add_argument(
            "--keep-recording", type=Path, help="Keep intermediate data from one raw input"
        )
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="For raw input")
        scene_cli.detector_options(cmd)
        cmd.set_defaults(backend="hybrid")
    for cmd in (asset, scenario):
        cmd.set_defaults(backend=None)
        scene_cli.photo_options(cmd.add_argument_group("Raw image and camera options"))
        movie.registration_options(cmd.add_argument_group("Raw video options"), direct=True)
        cmd.add_argument(
            "--tabletop", action="store_true", help="Use a visible tabletop as the ground plane"
        )
        cmd.add_argument("--depth-dir", type=Path, help="Local indoor model for raw inputs")
    graph = commands.add_parser("graph", help="Build a time-indexed scene graph from a recording")
    graph.add_argument("recording", type=Path)
    graph.add_argument("-o", "--output", type=Path, required=True)
    graph.add_argument(
        "--link",
        dest="links",
        action="append",
        metavar="OBJECT.PART=TRACK",
        help="Fit a known moving panel from its posed RGB-D mask",
    )
    survey = commands.add_parser("survey", help="Solve marked cameras, planes and landmarks")
    survey.add_argument("source", type=Path, help="Survey measurements JSON")
    survey.add_argument("-o", "--output", required=True, type=Path)
    scene_cli.register(commands)
    kitchen_worker.register(commands)
    kitchen_agent.register(commands)
    world = commands.add_parser("world", help="Fuse a posed RGB-D recording into a persistent map")
    world.add_argument("recording", type=Path)
    world.add_argument("-o", "--output", required=True, type=Path)
    world.add_argument("--voxel", type=float, default=0.004)
    world.add_argument(
        "--anchor",
        type=float,
        nargs=3,
        metavar=("U", "V", "Z"),
        help="Measured axial depth at a first-frame pixel, in metres",
    )
    from . import rgbmap, room_layers, room_mesh

    rgbmap.register(commands)
    room_mesh.register(commands)
    room_layers.register(commands)
    surface.register(commands)
    video.register_cli(commands)
    movie.register_cli(commands)
    action.register_cli(commands)
    retry = commands.add_parser(
        "retrack", help="Reassociate an action recording without running the detector"
    )
    retry.add_argument("recording", type=Path)
    retry.add_argument("-o", "--output", type=Path, required=True)
    retry.add_argument("--stabilize", action="store_true")
    retry.add_argument("--max-gap", type=int, default=4)
    preview = commands.add_parser(
        "preview", help="Render a saved scan or scene from its camera or an overview"
    )
    preview.add_argument("directory", type=Path)
    preview.add_argument("-o", "--output", required=True, type=Path)
    preview.add_argument("--overview", action="store_true")
    preview.add_argument(
        "--proxies", action="store_true", help="Show GGG blocks instead of GLB skins"
    )
    check = commands.add_parser("validate", help="Check placement and optionally simulate a scene")
    check.add_argument("directory", type=Path)
    check.add_argument("--steps", type=int, default=0)
    check.add_argument("--tolerance", type=float, default=0.003)
    mono = commands.add_parser(
        "depth", help="Predict estimated indoor depth in metres from one RGB frame"
    )
    mono.add_argument("image", type=Path)
    mono.add_argument("-o", "--output", required=True, type=Path)
    mono.add_argument("--device", default="cpu")
    mono.add_argument("--model-dir", type=Path)
    mono.add_argument("--depth-model", choices=("indoor", "da3"), default="indoor")
    mono.add_argument("--intrinsics", nargs=4, type=float, metavar=("FX", "FY", "CX", "CY"))
    identify = commands.add_parser(
        "recognize", help="Compare a cutout to catalog and free-text names with CLIP"
    )
    identify.add_argument("image", type=Path)
    identify.add_argument("--mask", type=Path)
    identify.add_argument("--device", default="cpu")
    identify.add_argument("--model-dir", type=Path)
    identify.add_argument("--label", action="append", default=[])
    mechanism = commands.add_parser(
        "mechanism", help="Track a control in video and fit a functional template"
    )
    mechanism.add_argument("manifest", type=Path, help="JSON manifest or a single opening video")
    mechanism.add_argument(
        "--chord-m",
        type=float,
        help="Straight-line distance between control endpoints for a storage video",
    )
    mechanism.add_argument(
        "--crop-xywh", type=int, nargs=4, help="Restrict input video to one camera view"
    )
    mechanism.add_argument(
        "--record",
        action="store_true",
        help="Keep RGB and fitted control coordinates by source frame",
    )
    mechanism.add_argument("--fps", type=float)
    mechanism.add_argument("-o", "--output", required=True, type=Path)
    mechanism.add_argument(
        "--validate", action="store_true", help="Exercise both stops in RoboPhysics"
    )
    motion = commands.add_parser(
        "articulate", help="Propose a GGG mechanism from two scans and an XYZ track"
    )
    motion.add_argument("manifest", type=Path)
    motion.add_argument("-o", "--output", required=True, type=Path)
    fusion = commands.add_parser("fuse", help="Register and fuse masked RGB or RGB-D views")
    fusion.add_argument("manifest", type=Path)
    fusion.add_argument("--output", "-o", type=Path, required=True)
    fusion.add_argument("--device", default="cpu")
    fusion.add_argument(
        "--estimate-scale",
        action="store_true",
        help="Estimate RGB scale from first-frame indoor depth",
    )
    fusion.add_argument("--depth-model", choices=("indoor", "da3"))
    fusion.add_argument("--depth-dir", type=Path, help="Local model for estimating RGB scale")
    fusion.add_argument("--materials", action="store_true")
    fusion.add_argument("--clip-dir", type=Path)
    texture_options(fusion)
    priors = fusion.add_mutually_exclusive_group()
    priors.add_argument(
        "--detailed",
        dest="complete",
        action="store_const",
        const="detailed",
        help="Experimental depth-conditioned completion",
    )
    priors.add_argument(
        "--complete",
        action="store_true",
        help="Apply the learned shape prior to uncertain occupancy",
    )
    scan = commands.add_parser(
        "reconstruct", help="Carve a surface and GGG proxy from calibrated masks"
    )
    texture_options(scan)
    scan.add_argument("manifest", type=Path)
    scan.add_argument("-o", "--output", required=True, type=Path)
    segment = commands.add_parser("segment", help="Extract instance masks and transparent cutouts")
    segment.add_argument("image", type=Path)
    segment.add_argument("-o", "--output", type=Path, required=True)
    scene_cli.detector_options(segment)
    segment.add_argument(
        "--propose", action="store_true", help="Export supported high-confidence category proposals"
    )
    segment.add_argument("--device", default="cpu")
    rank = commands.add_parser("rank", help="Show candidate designs")
    rank.add_argument("--track", help="Rank one object from a RoboVision recording directory")
    export = commands.add_parser("fit", help="Write a reference recipe")
    lathe = commands.add_parser("revolve", help="Write a new body from a side view")
    for cmd in (rank, export, lathe):
        cmd.add_argument("image", type=Path)
        cmd.add_argument("--mask", type=Path, help="White object on black")
    for cmd in (rank, export):
        cmd.add_argument(
            "--view",
            action="append",
            type=Path,
            default=[],
            help="Another view of this object (repeatable)",
        )
        cmd.add_argument(
            "--view-mask",
            action="append",
            type=Path,
            default=[],
            help="Supply one mask for each additional view, in order",
        )
        cmd.add_argument("--encoder", choices=("shape", "mobilenet"), default="shape")
        cmd.add_argument("--device", default="cpu")
        cmd.add_argument("--index", type=Path, help="Local full-catalog .npz index")
        cmd.add_argument("--clip-dir", type=Path, help="Local CLIP model used to build --index")
        cmd.add_argument("--family", help="Exact RoboAssets family")
        cmd.add_argument("--motion", choices=("free", "articulated", "fixed"))
        cmd.add_argument(
            "--size-m", type=float, nargs=3, help="Observed edge lengths in metres for ranking only"
        )
        cmd.add_argument("--query", default="")
        cmd.add_argument("--interaction")
        cmd.add_argument("--effect")
        cmd.add_argument("--fidelity", choices=["L0", "L1", "L2", "L3"])
        cmd.add_argument("--limit", type=int, default=5)
    for cmd in (export, lathe):
        cmd.add_argument("--output", "-o", type=Path, required=True)
        cmd.add_argument(
            "--height", type=float, required=cmd is lathe, help="World Z extent in metres"
        )
        cmd.add_argument(
            "--color", default="sample" if cmd is lathe else None, help="#RRGGBB or sample"
        )
    export.add_argument(
        "--robust", action="store_true", default=None, help="Filter depth and vertical outliers"
    )
    export.add_argument("--depth", type=Path, help="Aligned axial depth (.npy or 16-bit .png)")
    export.add_argument("--intrinsics", nargs=4, type=float, metavar=("FX", "FY", "CX", "CY"))
    export.add_argument(
        "--up", nargs=3, type=float, help="World up in camera coordinates (right, down, forward)"
    )
    export.add_argument("--depth-scale", type=float, help="Metres per depth unit, default 1")
    export.add_argument(
        "--camera-height", type=float, help="Camera height in metres above the supporting plane"
    )
    select = export.add_mutually_exclusive_group(required=True)
    select.add_argument("--auto", action="store_true", help="Decline weak or ambiguous matches")
    select.add_argument("--reference")
    select.add_argument(
        "--accept-best", action="store_true", help="Use the highest similarity without review"
    )
    lathe.add_argument("--mass", required=True, type=float, help="Mass in kg")
    lathe.add_argument(
        "--wall", type=float, help="Make an open vessel with this wall and base thickness in metres"
    )
    options = vars(parser.parse_args(argv))
    command = options.pop("command")
    output = options.pop("output", None)
    try:
        if command == "survey":
            from .survey import export

            print(json.dumps(export(output=output, **options), indent=2))
            return
        if command == "scan-support":
            from .scan_support import refit

            print(json.dumps(refit(output=output, **options), indent=2))
            return
        if command == "gaussian-video":
            from .gaussian_video import reconstruct as fit_video

            print(json.dumps(fit_video(output=output, **options), indent=2))
            return
        if command == "gaussian":
            from .gaussian import reconstruct as predict_gaussians

            print(json.dumps(predict_gaussians(output=output, **options), indent=2))
            return
        if command in ("asset", "scenario", "demonstration"):
            print(json.dumps(_convert(command, output, options), indent=2))
            return
        if command == "discover":
            print(json.dumps(discover_source(output=output, **options), indent=2))
            return
        if command == "parts":
            print(json.dumps(prepare_parts(output=output, **options), indent=2))
            return
        if command == "object":
            print(json.dumps(sweep.run(output=output, **options), indent=2))
            return
        if command == "lerobot":
            from .lerobot import convert_lerobot

            print(json.dumps(convert_lerobot(output=output, **options), indent=2))
            return
        if command == "graph":
            print(json.dumps(export_graph(output=output, **options), indent=2))
            return
        if command == "retrack":
            print(json.dumps(retrack(output=output, **options), indent=2))
            return
        if command == "record":
            print(json.dumps(action.record_actions(output=output, **options), indent=2))
            return
        if command == "video":
            if options["preview"] == "none":
                options["preview"] = None
            print(json.dumps(movie.video_scene(output=output, **options), indent=2))
            return
        if command == "keyframes":
            print(json.dumps(video.extract(output=output, **options), indent=2))
            return
        if command == "preview":
            from .preview import render, render_scan

            if output.exists() or output.suffix.lower() not in {".png", ".webp"}:
                raise ValueError("Use a new .png or .webp path")
            directory = options.pop("directory")
            if (directory / "scan.json").is_file():
                image = render_scan(directory, **options)
            else:
                image = render(Scene.load(directory), **options)
            image.save(output, quality=92)
            return
        if command in ("room-tracks", "room-split"):
            run = room_layers.track_room if command == "room-tracks" else room_layers.split
            print(json.dumps(run(output=output, **options), indent=2))
            return
        if command == "room-mesh":
            print(json.dumps(room_mesh.export(output=output, **options), indent=2))
            return
        if command == "room":
            print(json.dumps(rgbmap.run(output=output, **options), indent=2))
            return
        if command == "world":
            from .world import reconstruct

            print(json.dumps(reconstruct(output=output, **options), indent=2))
            return
        if command == "surface":
            surface.run(output=output, **options)
            return
        if command == "kitchen-review":
            kitchen_agent.run(output=output, **options)
            return
        if command == "kitchen":
            kitchen_worker.run(output=output, **options)
            return
        if command == "scene":
            print(json.dumps(scene_cli.run(output=output, **options), indent=2))
            return
        if command == "validate":
            report = validate(Scene.load(options.pop("directory")), **options)
            print(json.dumps(report, indent=2))
            if not report["ok"]:
                raise SystemExit(1)
            return
        if command == "depth":
            if output.suffix != ".npy" or output.exists():
                raise ValueError("Provide a new .npy path")
            frame = options.pop("image")
            name = options.pop("depth_model")
            k = options.pop("intrinsics")
            if k is not None and name != "da3":
                raise ValueError(
                    "Focal calibration for the depth command requires --depth-model da3"
                )
            depth = estimate_depth(depth_model(name, **options), frame, k)
            with output.open("xb") as stream:
                np.save(stream, depth, allow_pickle=False)
            print(
                json.dumps(
                    {
                        "source": "monocular_" + name,
                        "shape": depth.shape,
                        "median_m": float(np.median(depth)),
                    }
                )
            )
            return
        if command == "recognize":
            detector = Recognizer(
                model_dir=options.pop("model_dir"),
                device=options.pop("device"),
                extra_labels=options.pop("label"),
            )
            hits = detector.rank(**options)
            print(
                json.dumps({"proposal": propose(hits), "hits": [asdict(h) for h in hits]}, indent=2)
            )
            return
        if command == "mechanism":
            report = export_mechanism(directory=output, **options)
            print(
                json.dumps(
                    {
                        k: report[k]
                        for k in ("link", "observed", "rms_m", "distinct_poses", "validation")
                    },
                    indent=2,
                )
            )
            return
        if command == "articulate":
            print(json.dumps(export_motion(options["manifest"], output), indent=2))
            return
        if command == "fuse":
            from .fusion import fuse_manifest

            if output.exists():
                raise ValueError("Use a new output directory")
            scan = fuse_manifest(
                options["manifest"],
                device=options["device"],
                completion=options["complete"],
                materials=options["materials"],
                clip_dir=options["clip_dir"],
                estimate_scale=options["estimate_scale"],
                depth_dir=options["depth_dir"],
                depth_model=options["depth_model"],
            )
            print(
                json.dumps(
                    scan.save(output, texture=options["texture"], compact=options["compact"]),
                    indent=2,
                )
            )
            return
        if command == "twin":
            print(json.dumps(twin.export_twin(output=output, **options), indent=2))
            return
        if command == "box":
            print(json.dumps(export_box(output=output, **options), indent=2))
            return
        if command == "reconstruct":
            print(
                json.dumps(
                    from_manifest(options["manifest"]).save(
                        output, texture=options["texture"], compact=options["compact"]
                    ),
                    indent=2,
                )
            )
            return
        if command == "segment":
            model = Segmenter(
                options.pop("backend"),
                **{k: options.pop(k) for k in ("device", "labels", "detector_dir", "sam_dir")},
            )
            print(json.dumps(model.save(output=output, **options), indent=2))
            return
        if output is not None and output.resolve() in {
            p.resolve()
            for p in [
                options["image"],
                options["mask"],
                options.get("depth"),
                options.get("index"),
                *options.get("view", []),
                *options.get("view_mask", []),
            ]
            if p
        }:
            raise ValueError("Choose an output different from your inputs")
        if command == "revolve":
            result = revolve(**options)
        else:
            if command == "fit":
                calibration = {
                    k: options.pop(k)
                    for k in ("intrinsics", "up", "depth_scale", "camera_height", "robust")
                }
                if options["depth"] is not None:
                    if calibration["intrinsics"] is None:
                        raise ValueError("--depth requires --intrinsics FX FY CX CY")
                    if options["height"] is not None:
                        raise ValueError("Choose --height or --depth")
                    calibration["scale"] = calibration.pop("depth_scale")
                    options["depth"] = DepthFrame.read(
                        options["depth"], **{k: v for k, v in calibration.items() if v is not None}
                    )
                elif any(v is not None for v in calibration.values()):
                    raise ValueError("Depth calibration requires --depth")
            views = options.pop("view")
            masks = options.pop("view_mask")
            if masks and len(masks) != len(views):
                raise ValueError("Provide one --view-mask per --view or omit all additional masks")
            options["views"] = (
                [isolate(v, m) for v, m in zip(views, masks, strict=True)] if masks else views
            )
            matcher = Matcher(
                options.pop("encoder"),
                device=options.pop("device"),
                index=options.pop("index"),
                clip_dir=options.pop("clip_dir"),
            )
            if command == "rank":
                track = options.pop("track")
                if track is not None:
                    if options.pop("mask") or options.pop("views"):
                        raise ValueError("A recording track includes its own views and masks")
                    hits = matcher.rank_track(options.pop("image"), track, **options)
                else:
                    hits = matcher.rank(**options)
                rows = []
                for hit in hits:
                    row = asdict(hit)
                    if matcher.catalog:
                        meta = matcher.metadata[hit.name]
                        row.update({k: meta[k] for k in ("design", "family", "motion", "size_m")})
                    rows.append(row)
                print(json.dumps(rows, indent=2))
                return
            options.pop("auto")
            result = fit(matcher=matcher, **options)
        asset = result.asset
        result.save(output)
        print(
            json.dumps(
                {
                    "method": result.method,
                    "foreground": result.foreground,
                    "parameters": result.parameters,
                    "measurement": asdict(result.measurement) if result.measurement else None,
                    "dimensions_m": np.ptp(asset.bounds, axis=0).tolist(),
                    "fidelity": asset.fidelity,
                    "bytes": len(result.ggg),
                    "matches": [asdict(h) for h in result.matches],
                },
                indent=2,
            )
        )
    except (ValueError, KeyError, OSError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

"""Photo-to-scene command and reusable mask-directory reader."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .capture import capture
from .depth import DepthFrame
from .image import _read
from .materials import MaterialEstimator
from .monocular import depth_model as load_depth
from .recognition import Recognizer
from .recording import Writer, entities_for, publish, world_from_first
from .segment import Instance, Segmenter
from .validation import refine, validate


def detector_options(cmd):
    cmd.add_argument(
        "--backend",
        choices=["maskrcnn", "components", "grounded", "hybrid", "consensus"],
        default="maskrcnn",
    )
    cmd.add_argument(
        "--threshold",
        type=float,
        help="0.30 for grounded or hybrid, 0.65 for Mask R-CNN. Consensus uses a final agreement score (default 0)",
    )
    cmd.add_argument(
        "--label", dest="labels", action="append", help="Repeat to replace the grounded vocabulary"
    )
    cmd.add_argument("--detector-dir", type=Path)
    cmd.add_argument("--sam-dir", type=Path)


def scale_options(cmd):
    cmd.add_argument(
        "--anchor",
        dest="anchors",
        action="append",
        type=float,
        nargs=3,
        metavar=("U", "V", "Z"),
        help="Measured axial depth in metres at a pixel, repeatable",
    )
    cmd.add_argument(
        "--distance",
        dest="distances",
        action="append",
        type=float,
        nargs=5,
        metavar=("U1", "V1", "U2", "V2", "METRES"),
        help="Known 3D distance between two visible pixels in the first image, repeatable",
    )


def photo_options(cmd):
    cmd.add_argument("--instances", type=Path, help="Reviewed instances.json file")
    cmd.add_argument("--materials", action="store_true")
    cmd.add_argument(
        "--depth-model",
        choices=("indoor", "da3"),
        help="Monocular estimator for RGB (default indoor)",
    )
    cmd.add_argument("--depth", type=Path, help="Aligned sensor depth .npy or 16-bit PNG")
    cmd.add_argument("--depth-scale", type=float, help="Metres per sensor unit")
    cmd.add_argument("--intrinsics", nargs=4, type=float, metavar=("FX", "FY", "CX", "CY"))
    cmd.add_argument("--up", nargs=3, type=float)
    cmd.add_argument(
        "--camera-height", dest="height", type=float, help="Above the support plane, metres"
    )
    cmd.add_argument("--plane-mask", type=Path)
    scale_options(cmd)
    cmd.add_argument(
        "--mesh",
        action="store_true",
        help="Reconstruct unknown objects as textured meshes with GGG contact shapes",
    )
    cmd.add_argument(
        "--scan-all",
        action="store_true",
        help="Fit textured meshes even for recognized labels. Explicit reference overrides still win",
    )
    cmd.add_argument(
        "--resolution", type=int, help="Mesh voxels along the longest axis, 16–160 (default 48)"
    )


def register(commands):
    cmd = commands.add_parser("scene", help="Build a Z-up scene with reusable GGG objects")
    cmd.add_argument("image", type=Path)
    cmd.add_argument(
        "--record", action="store_true", help="Keep the source photo and aligned masks for reuse"
    )
    cmd.add_argument("--output", "-o", type=Path, required=True)
    photo_options(cmd)
    detector_options(cmd)
    cmd.set_defaults(backend=None)
    cmd.add_argument(
        "--kitchen",
        action="store_true",
        help="Fit kitchen fixtures and reusable assets, retaining photo and masks",
    )
    cmd.add_argument("--index", type=Path, help="RoboAssets catalog index for kitchen matching")
    cmd.add_argument(
        "--allow-unanchored",
        action="store_true",
        help="Retain individual assets if support fitting fails. No scene physics without a ground frame",
    )
    cmd.add_argument(
        "--tabletop",
        action="store_true",
        help="Keep objects resting on a table, use its top as Z=0",
    )
    cmd.add_argument(
        "--refine", dest="budget", type=float, help="Maximum scene repair translation in metres"
    )
    cmd.add_argument(
        "--joint",
        action="store_true",
        help="Also try simultaneous horizontal repairs with --refine",
    )
    cmd.add_argument(
        "--snap",
        type=float,
        help="Vertical support tolerance in metres (0.22 for kitchens, otherwise 0.03)",
    )
    cmd.add_argument("--clip", action="store_true", help="Try CLIP for unmatched labels")
    cmd.add_argument("--clip-dir", type=Path)
    cmd.add_argument("--depth-dir", type=Path)
    cmd.add_argument("--device", default="cpu")
    cmd.add_argument("--steps", type=int, default=0, help="Optional physics probe")


def read_instances(manifest):
    path = Path(manifest)
    rows = json.loads(path.read_text(encoding="utf-8"))
    result = []
    for row in rows:
        mask = np.asarray(_read(path.parent / row["mask"]).convert("L")) >= 128
        result.append(
            Instance(
                row["label"],
                float(row.get("score", 1)),
                mask,
                row.get("reference"),
                row.get("role"),
            )
        )
    return result


def run(
    image,
    output,
    *,
    instances=None,
    backend=None,
    kitchen=False,
    index=None,
    threshold=None,
    labels=None,
    detector_dir=None,
    sam_dir=None,
    depth=None,
    depth_scale=None,
    plane_mask=None,
    clip=False,
    clip_dir=None,
    materials=False,
    record=False,
    depth_dir=None,
    depth_model=None,
    device="cpu",
    steps=0,
    budget=None,
    joint=False,
    **options,
):
    if index and not kitchen:
        raise ValueError("Use --index with --kitchen")
    check_fixtures = False
    if kitchen:
        from .kitchen import LABELS, recover_fixtures
        from .search import Matcher

        if clip or (clip_dir and not index):
            raise ValueError("For kitchen CLIP matching, supply --index and --clip-dir")
        if any(options.get(k) for k in ("mesh", "scan_all", "tabletop", "allow_unanchored")):
            raise ValueError("Kitchen assembly requires a ground frame and native geometry")
        if index:
            options["matcher"] = Matcher(
                index=index, clip_dir=clip_dir, device=device if clip_dir else "cpu"
            )
        options["kitchen"] = record = True
        if instances is None:
            backend = backend or "hybrid"
            if backend in ("hybrid", "grounded"):
                check_fixtures = labels is None
                labels = labels or LABELS
    backend = backend or "maskrcnn"
    if options.get("scan_all"):
        options["mesh"] = True
        if clip or (clip_dir and not materials):
            raise ValueError("Choose --scan-all or CLIP template recognition")
    if materials and not options.get("mesh"):
        raise ValueError("Use --materials with --mesh")
    if options.get("resolution") is None:
        options.pop("resolution", None)
    elif not options.get("mesh"):
        raise ValueError("Use --resolution with --mesh")
    if joint and budget is None:
        raise ValueError("Specify --refine in metres when using --joint")
    if output.exists():
        raise ValueError("Use a new scene directory")
    if (
        sum(
            (
                options.get("anchors") is not None,
                options.get("distances") is not None,
                depth is not None or options.get("height") is not None,
            )
        )
        > 1
    ):
        raise ValueError("Choose --anchor, --distance, --depth or --camera-height for metric scale")
    if depth is not None and (depth_dir is not None or depth_model is not None):
        raise ValueError("Choose sensor depth or a monocular model")
    if depth_scale is not None and (depth is None or not 0 < depth_scale < np.inf):
        raise ValueError("Specify positive --depth-scale with --depth")
    if depth is not None:
        array = DepthFrame.read(depth, None).depth
        depth = array.astype(float) * (1.0 if depth_scale is None else depth_scale)
    if plane_mask is not None:
        plane_mask = np.asarray(_read(plane_mask).convert("L")) >= 128
    image = _read(image)
    if instances is not None:
        if backend != "maskrcnn" or any(
            x is not None for x in (threshold, labels, detector_dir, sam_dir)
        ):
            raise ValueError("Use either supplied instances or detector options")
        objects = read_instances(instances)
    else:
        detector = Segmenter(
            backend,
            labels=labels,
            detector_dir=detector_dir,
            sam_dir=sam_dir,
            device="cpu" if backend == "components" else device,
        )
        objects = detector(image, threshold=threshold)
        if check_fixtures:
            from .room_fit import detect_structure, merge_structure

            objects = recover_fixtures(detector.model, image, objects, threshold)
            objects = merge_structure(objects, detect_structure(detector.model, image))
        del detector
    scene = capture(
        image,
        instances=objects,
        depth=depth,
        plane_mask=plane_mask,
        predictor=load_depth(depth_model, device=device, model_dir=depth_dir)
        if depth is None
        else None,
        recognizer=Recognizer(device=device, model_dir=clip_dir)
        if not kitchen and (clip or (clip_dir and not materials))
        else None,
        material_estimator=MaterialEstimator(device=device, model_dir=clip_dir)
        if materials
        else None,
        device=device,
        **options,
    )
    if budget is not None:
        scene = refine(scene, limit=budget, joint=joint)
    report = validate(scene, steps=steps)
    return save_result(output, scene, report, image, objects, record=record, depth=depth)


def save_result(
    output, scene, report, image, objects, *, record, depth=None, started=None, projection=False
):
    """Publish the same editable scene, validation and evidence from either entry point."""
    with publish(output) as root:
        manifest = scene._write(root)
        if scene.evidence.get("placement") == "kitchen":
            from .kitchen import write_previews

            write_previews(root, scene)
            if projection:
                from .preview import render

                render(scene).save(root / "projection.png")
        (root / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if record:
            writer = Writer(root, "photo")
            row = writer.frame(
                0,
                np.asarray(image.convert("RGB")),
                depth=depth,
                pose=world_from_first(scene.camera),
            )
            tracks = []
            for i, item in enumerate(objects):
                key = f"object_{i:03d}"
                writer.observe(row, key, item)
                tracks.append((key, item.label))
            writer.finish(
                entities=entities_for(scene, tracks),
                calibration={"intrinsics": scene.camera.intrinsics},
            )
        if started is not None:
            (root / "timing.json").write_text(
                json.dumps({"seconds": perf_counter() - started}) + "\n"
            )
    return {
        "objects": len(scene.nodes),
        "meshes": sum(node.visual is not None for node in scene.nodes),
        "relations": manifest["relations"],
        "evidence": scene.evidence,
        "validation": report,
    }

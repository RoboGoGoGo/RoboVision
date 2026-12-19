"""Map observations to a native, editable geometry and keep the selection evidence."""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import roboassets as ra
from PIL import Image

from .bottle import FAMILIES, rank_products
from .box_source import _track_frames, export_box
from .box_views import _camera_poses
from .camera import estimate_intrinsics
from .image import Subject, _read
from .preview import save_pair
from .product_detection import VIDEO, locate
from .product_orbit import Orbit
from .product_pose import photo_pose, registered_pose
from .product_video import product_views
from .reconstruction import SurfaceError, View
from .recording import Recording, _digest, encode, publish
from .registration import Frame
from .round_contact import fit_contact
from .scene import Node
from .twin_assets import (
    catalog_asset,
    package_choices,
    package_frame,
    paint,
    proxy_moments,
    recolor,
    solid_asset,
)
from .twin_geometry import Shape, Track, blocks, box, cylinder
from .twin_skin import glb, measure, skin


def register_cli(commands):
    parser = commands.add_parser("twin", help="Fit a clean library model or measured solids")
    parser.add_argument(
        "sources", type=Path, nargs="+", help="Photos, one video, a box scan or a recording"
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--mask", type=Path, nargs="+", help="One mask per photo or the first video frame"
    )
    parser.add_argument(
        "--find", help="Find one product by description using Grounding DINO and SAM"
    )
    parser.add_argument(
        "--at",
        type=int,
        nargs=2,
        metavar=("X", "Y"),
        help="Point inside the product in the photo or first video frame",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--detector-dir", type=Path, help="Local Grounding DINO model")
    parser.add_argument("--sam-dir", type=Path, help="Local SlimSAM model")
    parser.add_argument(
        "--orbit", action="store_true", help="Fit one fixed round product using camera motion"
    )
    parser.add_argument("--pose-dir", type=Path, help="Local DA3 Base model for --orbit")
    parser.add_argument("--intrinsics", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"))
    parser.add_argument("--select", help="Name of the stationary track in a recording")
    parser.add_argument(
        "--label", help="Object label, independent of the design used for its shape"
    )
    parser.add_argument("--family", choices=(*FAMILIES, "pantry_boxes"))
    parser.add_argument("--reference", help="Require this RoboAssets design to fit the evidence")
    parser.add_argument("--method", choices=("auto", "library", "blocks"), default="auto")
    parser.add_argument("--palette", choices=("auto", "observed", "library"), default="auto")
    parser.add_argument("--mark", help="Print this text on a package or label")
    parser.add_argument("--height", type=float, help="Measured product height in metres")
    parser.add_argument("--diameter", type=float, help="Measured product diameter in metres")
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--longest", type=float, help="Fit a box with this longest edge in metres")
    scale.add_argument("--size", nargs=3, type=float, help="Fit a box with measured XYZ in metres")
    parser.add_argument("--mass", type=float, help="Mass in kg")
    parser.add_argument("--friction", type=float, help="Contact coefficient")
    parser.add_argument("--limit", type=int, default=8, help="Maximum number of blocks (1 to 16)")
    parser.add_argument(
        "--preview", action="store_true", help="Include a masked input and fitted view"
    )


@dataclass(frozen=True)
class _Result:
    asset: ra.Asset
    reference: str | None
    shape: Shape
    metrics: dict
    candidates: list
    selection: str


class Review(ValueError):
    """Evidence can support a review list without supporting a simulator asset."""

    def __init__(self, reason, candidates=()):
        super().__init__(reason)
        self.candidates = list(candidates)


def _inputs(paths, masks, intrinsics):
    if masks and len(masks) != len(paths):
        raise ValueError("Use one mask per image or a single first-frame mask for video")
    if len(paths) == 1 and paths[0].suffix.lower() in VIDEO:
        if not masks:
            raise ValueError("Supply the first video frame's foreground mask")
        return product_views(paths[0], masks[0], intrinsics)
    if len(paths) > 32:
        raise ValueError("Supply at most 32 photos")
    if intrinsics is not None:
        intrinsics = np.asarray(intrinsics)
        if intrinsics.shape not in ((4,), (len(paths), 4)):
            raise ValueError("Use one calibration or one per photo")
    frames = []
    for i, path in enumerate(paths):
        rgb = _read(path)
        source = View.capture(rgb, "front", mask=masks[i] if masks else None)
        k = (
            estimate_intrinsics(rgb)[0]
            if intrinsics is None
            else (intrinsics if intrinsics.ndim == 1 else intrinsics[i])
        )
        frames.append(Frame(source.rgb, k, source.mask))
    return tuple(frames), tuple(range(len(frames))), None


def _rank(frames, family, label, reference, height, diameter):
    photos = [Subject(f.rgb, f.mask, "mask") for f in frames]
    choices = rank_products(
        photos, family=family, diameter=diameter, height=height, label=label, limit=256
    )
    if reference:
        match = next((c for c in choices if c["reference"] == reference), None)
        if match is None:
            raise ValueError("Reference is outside the selected round product families")
        return match, [match] + [c for c in choices if c != match][:4]
    return choices[0], choices[:8]


def _dimensions(name, height, diameter):
    native = np.ptp(ra.load(name).bounds, axis=0)
    size = native.copy()
    origin = "catalog"
    if height is not None:
        size *= height / native[2]
        origin = "supplied_height"
    if diameter is not None:
        if height is None:
            size *= diameter / native[0]
        size[:2] = diameter
        origin = "supplied_dimensions" if height is not None else "supplied_diameter"
    return size, origin


def _aspect_ratios(frames):
    # Duplicate frames or a series at the same elevation are poor evidence
    # for separating visually similar products of different aspect ratios.
    ratios = []
    for f in frames:
        v, u = np.nonzero(f.mask)
        a, b = np.linalg.eigvalsh(np.cov(np.stack([v, u])))
        ratios.append(np.sqrt(max(a, 0) / b))
    return ratios


def _substitute(frames, choices, height, diameter):
    """Compare a shortlist from different viewpoints when the colors or identity are ambiguous."""
    ratios = _aspect_ratios(frames)
    if len(frames) < 3 or np.ptp(ratios) < 0.075:
        return None
    # Include the most side-on and most top-down view, even in long videos.
    selected = np.argsort(ratios)[np.linspace(0, len(frames) - 1, min(5, len(frames)), dtype=int)]
    viable = []
    for match in choices:
        if match["profile_iou"] < 0.88 or (match["dimension_error"] or 0) > 0.36:
            continue
        name = match["reference"]
        size, _ = _dimensions(name, height, diameter)
        model = catalog_asset(name, size)
        ious = [photo_pose(model, frames[i])[0] for i in selected]
        match["projection_views"] = selected.tolist()
        match["projection_iou"] = ious
        if min(ious) >= 0.86 and np.median(ious) >= 0.92:
            viable.append(match)
    return max(
        viable,
        default=None,
        key=lambda m: (
            np.mean(m["projection_iou"]) + 0.5 * min(m["projection_iou"]) + 0.25 * m["score"]
        ),
    )


def _accepted(metrics, name, family, selection):
    threshold, floor = (0.92, 0.86) if selection == "shape_substitute" else (0.90, 0.80)
    if not family and any(e.name == name for e in ra.search(family="tins", motion="free")):
        # Open tumblers can have the same side profile as closed cans.
        threshold, floor = 0.95, 0.90
    return metrics["mask_iou"] >= threshold and min(metrics["per_view_iou"]) >= floor


def _joint(orbit, choices, selection, family, height, diameter, options):
    substitute = selection == "shape_substitute"
    if substitute and np.ptp(_aspect_ratios(orbit.track.frames)) < 0.075:
        raise Review("Ambiguous shape. Include broadside and higher views", choices)
    viable = []
    for match in choices if substitute else choices[:1]:
        if (match["dimension_error"] or 0) > 0.36 or (substitute and match["profile_iou"] < 0.88):
            continue
        name = match["reference"]
        size, origin = _dimensions(name, height, diameter)
        try:
            asset = catalog_asset(name, size, **options)
            model, shape, track, metrics = orbit.fit(asset, origin, adapt=substitute)
        except ValueError as error:
            match["rejection"] = str(error)
            continue
        ious = metrics["per_view_iou"]
        match["projection_views"] = list(range(len(ious)))
        match["projection_iou"] = ious
        if "profile_fit" in metrics["orbit"]:
            match["profile_fit"] = metrics["orbit"]["profile_fit"]["method"]
        if _accepted(metrics, name, family, selection):
            score = metrics["mask_iou"] + 0.25 * min(ious) + 0.25 * match["score"]
            result = _Result(model, name, shape, metrics, choices, selection)
            viable.append((score, result, track))
    if not viable:
        raise Review("No single design fits the camera motion and foregrounds", choices)
    _, result, track = max(viable, key=lambda row: row[0])
    return result, track


def _photos(frames, indices, *, label, family, reference, height, diameter, options, orbit=None):
    match, choices = _rank(frames, family, label, reference, height, diameter)
    selection = "requested" if reference else "appearance"
    if not reference and (
        match["score"] - choices[1]["score"] < 0.02
        or match["score"] < 0.85
        or match["profile_iou"] < 0.90
        or match["color_agreement"] < 0.56
    ):
        selection = "shape_substitute"
    if orbit is not None:
        return _joint(orbit, choices, selection, family, height, diameter, options)
    if selection == "shape_substitute":
        match = _substitute(frames, choices, height, diameter)
        if not match:
            raise Review(
                "Ambiguous product. Add views, measurements or a reviewed reference", choices
            )
    if (match["dimension_error"] or 0) > 0.36:
        raise Review("The reference and supplied size disagree", choices)
    name = match["reference"]
    size, origin = _dimensions(name, height, diameter)
    model = catalog_asset(name, size, **options)
    poses = np.stack([photo_pose(model, f)[1] for f in frames])
    # These are independently fitted views. A rotationally symmetric
    # profile cannot recover camera motion around the product.
    track = Track("", "product", label or "product", frames, indices, np.linalg.inv(poses), origin)
    metrics = measure(model, np.eye(4), track)
    if not _accepted(metrics, name, family, selection):
        raise Review("The projected reference does not agree with the input masks", choices)
    return _Result(model, name, Shape("round", size, np.eye(4)), metrics, choices, selection), track


def _saved_box(path):
    node = Node.from_scan(path)
    report = node.evidence["scan"]
    fusion = report.get("fusion", {})
    if "box" not in fusion:
        raise ValueError("Use a box scan or the original masked recording to verify the fit")
    frames = ()
    name = "box"
    pose = np.asarray(fusion["first_camera_from_asset"])
    world = np.linalg.inv(np.asarray(fusion["camera_from_first"]))
    recording = ""
    sweep = fusion.get("sweep")
    indices = (
        tuple(sweep["video_frames"][i] for i in sweep["retained"])
        if sweep and "video_frames" in sweep
        else tuple(range(report["views"]))
    )
    if (path / "recording.json").is_file():
        take = Recording.load(path)
        (name,) = take.data["entities"]
        if take.data["entities"][name]["asset_sha256"] != _digest(node.record):
            raise ValueError("Box recording belongs to a different physical asset")
        rows, frames = _track_frames(take, name)
        poses = _camera_poses([r.get("world_from_camera") for r in rows], len(rows))
        if len(poses) != len(world) or not np.allclose(poses, poses[0] @ world, atol=1e-6):
            raise ValueError("Recording camera poses disagree with the scan")
        pose = poses[0] @ pose
        world = poses
        indices = tuple(r["frame"] for r in rows)
        recording = take.id
    track = Track(
        recording,
        name,
        node.label,
        tuple(frames),
        indices,
        world,
        fusion["scale_source"],
    )
    return track, Shape("box", np.asarray(report["size_m"]), pose), node


def _color(track):
    pixels = [f.rgb[f.mask] for f in track.frames]
    return tuple(np.median([np.median(row, axis=0) for row in pixels], axis=0))


def _quality(metrics, minimum, size):
    depth = metrics.get("median_depth_error_m")
    return (
        metrics["mask_iou"] >= minimum
        and np.percentile(metrics["per_view_iou"], 20) >= minimum - 0.14
        and metrics["visible_fraction"] >= 0.6
        and (depth is None or depth <= max(0.006, max(size) * 0.055))
    )


def _package(track, shape, *, label, reference, method, options, saved=None):
    rgb = _color(track) if track.frames else saved.evidence["scan"]["base_color_srgb"]
    orient = package_frame(shape, track.cameras[0])
    choices = package_choices(orient.size, label, reference)
    name = None
    if method != "blocks" and choices and choices[0]["compatible"]:
        name = choices[0]["reference"]
    if (method == "library" or reference) and not name:
        raise Review("No compatible package dimensions", choices)
    model = (
        catalog_asset(name, orient.size, **options) if name else solid_asset(orient, rgb, **options)
    )
    if track.frames:
        metrics = measure(model, orient.world_from_asset, track)
        if not _quality(metrics, 0.88, orient.size):
            raise Review("Insufficient package geometry agreement", choices)
    else:
        metrics = {"source_box_iou": saved.evidence["scan"]["fusion"]["box"]["mask_iou"]}
    return _Result(
        model,
        name,
        orient,
        metrics,
        choices,
        "requested" if reference else "dimensions" if name else "box_fit",
    )


def _round_track(track, *, family, label, reference, method, options):
    initial = cylinder(track)
    dims = initial.size
    plain = solid_asset(initial, _color(track), **options)
    cylinder_fit = measure(plain, initial.world_from_asset, track)
    if family is None and _quality(cylinder_fit, 0.92, dims):
        family = "tins"
    match, choices = _rank(
        track.frames,
        family,
        label,
        reference,
        dims[2],
        dims[0],
    )
    name = match["reference"]
    if reference or (match["profile_iou"] >= 0.85 and method != "blocks"):
        original = ra.load(name)
        try:
            # A thin inset lid must not enlarge a can's physical dimensions.
            tin = any(e.name == name for e in ra.search(family="tins", motion="free"))
            if tin:
                size, pose = initial.size, initial.world_from_asset
            else:
                size, pose = registered_pose(original, track, initial)
            model = catalog_asset(name, size, **options)
            metrics = measure(model, pose, track)
            # A cylinder's outline cannot tell a recessed lid from its base.
            # Check the other end against depth before falling back to a plain can.
            if (
                tin
                and metrics.get("median_depth_error_m") is not None
                and not _quality(metrics, 0.89, size)
            ):
                inverted = pose.copy()
                inverted[:3, 3] += size[2] * pose[:3, 2]
                inverted[:3, 1:3] *= -1
                other = measure(model, inverted, track)
                if other.get("median_depth_error_m") is not None and _quality(other, 0.89, size):
                    pose, metrics = inverted, {**other, "inverted_tin": True}
        except ValueError as error:
            if reference:
                raise Review(str(error), choices) from error
        else:
            if _quality(metrics, 0.89, size):
                return _Result(
                    model,
                    name,
                    Shape("round", size, pose),
                    metrics,
                    choices,
                    "requested" if reference else "metric_profile",
                )
    if reference or method == "library":
        raise Review("No compatible catalog profile for these camera views", choices)
    if not _quality(cylinder_fit, 0.90, initial.size):
        raise Review("No supported closed solid of revolution", choices)
    return _Result(plain, None, initial, cylinder_fit, choices, "cylinder_fit")


def _recorded(track, *, family, label, reference, method, options, limit):
    if family == "pantry_boxes" or (family is None and method != "blocks"):
        try:
            shape = box(track)
            return _package(
                track, shape, label=label, reference=reference, method=method, options=options
            )
        except ValueError as error:
            # A round can may look rectangular in a subset of views. Try
            # the round hypothesis if a box fails its full-track check.
            if family:
                if isinstance(error, Review):
                    raise
                raise Review(str(error)) from error
    if method != "blocks":
        try:
            return _round_track(
                track,
                family=family,
                label=label,
                reference=reference,
                method=method,
                options=options,
            )
        except ValueError as error:
            if method == "library" or reference:
                if isinstance(error, Review):
                    raise
                raise Review(str(error)) from error
    try:
        shape = blocks(track, limit)
    except ValueError as error:
        raise Review(str(error)) from error
    model = solid_asset(shape, _color(track), **options)
    metrics = measure(model, shape.world_from_asset, track)
    if not _quality(metrics, 0.86, shape.size):
        raise Review("Insufficient evidence for a connected block model", [metrics])
    return _Result(model, None, shape, metrics, [], "depth_blocks")


def _save(root, result, track, label, preview, metadata, palette):
    asset = result.asset
    observed = palette == "observed" or (
        palette == "auto" and (bool(track.recording) or result.selection == "shape_substitute")
    )
    colors = result.metrics.get("observed_srgb", {}) if observed else {}
    # Color reflected by a polished part can belong to its surroundings.
    # Keep the original measurements in metrics even when retaining the
    # library's metallic finish on the generated visual.
    preserved = [
        p.name
        for p in asset.parts
        if palette == "auto" and p.name in colors and p.finish.metal > 0.6
    ]
    colors = {k: v for k, v in colors.items() if k not in preserved}
    # A geometric donor is not a semantic label. Keep the original design
    # ID in the report, not as the inferred name of an unrelated product.
    if result.reference and result.selection not in ("requested", "appearance"):
        asset = replace(asset, name=f"adapted_{result.shape.kind}")
    if colors:
        asset = recolor(asset, colors, result.metrics.get("bands"))
    # Rolled can rims and pull tabs are visual details on a sealed cylinder,
    # not a tapered neck or a graspable closure.
    if not result.reference or not any(
        e.name == result.reference for e in ra.search(family="tins", motion="free")
    ):
        asset = fit_contact(asset)
    proxy = next(p for p in asset.parts if p.collision)
    volume, center = proxy_moments(asset)
    model = skin(asset)
    poses = track.cameras @ result.shape.world_from_asset
    name = result.reference
    calibration = metadata.pop("intrinsics", None)
    intrinsics = [list(f.intrinsics) for f in track.frames] or calibration
    warnings = []
    if track.scale_source == "catalog":
        warnings.append("catalog_scale")
    profiled = asset.radial is not None and len(asset.radial.sections) > 1
    if profiled:
        warnings.extend(["fixed_closure", "radial_axis_clearance"])
    if asset.radial:
        warnings.append("assumed_closed")
    if result.shape.kind == "blocks":
        warnings.append("approximated_hidden_volume")
    if name and result.selection != "requested":
        warnings.append("unverified_reference")
    meta = {
        **metadata,
        "geometry": "library"
        if name
        else "blocks"
        if result.shape.kind != "cylinder"
        else "cylinder",
        "shape": result.shape.kind,
        "selection": result.selection,
        "reference": name,
        "reference_sha256": _digest(ra.ggg.dumps(ra.load(name), inline=True)) if name else None,
        "original_size_m": np.ptp(ra.load(name).bounds, axis=0).tolist() if name else None,
        "palette": ("observed_diffuse" if palette == "auto" else "observed_parts")
        if colors
        else "library"
        if name
        else "observed_median",
        "markings": [asdict(m) for m in asset.markings],
        "metrics": result.metrics,
        "candidates": result.candidates,
        "collision": "compound_boxes"
        if asset.compound
        else "radial_profile"
        if profiled
        else "cylinder_envelope"
        if asset.radial
        else "box",
        "mass_source": "supplied"
        if proxy.mass_source.reference == "supplied mass"
        else "estimated",
        "friction_source": "supplied"
        if proxy.material.friction.reference == "supplied contact coefficient"
        else "estimated",
        "warnings": warnings,
        "identity_verified": False,
    }
    if asset.radial:
        meta["radial"] = {
            "sides": asset.radial.sides,
            "foot_m": asset.radial.foot,
            "sections_m": [list(s) for s in asset.radial.sections],
        }
    if preserved:
        meta["retained_metal_finishes"] = preserved
    fusion = {
        "twin": meta,
        "object_label": label,
        "scale_source": track.scale_source,
        "first_camera_from_asset": poses[0].tolist(),
        "camera_from_first": (poses @ np.linalg.inv(poses[0])).tolist(),
        "intrinsics": intrinsics,
        "sweep": {
            "inputs": len(poses),
            "retained": list(range(len(poses))),
            "video_frames": list(track.indices),
            "agreement": result.metrics.get("per_view_iou", []),
        },
    }
    if track.recording:
        fusion.update(
            source_recording=track.recording,
            source_track=track.name,
            source_label=track.label,
            world_from_asset=result.shape.world_from_asset.tolist(),
        )
    size = np.ptp(asset.bounds, axis=0)
    if not np.allclose(size, result.shape.size, atol=1e-6):
        raise ValueError("Adapted visual and physical sizes disagree")
    files = {"model.ggg": ra.ggg.dumps(asset, inline=True), "model.glb": glb(model)}
    for filename, payload in files.items():
        (root / filename).write_bytes(payload)
    report = {
        "schema": "robovision/scan/1",
        "texture": {"method": "native_parts", "source_pixels": False},
        "projected_area_fraction": 0.0,
        "finish_preset": proxy.material.name,
        "base_color_srgb": max(
            (p for p in asset.parts if p.visible), key=lambda p: np.prod(p.half)
        ).finish.rgb,
        "origin_m": (-asset.bounds[0]).tolist(),
        "size_m": size.tolist(),
        "volume_m3": volume,
        "triangles": len(model.faces),
        "mass_kg": asdict(proxy.mass_source),
        "material": asdict(proxy.material),
        "physics": {
            "assumption": "uniform proxy density",
            "fidelity": asset.fidelity,
            "frame": "asset",
            "center_of_mass_m": center,
        },
        "proxy_boxes": sum(p.visible for p in asset.parts)
        if asset.compound
        else int(not asset.radial),
        "views": len(poses),
        "fusion": fusion,
        "sha256": {k: _digest(v) for k, v in files.items()},
    }
    if preview:
        if not track.frames:
            raise ValueError("For a comparison include source frames with box --record")
        from types import SimpleNamespace

        report["preview"] = save_pair(
            root, SimpleNamespace(fusion=fusion, views=track.frames), files["model.glb"]
        )
    (root / "scan.json").write_bytes(encode(report) + b"\n")
    Node.from_scan(root)
    return {
        "schema": "robovision/twin/1",
        "status": "built",
        "label": label,
        "size_m": report["size_m"],
        "scale_source": track.scale_source,
        "sha256": report["sha256"],
        **meta,
    }


def export_twin(
    sources,
    output,
    *,
    mask=None,
    find=None,
    at=None,
    device="cpu",
    detector_dir=None,
    sam_dir=None,
    orbit=False,
    pose_dir=None,
    intrinsics=None,
    label=None,
    select=None,
    family=None,
    reference=None,
    method="auto",
    height=None,
    diameter=None,
    longest=None,
    size=None,
    mass=None,
    friction=None,
    mark=None,
    palette="auto",
    limit=8,
    preview=False,
):
    """Publish a native model, or just a review report when no design fits reliably."""
    if isinstance(sources, (str, Path)):
        sources = [sources]
    paths = tuple(map(Path, sources))
    if not paths:
        raise ValueError("Provide at least one source")
    if type(limit) is not int or not 1 <= limit <= 16:
        raise ValueError("Choose a block limit of 1 to 16")
    if method not in {"auto", "library", "blocks"} or palette not in {
        "auto",
        "observed",
        "library",
    }:
        raise ValueError("Choose a supported method and palette")
    if label is not None and (not label.strip() or not label.isprintable() or len(label) > 80):
        raise ValueError("Use a printable object label")
    if (mass is not None and not 0 < mass < np.inf) or (
        friction is not None and not 0 <= friction < np.inf
    ):
        raise ValueError("Supply a positive mass and nonnegative friction")
    if reference:
        hit = next((e for e in ra.search(motion="free") if e.name == reference), None)
        if not hit or family and hit.family != family or method == "blocks":
            raise ValueError(
                "Choose a movable design in the selected family without forcing blocks"
            )
        family = hit.family
    if family is not None and family not in (*FAMILIES, "pantry_boxes"):
        raise ValueError("Unsupported design family")
    if mask is None:
        mask = []
    elif isinstance(mask, (str, Path, Image.Image, np.ndarray)):
        mask = [mask]
    options = {"mass": mass, "friction": friction}
    path = paths[0]
    detect = find is not None or at is not None
    if detect and (mask or any(p.is_dir() for p in paths)):
        raise ValueError("Use --find or --at with unmasked photos or one video")
    if pose_dir is not None and not orbit:
        raise ValueError("Use --pose-dir with --orbit")
    if orbit and (
        any(p.is_dir() for p in paths)
        or longest is not None
        or size is not None
        or family == "pantry_boxes"
        or method == "blocks"
    ):
        raise ValueError("Use --orbit with photos or a video of a stationary round product")
    if not detect and (
        detector_dir is not None or sam_dir is not None or (not orbit and device != "cpu")
    ):
        raise ValueError("Detector options require --find or --at")
    meta = {
        "requested_reference": reference,
        "requested_label": label,
        "family": family,
        "method": method,
    }
    if path.is_dir():
        if (
            len(paths) > 1
            or mask
            or intrinsics is not None
            or any(x is not None for x in (height, diameter, longest, size))
        ):
            raise ValueError("Use the measurements and images saved in one source directory")
    elif select:
        raise ValueError("Use --select only with a recording")
    with publish(output) as root, TemporaryDirectory() as temp:
        try:
            if detect:
                mask, report = locate(
                    paths,
                    root,
                    find=find,
                    at=at,
                    detector_dir=detector_dir,
                    sam_dir=sam_dir,
                    device=device,
                )
                meta["detection"] = report
                if "reason" in report:
                    raise Review(report["reason"])
            if longest is not None or size is not None:
                if (
                    len(paths) != 1
                    or len(mask) > 1
                    or family not in (None, "pantry_boxes")
                    or height is not None
                    or diameter is not None
                ):
                    raise ValueError("Use a single box photo or video and one known size")
                source = Path(temp) / "box"
                export_box(
                    path,
                    source,
                    mask=mask[0] if mask else None,
                    intrinsics=intrinsics,
                    longest=longest,
                    size=size,
                    label=label or "box",
                    mass=mass,
                    friction=friction,
                    record=True,
                )
                path = source
            if path.is_dir() and (path / "scan.json").is_file():
                if family not in (None, "pantry_boxes") or select:
                    raise ValueError("Use a box scan without a track selection")
                track, shape, saved = _saved_box(path)
                label = label or saved.label
                meta.update(
                    source_scan_sha256=saved.evidence["scan_sha256"],
                    intrinsics=saved.evidence["scan"]["fusion"]["intrinsics"],
                )
                original = saved.evidence["scan"]["fusion"]
                if "first_view_check" in original["box"]:
                    meta["first_view_check"] = original["box"]["first_view_check"]
                if original.get("sweep", {}).get("stop"):
                    meta["tracking_stop"] = original["sweep"]["stop"]
                if "source_recording" in original:
                    meta.update(
                        original_recording=original["source_recording"],
                        original_track=original["source_track"],
                        original_label=original["source_label"],
                    )
                proxy = next(p for p in saved.place.asset.parts if p.collision)
                if mass is None and proxy.mass_source.reference == "supplied mass":
                    options["mass"] = proxy.mass
                if (
                    friction is None
                    and proxy.material.friction.reference == "supplied contact coefficient"
                ):
                    options["friction"] = proxy.friction
                result = _package(
                    track,
                    shape,
                    label=label,
                    reference=reference,
                    method=method,
                    options=options,
                    saved=saved,
                )
            elif path.is_dir():
                track = Track.load(path, select)
                meta.update(
                    source_recording=track.recording,
                    source_track=track.name,
                    source_label=track.label,
                )
                label = label or track.label
                result = _recorded(
                    track,
                    family=family,
                    label=label,
                    reference=reference,
                    method=method,
                    options=options,
                    limit=limit,
                )
            else:
                if family == "pantry_boxes" or method == "blocks":
                    raise ValueError(
                        "Provide --longest or --size for a box, or a measured recording"
                    )
                frames, indices, tracking = _inputs(paths, mask, intrinsics)
                if tracking:
                    meta.update(tracking=tracking)
                meta.update(
                    pose_source="independent_profile_fits",
                    heading="unobserved",
                    intrinsics_source="supplied" if intrinsics is not None else "estimated",
                    source_views_sha256=[
                        _digest(encode(list(f.rgb.shape)) + f.rgb.tobytes() + f.mask.tobytes())
                        for f in frames
                    ],
                )
                joint = None
                if orbit:
                    meta.update(pose_source="joint_profile_da3", camera_model="DA3-BASE")
                    if intrinsics is None:
                        meta["intrinsics_source"] = "da3"
                    try:
                        joint = Orbit.register(
                            frames,
                            indices,
                            label,
                            model_dir=pose_dir,
                            device=device,
                            calibrated=intrinsics is not None,
                        )
                    except ValueError as error:
                        raise Review(str(error)) from error
                result, track = _photos(
                    frames,
                    indices,
                    label=label,
                    family=family,
                    reference=reference,
                    height=height,
                    diameter=diameter,
                    options=options,
                    orbit=joint,
                )
                label = label or "product"
            if mark is not None:
                result = replace(result, asset=paint(result.asset, mark))
            response = _save(root, result, track, label, preview, meta, palette)
        except (Review, SurfaceError) as review:
            meta.pop("intrinsics", None)
            response = {
                "schema": "robovision/twin/1",
                "status": "review",
                "reason": str(review),
                "candidates": review.candidates if isinstance(review, Review) else [],
                **meta,
            }
        (root / "twin.json").write_text(json.dumps(response, indent=2, allow_nan=False) + "\n")
    return response

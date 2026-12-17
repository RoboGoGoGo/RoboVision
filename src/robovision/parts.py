"""Build anchored, independently actuated links from a reviewed rigid reconstruction."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import roboassets as ra

from .mechanism import _measure_stroke, transfer
from .motion import fit_joint
from .panel_discovery import infer_panel
from .proposals import describe_controls
from .recording import Recording, _digest, encode
from .scene import Node


def _fields(doc, required, optional=()):
    if not isinstance(doc, dict) or not set(required) <= doc.keys() <= set(required) | set(
        optional
    ):
        raise ValueError(f"Expected {required} with optional fields {optional}")


def _partition(box, region):
    """Clip one box, leaving up to six disjoint slabs outside the cut."""
    lo, hi = box.copy()
    a, b = np.maximum(lo, region[0]), np.minimum(hi, region[1])
    if np.any(b - a < 1e-8):
        return [box], None
    pieces = []
    for k in range(3):
        if a[k] - lo[k] > 1e-8:
            slab = np.array([lo, hi])
            slab[1, k] = lo[k] = a[k]
            pieces.append(slab)
        if hi[k] - b[k] > 1e-8:
            slab = np.array([lo, hi])
            slab[0, k] = hi[k] = b[k]
            pieces.append(slab)
    return pieces, np.array([a, b])


def _cut(boxes, bounds):
    region = np.asarray(bounds, dtype=float)
    if region.shape != (2, 3) or not np.isfinite(region).all() or np.any(region[0] >= region[1]):
        raise ValueError("Supply lower and upper local XYZ bounds in metres")
    rest, group = [], []
    for box, finish in boxes:
        outside, inside = _partition(box, region)
        rest.extend((slab, finish) for slab in outside)
        if inside is not None:
            group.append((inside, finish))
    if not group:
        raise ValueError("Region misses the remaining proxy")
    return rest, group


def _pieces(group, link, mass, material):
    volumes = [np.prod(b[1] - b[0]) for b, _ in group]
    total = sum(volumes)
    for index, ((box, finish), volume) in enumerate(zip(group, volumes, strict=True)):
        yield ra.Part(
            f"{link}_{index}",
            tuple(box.mean(axis=0)),
            tuple(box[1] - box[0]),
            finish,
            link=link,
            mass=float(mass * volume / total),
            friction=material.friction,
            material=material.material,
        )


def _blocked(moving, frame, centers, half):
    # Separating axes of moving boxes against obstacles in their local frame.
    rotation = frame[:3, :3]
    basis = np.eye(3)
    cross = np.cross(rotation.T[:, None], basis).reshape(-1, 3)
    axes = np.vstack([basis, rotation.T, cross])
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > 1e-9] / lengths[lengths > 1e-9, None]
    extents = half @ abs(axes.T)
    for part in moving:
        center = rotation @ part.center + frame[:3, 3]
        radius = abs(axes @ rotation) @ part.half
        depths = extents + radius - abs((centers - center) @ axes.T)
        if np.any((depths > 1e-6).all(axis=1)):
            return True
    return False


def _check_sweep(asset):
    """Test every moving box against all other links at rest, including the base."""
    for joint in asset.joints:
        obstacles = [p for p in asset.parts if p.link != joint.name]
        moving = [p for p in asset.parts if p.link == joint.name]
        centers = np.array([p.center for p in obstacles])
        half = np.array([p.half for p in obstacles])
        for q in np.linspace(0, joint.travel, 65)[1:]:
            if _blocked(moving, joint.transform(q), centers, half):
                raise ValueError(f"Blocked stroke for {joint.name} near {q:.6g}")


def blocked_goals(scene, fraction):
    """Sample paths to the proposed goals with neighboring objects held at rest."""
    places = scene.places
    for node, place in zip(scene.nodes, places, strict=True):
        if "functional" not in node.evidence:
            continue
        low, high = place.swept_bounds
        nearby = []
        for other in places:
            if other.name == place.name:
                continue
            a, b = other.bounds
            if np.any(np.minimum(high, b) - np.maximum(low, a) <= 1e-6):
                continue
            colliders = [
                p for p in other.asset.parts if (p.visible if other.asset.compound else p.collision)
            ]
            nearby.append(
                (
                    other.name,
                    np.linalg.inv(other.root),
                    np.array([p.center for p in colliders]),
                    np.array([p.half for p in colliders]),
                )
            )
        if not nearby and low[2] >= -1e-6:
            continue
        for joint in place.asset.joints:
            moving = [p for p in place.asset.parts if p.link == joint.name and p.collision]
            for q in np.linspace(0, fraction * joint.travel, 65):
                frame = place.root @ joint.transform(q)
                hit = next(
                    (
                        name
                        for name, local, centers, half in nearby
                        if _blocked(moving, local @ frame, centers, half)
                    ),
                    None,
                )
                if any(
                    frame[2, :3] @ p.center + frame[2, 3] - abs(frame[2, :3]) @ p.half < -1e-6
                    for p in moving
                ):
                    hit = "ground"
                if hit:
                    yield {
                        "kind": "blocked_joint",
                        "object": node.name,
                        "other": hit,
                        "joint": joint.name,
                        "q": float(q),
                    }
                    break


def _split(source, spec):
    _fields(spec, ("asset_sha256", "joints"), ("voids_m",))
    joints = spec["joints"]
    if not isinstance(joints, dict) or not 1 <= len(joints) <= 16:
        raise ValueError("Supply 1 to 16 named joint regions")
    voids = spec.get("voids_m", [])
    if not isinstance(voids, list) or len(voids) > 16:
        raise ValueError("Supply at most 16 cavities")
    visible = [p for p in source.parts if p.visible]
    if any(len(p.size) != 3 or p.round_axis for p in visible) or (
        len(visible) > 1 and source.name != "scan"
    ):
        raise ValueError("Use a box proxy or a reconstructed box scan")
    material = next(p for p in source.parts if p.collision)
    boxes = [(np.array([p.center - p.half, p.center + p.half]), p.finish) for p in visible]
    for bounds in voids:
        boxes, _ = _cut(boxes, bounds)
        if len(boxes) > 256:
            raise ValueError("Simplify the cuts to at most 256 boxes")
    links, parts, sites, observed = [], [], [], {}
    regions = []
    sources = set()
    for name, data in joints.items():
        _fields(data, ("bounds_m", "trace_m"), ("mass_kg", "tolerance_m", "inference"))
        inference = data.get("inference")
        if inference is not None:
            _fields(
                inference,
                ("projection", "mask_iou", "moving_pixels", "geometry_prior", "distinct_poses"),
            )
            if (
                inference["projection"] not in ("depth", "face_pixels")
                or inference["geometry_prior"] not in ("tray", "panel")
                or type(inference["mask_iou"]) not in (int, float)
                or not 0.5 <= inference["mask_iou"] <= 1
                or any(
                    type(inference[k]) is not int or inference[k] < 1
                    for k in ("moving_pixels", "distinct_poses")
                )
            ):
                raise ValueError("Invalid panel inference evidence")
        boxes, group = _cut(boxes, data["bounds_m"])
        mass = data.get("mass_kg")
        if "mass_kg" not in data and inference is not None and source.movable:
            # Use the closed region's share of the rigid proxy mass as a prior.
            volume = sum(np.prod(b[1] - b[0]) for b, _ in group)
            mass = float(material.mass * volume / np.prod(np.ptp(source.bounds, axis=0)))
            sources.add("proxy_density")
        else:
            sources.add("supplied")
        if type(mass) not in (int, float) or not 0 < mass < np.inf:
            raise ValueError("Supply a positive moving mass in kg")
        low, high = np.asarray(data["bounds_m"], dtype=float)
        if any(np.all(np.minimum(b, high) > np.maximum(a, low) + 1e-8) for a, b in regions):
            raise ValueError("Moving regions overlap")
        regions.append((low, high))
        if len(parts) + len(group) + len(boxes) > 256:
            raise ValueError("Simplify the cuts to at most 256 boxes")
        fit = fit_joint(data["trace_m"], tolerance=data.get("tolerance_m", 0.001))
        joint = replace(fit.joint, name=name)
        moving = list(_pieces(group, name, mass, material))
        for part in moving:
            offset = np.subtract(joint.handle, part.center) / part.half
            if np.max(abs(offset)) <= 1 + 1e-8:
                break
        else:
            raise ValueError(f"Starting handle misses moving geometry for {name}")
        actions = (
            ("grasp", "rotate")
            if joint.pivot is not None
            else (("press",) if joint.travel <= 0.012 else ("grasp", "pull", "push"))
        )
        sites.append(ra.Site(name, part.name, actions, tuple(np.clip(offset, -1, 1))))
        links.append(joint)
        parts.extend(moving)
        observed[name] = {
            "rms_m": fit.rms_m,
            "samples": len(fit.positions),
            "bounds_m": data["bounds_m"],
            "mass_kg": mass,
            **({"inference": inference} if inference is not None else {}),
        }
    if not boxes:
        raise ValueError("A fixture needs a remaining fixed base")
    parts.extend(_pieces(boxes, "fixed", 0, material))
    asset = ra.Asset("observed_fixture", tuple(parts), tuple(links), sites=tuple(sites))
    _check_sweep(asset)
    return asset, {
        "geometry": "split_proxy",
        "mass_source": next(iter(sources)) if len(sources) == 1 else "mixed",
        "motion": observed,
        "voids_m": voids,
        "self_clearance_samples": 64,
        "dynamics_source": "default",
    }


def _bottom(bounds):
    return np.r_[bounds.mean(axis=0)[:2], bounds[0, 2]]


def _reference(node, spec):
    _fields(spec, ("asset_sha256", "reference"), ("quarter_turns", "strokes"))
    name = spec["reference"]
    turns = spec.get("quarter_turns", 0)
    strokes = spec.get("strokes", {})
    if name not in ra.references() or type(turns) is not int or turns not in range(4):
        raise ValueError("Choose a RoboAssets reference and 0 to 3 quarter turns")
    asset = ra.reference(name)
    if not asset.joints or not isinstance(strokes, dict):
        raise ValueError("Choose an articulated reference and named strokes")
    # Fit in source coordinates so scene yaw cannot change the dimensions.
    source = node.place
    angle = turns * np.pi / 2
    target = np.ptp(source.asset.bounds, axis=0)
    size = np.ptp(ra.Place(node.name, asset, yaw=angle).bounds, axis=0)
    scale = float(np.median(target / size))
    error = abs(size * scale / target - 1)
    if not 0.8 <= scale <= 1.2 or error.max() > 0.15:
        raise ValueError("Reference dimensions disagree with the reconstructed object")
    asset = ra.customize(asset, scale=scale)
    local = ra.Place(node.name, asset, yaw=angle).root
    local[:3, 3] = _bottom(source.asset.bounds) - local[:3, :3] @ _bottom(asset.bounds)
    origin = (source.root @ local)[:3, 3]
    observed = {}
    for link, data in strokes.items():
        _fields(data, ("trace_m",), ("tolerance_m",))
        tolerance = data.get("tolerance_m", 0.001)
        points = np.asarray(data["trace_m"], dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Supply XYZ points in source coordinates")
        # Both plan styles use the original scan frame.
        fit = fit_joint((points - local[:3, 3]) @ local[:3, :3], tolerance=tolerance)
        asset, check = transfer(fit, asset, link, tolerance_m=tolerance)
        offset = float(np.linalg.norm(check["origin_m"]))
        if offset > tolerance:
            raise ValueError("Starting handle misses the aligned reference")
        observed[link] = {
            "rms_m": fit.rms_m,
            "samples": len(points),
            "handle_offset_m": offset,
            "max_path_disagreement_m": check["max_path_disagreement_m"],
        }
    report = {
        "geometry": "reviewed_reference",
        "reference": name,
        "scale": scale,
        "quarter_turns": turns,
        "relative_size_error": error.tolist(),
        "mass_source": "reference",
        "dynamics_source": "reference",
        "motion": observed,
        "unobserved_joints": [j.name for j in asset.joints if j.name not in observed],
    }
    return asset, report, tuple(origin), node.yaw + angle


def _bind(node, spec):
    digest = _digest(node.record)
    if not isinstance(spec, dict) or spec.get("asset_sha256") != digest:
        raise ValueError(f"Parts review does not match asset checksum for {node.name}")
    source = node.place.asset
    if node.role not in ("object", "container") or source.joints or source.behavior:
        raise ValueError("Choose a rigid object without existing mechanisms")
    if "reference" in spec:
        asset, report, translation, yaw = _reference(node, spec)
    else:
        asset, report = _split(source, spec)
        translation, yaw = node.translation, node.yaw
    record = ra.ggg.dumps(asset, inline=True)
    report.update(
        source_asset_sha256=digest,
        plan_sha256=_digest(encode(spec)),
        controls=describe_controls(ra.ggg.loads(record)),
    )
    if node.visual:
        report["source_glb_sha256"] = _digest(node.visual)
    evidence = {**node.evidence, "geometry": report["geometry"], "functional": report}
    return replace(
        node, record=record, visual=None, evidence=evidence, translation=translation, yaw=yaw
    )


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate field in parts document")
    return dict(pairs)


def bind_parts(nodes, plan):
    """Apply a checked plan to selected objects, retaining names and scene poses."""
    if isinstance(plan, (str, Path)):
        plan = json.loads(Path(plan).read_bytes(), object_pairs_hook=_unique)
    _fields(plan, ("schema", "objects"))
    specs = plan["objects"]
    if plan["schema"] != "robovision/parts/1" or not isinstance(specs, dict) or not specs:
        raise ValueError("Expected robovision/parts/1 with at least one object")
    nodes = tuple(nodes)
    if specs.keys() - {n.name for n in nodes}:
        raise ValueError("Unknown object in parts review")
    return tuple(_bind(n, specs[n.name]) if n.name in specs else n for n in nodes)


def functionalize(scene, plan):
    """Return an independent scene with the reviewed mechanisms attached."""
    return replace(scene, nodes=bind_parts(scene.nodes, plan))


def prepare_parts(
    source,
    output,
    *,
    select=None,
    reference=None,
    quarter_turns=0,
    stroke=None,
    link=None,
    mass_kg=None,
    bounds_m=None,
    void_m=(),
    infer=False,
    tray=False,
):
    """Track a calibrated video into a portable, reviewable plan without storing pixels."""
    root = Path(source)
    if (root / "scan.json").is_file() and not (root / "recording.json").exists():
        nodes = [Node.from_scan(root)]
    else:
        nodes = Recording.load(root).nodes()
    chosen = [n for n in nodes if select is None or n.name == select]
    if len(chosen) != 1:
        raise ValueError("Choose one reconstructed object with --select")
    node = chosen[0]
    spec = {"asset_sha256": _digest(node.record)}
    if tray and not infer:
        raise ValueError("Use --tray with --infer-panel")
    if infer:
        if reference is not None or bounds_m is not None or void_m or stroke is None:
            raise ValueError("Use --infer-panel with a stroke and no reference or manual cuts")
        link = link or "panel"
    if (stroke is None) != (link is None):
        raise ValueError("Use --stroke and --link together")
    if reference is None:
        if stroke is None or (not infer and (bounds_m is None or mass_kg is None)) or quarter_turns:
            raise ValueError(
                "A cut needs --stroke, --link, --bounds-m and --mass-kg in the scan frame"
            )
        spec["voids_m"] = np.asarray(void_m).reshape(-1, 2, 3).tolist()
    else:
        if bounds_m is not None or mass_kg is not None or void_m:
            raise ValueError("Reference models supply their own regions and masses")
        spec.update(reference=reference, quarter_turns=quarter_turns)
    result = {"object": node.name}
    if stroke is not None:
        path = Path(stroke)
        doc = json.loads(path.read_bytes(), object_pairs_hook=_unique)
        if not isinstance(doc, dict) or ("plane" in doc) == ("depth" in doc) or "chord_m" in doc:
            raise ValueError("Supply a plane or depth calibration in scan coordinates")
        measured, options, discovery = _measure_stroke(path, doc)
        data = {"trace_m": measured.points.tolist(), "tolerance_m": options["tolerance_m"]}
        if reference is not None:
            spec["strokes"] = {link: data}
        else:
            if infer:
                bounds_m, spec["voids_m"], data["inference"] = infer_panel(
                    node.place.asset,
                    measured,
                    doc,
                    tray=tray,
                    depth=(
                        np.load(path.parent / doc["depth"][0], allow_pickle=False)
                        if "depth" in doc
                        else None
                    ),
                )
            data["bounds_m"] = np.asarray(bounds_m).reshape(2, 3).tolist()
            if mass_kg is not None:
                data["mass_kg"] = mass_kg
            spec["joints"] = {link: data}
        result.update(
            roi_xywh=doc["roi_xywh"],
            discovery=discovery,
            distinct_poses=measured.distinct,
            surviving_tracks=measured.tracks,
        )
    plan = {"schema": "robovision/parts/1", "objects": {node.name: spec}}
    (bound,) = bind_parts([node], plan)
    report = bound.evidence["functional"]
    result.update(
        joints=report["controls"]["joints"],
        motion=report["motion"],
        mass_source=report["mass_source"],
        behavior=report["controls"]["behavior"],
    )
    payload = json.dumps(plan, indent=2, allow_nan=False) + "\n"
    path = Path(output)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as stream:
        stream.write(payload)
    return result

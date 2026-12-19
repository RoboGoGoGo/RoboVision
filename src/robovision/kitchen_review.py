"""Reconsider skipped and poorly aligned detections on existing kitchen work surfaces."""

import io
from dataclasses import replace
from itertools import product

import numpy as np
import roboassets as ra
from PIL import Image

from .catalog import catalog_model
from .kitchen import COUNTERS, DESIGNS
from .photo_worker import _mask_fit
from .recording import Recording
from .room_fit import agreement
from .scene import Node
from .segment import Instance
from .spatial import box
from .validation import validate

# Only try known portable designs. Never use the detector label as an asset path.
PORTABLE = {
    "apple",
    "bottle",
    "bowl",
    "box",
    "can",
    "coffee maker",
    "cup",
    "cutting board",
    "fork",
    "jar",
    "kettle",
    "mug",
    "pan",
    "plate",
    "pot",
    "potted plant",
    "soap dispenser",
    "spoon",
    "toaster",
    "vase",
    "wine glass",
}
REASONS = {"unverified_support", "no_clear_placement"}
_CORNERS = np.array(list(product((-1, 1), repeat=3)))


def load_photo(directory):
    """Read the original observations, including the masks that never became assets."""
    take = Recording.load(directory)
    if take.data["kind"] != "photo" or len(take.data["frames"]) != 1:
        raise ValueError("Supply a saved kitchen photo")
    scene = take.scene()
    if scene.evidence.get("placement") != "kitchen":
        raise ValueError("Expected a kitchen scene")
    row = take.data["frames"][0]
    image = Image.open(io.BytesIO(take.read(row["rgb"]))).convert("RGB")
    objects = {}
    for key in sorted(row["objects"], key=lambda k: int(k.removeprefix("object_"))):
        obs = row["objects"][key]
        mask = Image.open(io.BytesIO(take.read(obs["mask"]))).convert("L")
        if mask.size != image.size or key != f"object_{len(objects):03d}":
            raise ValueError("Inconsistent kitchen observations")
        objects[key] = Instance(obs["label"], obs["score"], np.asarray(mask) > 0)
    depth = None
    if "depth_m" in row:
        depth = np.load(io.BytesIO(take.read(row["depth_m"])), allow_pickle=False)
    return take.id, scene, image, objects, depth


def _best_on_surface(camera, item, size, surface, occupied, *, clearance=0.005):
    """Search the free part of a support in its own axes, then score in image space."""
    limit = surface.half[:2] - size[:2] / 2 - clearance
    if (limit < 0).any():
        return None
    axes = [np.linspace(-d, d, min(161, 1 + 2 * int(np.ceil(d / 0.02)))) for d in limit]
    xy = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
    xy = surface.center[:2] + xy @ surface.rotation.T
    z = surface.top
    for other in occupied:
        if other.top <= z + 0.001 or other.bottom >= z + size[2] - 0.001:
            continue
        directions = np.column_stack((surface.rotation, other.rotation))
        extent = size[:2] / 2 @ abs(surface.rotation.T @ directions)
        extent += other.half[:2] @ abs(other.rotation.T @ directions)
        xy = xy[(abs((xy - other.center[:2]) @ directions) >= extent + 0.002).any(axis=1)]
        if not len(xy):
            return None

    offsets = _CORNERS * size / 2
    offsets[:, :2] = offsets[:, :2] @ surface.rotation.T
    centers = np.column_stack((xy, np.full(len(xy), z + size[2] / 2)))
    corners = centers[:, None] + offsets
    front = ((corners - [0, 0, camera.height_m]) @ camera.basis[:, 2] > 0).all(axis=1)
    if not front.any():
        return None
    uv = camera.project(corners[front]).clip(0, item.mask.shape[::-1])
    lo, hi = uv.min(axis=1), uv.max(axis=1)
    a, b = np.asarray(item.box).reshape(2, 2)
    shared = np.maximum(0, np.minimum(hi, b) - np.maximum(lo, a)).prod(axis=1)
    iou = shared / ((hi - lo).prod(axis=1) + (b - a).prod() - shared)
    best = iou.argmax()
    return float(iou[best]), (*xy[front][best], z)


def _surfaces(scene, boxes, item, refit, current):
    for host in scene.nodes:
        if host.name not in boxes:
            continue
        bounds = boxes[host.name]
        hob = host.label == "stove" and item.label in {"pan", "pot", "kettle"}
        original = refit and current and current.evidence.get("support") == host.name
        if (
            hob
            or (original and host.label in {"refrigerator", "microwave", "oven"})
            or (host.role == "support" and host.label in COUNTERS)
        ):
            yield host, bounds, np.inf, 0.005
        elif refit and host.role == "support" and host.label in {"cabinet", "kitchen shelf"}:
            levels = host.evidence.get("shelf_tops_m", [])
            # Project onto each physical shelf. The host box encloses the empty bays.
            for low, high in zip(levels[:-1], levels[1:], strict=True):
                center = bounds.center.copy()
                center[2] = bounds.bottom + low - bounds.half[2]
                yield host, replace(bounds, center=center), high - low - 0.02, 0.02
            if original or levels or host.label == "kitchen shelf" or bounds.top < 1.25:
                yield host, bounds, np.inf, 0.005


def _variants(item, rgb, current, refit):
    """Keep custom and articulated models intact. Rescale only inferred catalog designs."""
    design = DESIGNS[item.label].split()[0]
    if current:
        asset = current.place.asset
        yield current.record, asset, current.evidence.copy(), current.role
        if not refit or current.visual is not None or asset.joints:
            return
        design = current.evidence.get("design")
        if (
            current.evidence.get("geometry") != "catalog"
            or design not in DESIGNS[item.label].split()
            or "scale" not in current.evidence
        ):
            return
    base = catalog_model(design)
    if current and base.joints:
        return
    color = tuple(np.median(rgb[item.mask], axis=0))
    scales = (1.0, 0.8, 1.2)
    if refit and base.joints:
        scales = (1.0,)
    elif refit:
        scales = (1.0, 0.85, 1.15, 0.7, 1.35)
    for scale in scales:
        if current and abs(current.evidence["scale"] - scale) < 0.01:
            continue
        model = ra.customize(base, scale=scale, color=color)
        info = current.evidence.copy() if current else {}
        info.update(
            design=design,
            geometry="catalog",
            scale=scale,
            score=item.score,
            mask_xyxy=list(item.box),
            size_m=np.ptp(model.bounds, axis=0).tolist(),
        )
        role = "container" if item.label in {"bowl", "cup", "mug"} else "object"
        yield ra.ggg.dumps(model, inline=True), model, info, current.role if current else role


def candidates(scene, key, item, rgb, current=None, *, refit=False):
    """Return the strongest fit on each compatible surface, highest overlap first."""
    if item.label not in PORTABLE or not item.box:
        return []
    boxes = {n.name: box(n.place) for n in scene.nodes if n.name != key}
    surfaces = list(_surfaces(scene, boxes, item, refit, current))
    result = {}
    for data, model, info, role in _variants(item, rgb, current, refit):
        size = np.ptp(model.bounds, axis=0)
        info.pop("support_shift_m", None)
        for host, bounds, height, clearance in surfaces:
            if size[2] > height:
                continue
            turns = (
                (0, 1) if refit and abs(size[0] - size[1]) > 0.005 and not model.joints else (0,)
            )
            for turn in turns:
                occupied = (b for name, b in boxes.items() if name != host.name)
                fit = _best_on_surface(
                    scene.camera,
                    item,
                    size[[1, 0, 2]] if turn else size,
                    bounds,
                    occupied,
                    clearance=clearance,
                )
                if fit is None or fit[0] < 0.35:
                    continue
                iou, bottom = fit
                evidence = {
                    **info,
                    "support": host.name,
                    "placement": "support_search",
                    "projection_iou": round(iou, 4),
                }
                if refit:
                    evidence.update(support_height_m=float(bounds.top), quarter_turn=bool(turn))
                    if current and data != current.record:
                        evidence["previous_scale"] = current.evidence["scale"]
                node = Node.aligned(
                    key,
                    item.label,
                    data,
                    bottom,
                    host.yaw + turn * np.pi / 2,
                    visual=current.visual if current else None,
                    role=role,
                    evidence=evidence,
                )
                score = round(_mask_fit(scene.camera, node, item.mask), 4)
                slot = (host.name, bounds.top)
                if score >= 0.25 and (slot not in result or score > result[slot][0]):
                    evidence["mask_iou"] = score
                    result[slot] = score, node
    return [n for _, n in sorted(result.values(), key=lambda pair: -pair[0])]


def review(scene, image, objects, choose, *, steps=100, refit=False):
    """Every approved placement must also pass in the full room."""
    import cv2  # noqa: F401  Require part masks instead of the Studio box fallback.

    if steps < 1:
        raise ValueError("Review requires a positive physics step count")
    report = validate(scene, steps=steps)
    if not report["ok"]:
        raise ValueError("Resolve baseline validation issues before review")
    rgb = np.asarray(image)
    log = []
    skipped = scene.evidence["skipped"]
    # Preserve anything that already carries another object or contains one.
    parents = {edge["object"] for edge in scene.relations() if edge["relation"] in {"on", "inside"}}
    jobs = []
    for node in scene.nodes:
        if node.name not in objects or node.label not in PORTABLE or node.name in parents:
            continue
        item = objects[node.name]
        if node.label != item.label or node.role not in {"object", "container"}:
            continue
        before = agreement(scene.camera, node, image.size)
        if before is not None and before < 0.35:
            jobs.append((node.name, "poor_alignment", node, before))
    for row in skipped:
        key = row["name"]
        if row["reason"] not in REASONS or row["label"] not in PORTABLE:
            continue
        item = objects[key]
        if item.label != row["label"] or any(n.name == key for n in scene.nodes):
            raise ValueError("Skipped detection conflicts with the recording")
        jobs.append((key, row["reason"], None, 0.0))
    for key, reason, current, before in jobs:
        item = objects[key]
        options = candidates(scene, key, item, rgb, current, refit=refit)
        mask_before = round(_mask_fit(scene.camera, current, item.mask), 4) if current else 0.0
        options = [
            n
            for n in options
            if n.evidence["mask_iou"] >= mask_before + 0.05
            and n.evidence["projection_iou"] >= before + 0.05
        ]
        entry = {
            "name": key,
            "label": item.label,
            "reason": reason,
            "mask_before": mask_before,
            "box_before": before,
            "options": [n.evidence for n in options],
            "status": "no_fit",
            "attempts": [],
        }
        log.append(entry)
        while options:
            choice = choose(image, scene, item, options, entry["attempts"])
            if type(choice) is not int or not 1 <= choice <= len(options):
                entry["status"] = "declined"
                break
            node = options.pop(choice - 1)
            nodes = (
                tuple(node if n.name == key else n for n in scene.nodes)
                if current
                else (*scene.nodes, node)
            )
            trial = replace(scene, nodes=nodes)
            check = validate(trial, steps=steps)
            entry["attempts"].append(
                {"support": node.evidence["support"], "issues": check["issues"]}
            )
            if not check["ok"]:
                entry["status"] = "rejected"
                continue
            entry["status"] = "moved" if current else "added"
            scene, report = trial, check
            break
    added = {r["name"] for r in log if r["status"] == "added"}
    remaining = [r for r in skipped if r["name"] not in added]
    return replace(scene, evidence={**scene.evidence, "skipped": remaining}), report, log

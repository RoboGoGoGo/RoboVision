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


def _best_on_surface(camera, item, size, surface, occupied):
    """Search the free part of a support in its own axes, then score in image space."""
    limit = surface.half[:2] - size[:2] / 2 - 0.005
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


def candidates(scene, key, item, rgb, current=None):
    """Return one grounded candidate per compatible surface, highest overlap first."""
    if item.label not in PORTABLE or not item.box:
        return []
    boxes = {n.name: box(n.place) for n in scene.nodes}
    design = DESIGNS[item.label].split()[0]
    asset = current.place.asset if current else catalog_model(design)
    color = tuple(np.median(rgb[item.mask], axis=0))
    result = {}
    boxes.pop(key, None)
    for scale in (1.0,) if current else (1.0, 0.8, 1.2):
        model = asset if current else ra.customize(asset, scale=scale, color=color)
        size = np.ptp(model.bounds, axis=0)
        for host in scene.nodes:
            hob = host.label == "stove" and item.label in {"pan", "pot", "kettle"}
            if not hob and (host.role != "support" or host.label not in COUNTERS):
                continue
            fit = _best_on_surface(scene.camera, item, size, boxes[host.name], boxes.values())
            if fit is None or fit[0] < 0.35:
                continue
            iou, bottom = fit
            info = {
                "design": design,
                "geometry": "catalog",
                "scale": scale,
                "support": host.name,
                "score": item.score,
                "mask_xyxy": list(item.box),
                "size_m": size.tolist(),
                "projection_iou": round(iou, 4),
                "placement": "support_search",
            }
            if current:
                info = {
                    **current.evidence,
                    "support": host.name,
                    "placement": "support_search",
                    "projection_iou": round(iou, 4),
                }
                info.pop("support_shift_m", None)
            node = Node.aligned(
                key,
                item.label,
                current.record if current else ra.ggg.dumps(model, inline=True),
                bottom,
                host.yaw,
                visual=current.visual if current else None,
                role=current.role
                if current
                else "container"
                if item.label in {"bowl", "cup", "mug"}
                else "object",
                evidence=info,
            )
            score = round(_mask_fit(scene.camera, node, item.mask), 4)
            if score >= 0.25 and (host.name not in result or score > result[host.name][0]):
                info["mask_iou"] = score
                result[host.name] = score, node
    return [n for _, n in sorted(result.values(), key=lambda pair: -pair[0])]


def review(scene, image, objects, choose, *, steps=100):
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
        options = candidates(scene, key, item, rgb, current)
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

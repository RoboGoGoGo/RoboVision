"""Assemble an upright kitchen from masked observations in a shared metric frame."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import roboassets as ra

from .camera import _points
from .capture import _measure, _proxy
from .catalog import catalog_model
from .grounded import suppress
from .room_fit import (
    _axes,
    agreement,
    cabinet_face,
    fit_top,
    fixed_design,
    room_scale,
    room_yaw,
    slab_height,
    storage,
    undercounter_bays,
)
from .scene import Node, Scene
from .segment import Instance
from .spatial import box

LABELS = (
    "refrigerator,oven,microwave,dishwasher,stove,sink,faucet,countertop,kitchen island,"
    "cabinet,chair,dining table,stool,kitchen trash can,kitchen shelf,potted plant,coffee maker,"
    "toaster,bottle,jar,can,wine glass,cup,mug,plate,bowl,vase,pot,pan,kettle,knife,spoon,fork,"
    "cutting board,paper towel roll,banana,apple,orange,clock,soap dispenser,box"
).split(",")

# Keep visual ranking within compatible classes. A single candidate is a
# category substitution, not a claim that a particular product was identified.
DESIGNS = {
    "chair": "chair spindle_chair dining_armchair counter_stool",
    "wine glass": "water_goblet",
    "can": "can",
    "coffee maker": "espresso_machine batch_brewer",
    "stove": "gas_hob induction_hob",
    "box": "cracker_box cereal sugar_box tea_box",
    "stool": "counter_stool kitchen_stool",
    "potted plant": "planter",
    "kettle": "electric_kettle",
    "soap dispenser": "soap_pump_80mm dish_soap_70mm",
    "toaster": "slot_toaster",
    "faucet": "lever_faucet",
    "cup": "cup cortado_mug stoneware_diner_mug",
    "mug": "stoneware_diner_mug cortado_mug cup",
    "bowl": "bowl rice_bowl salad_bowl serving_bowl soup_bowl ramekin",
    "plate": "plate dinner_plate side_plate pasta_plate saucer",
    "bottle": "bottle milk_bottle mineral_water juice_bottle olive_oil iced_tea_bottle vinegar_bottle grape_juice_70mm",
    "jar": "flour_jar coffee_jar_90mm cinnamon_jar",
    "pot": "braising_pan_184mm",
    "pan": "braising_pan_184mm",
    "spoon": "basting_spoon_palm",
    "fork": "dinner_fork",
    **{n: n for n in ("refrigerator", "oven", "dishwasher", "microwave", "vase", "apple")},
    "cutting board": "cutting_board",
}
FAMILIES = {
    "box": "pantry_boxes",
    "can": "tins",
    "bowl": "mixing_bowls",
    "jar": "jars",
    "cup": "tea_cups",
}
FLOOR = {"refrigerator", "oven", "dishwasher", "chair", "stool", "kitchen trash can"}
COUNTERS = {"kitchen island", "countertop", "dining table", "table"}
STRUCTURE = COUNTERS | {"cabinet", "kitchen shelf"}
APPLIANCES = {"refrigerator", "oven", "dishwasher", "microwave"}


def floor_candidates(depth, mask, intrinsics):
    """Reject walls and clutter in a failed floor fit using local depth normals."""
    d = np.asarray(depth, dtype=float)
    v, u = np.nonzero(mask & np.isfinite(d) & (d > 0))
    rad = max(1, round(min(d.shape) * 0.01))
    inside = (v >= rad) & (v < len(d) - rad) & (u >= rad) & (u < d.shape[1] - rad)
    v, u = v[inside], u[inside]

    def sample(x, y):
        return _points(x, y, d[y, x], intrinsics)

    normals = np.cross(
        sample(u + rad, v) - sample(u - rad, v), sample(u, v + rad) - sample(u, v - rad)
    )
    result = np.zeros_like(mask, bool)
    result[v, u] = abs(normals[:, 1]) > 0.8 * np.linalg.norm(normals, axis=1)
    return result


def recover_fixtures(model, image, objects, threshold):
    """Recheck missing fixtures against a short prompt with similar distractors."""
    missing = {"dishwasher", "faucet"} - {o.label for o in objects}
    if not missing:
        return objects
    rgba = np.asarray(image.convert("RGBA"))
    alpha = rgba[:, :, 3] >= 128
    proposals = model(
        np.where(alpha[:, :, None], rgba[:, :, :3], 255),
        alpha,
        0.24 if threshold is None else threshold,
        64,
        labels=["dishwasher", "faucet", "cabinet", "refrigerator", "oven"],
    )
    return suppress([o for o in proposals if o.label in missing], overlap=0.5, priority=objects)


@dataclass
class Observation:
    name: str
    item: Instance
    xy: np.ndarray
    span: np.ndarray
    yaw: float
    low: float
    high: float
    width: float
    color: tuple
    info: dict

    @property
    def label(self):
        return self.item.label

    @property
    def height(self):
        return max(0.01, self.high - self.low)


def _observe(name, item, rgb, depth, camera):
    mask = np.asarray(item.mask, bool)
    xy, span, yaw, low, high, pixel, count, _ = _measure(mask, depth, camera)
    # A small object against a distant wall often has a long tail in depth.
    # Its image width and median depth are more reliable than the PCA length.
    x, y, r, b = item.box
    width = (r - x) * pixel
    if span[0] > 1.8 * width:
        v, u = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
        xy = np.median(camera.unproject(u, v, depth[v, u])[:, :2], axis=0)
    warnings = []
    if x == 0 or y == 0 or r == rgb.shape[1] or b == rgb.shape[0]:
        warnings.append("clipped_mask")
    info = {
        "mask_xyxy": list(item.box),
        "score": float(item.score),
        "depth_points": count,
        "visible_z_m": [low, high],
        "visible_span_xy_m": span.tolist(),
        "warnings": warnings,
    }
    return Observation(
        name, item, xy, span, yaw, low, high, width, tuple(np.median(rgb[mask], axis=0)), info
    )


def _duplicate(a, b):
    if a.item.reference or b.item.reference:
        return False
    labels = {a.label, b.label}
    if labels == {"kitchen island", "cabinet"}:
        # An island can have a cabinet front. Collapse only near-identical masks.
        shared = np.count_nonzero(a.item.mask & b.item.mask)
        return shared > 0.90 * np.count_nonzero(a.item.mask | b.item.mask)
    if "countertop" in labels and labels.intersection({"dining table", "table"}):
        # The table's top can also be detected separately as a worktop.
        top, table = (a, b) if a.label == "countertop" else (b, a)
        return (
            abs(top.high - table.high) < 0.10
            and np.linalg.norm(top.xy - table.xy) < 0.25
            and np.count_nonzero(top.item.mask & table.item.mask) > 0.85 * top.item.mask.sum()
        )
    island = labels == {"kitchen island", "dining table"}
    if labels == {"kitchen island", "countertop"}:
        # A worktop can be detected independently from the island beneath it.
        # Keep separate counters behind the island even if they overlap in 2D.
        island = np.linalg.norm(a.xy - b.xy) < 0.5 and abs(a.high - b.high) < 0.2
    if not (island or labels <= {"chair", "stool"} or a.label == b.label):
        return False
    x, y, r, t = a.item.box
    u, v, s, h = b.item.box
    shared = max(0, min(r, s) - max(x, u)) * max(0, min(t, h) - max(y, v))
    return shared > (0.50 if island else 0.76) * min((r - x) * (t - y), (s - u) * (h - v))


def _choose(o, rgb, matcher):
    if o.item.reference:
        return o.item.reference
    choices = DESIGNS.get(o.label, "").split()
    if matcher is None or not choices:
        return choices[0] if choices else None
    names = set(choices).intersection(matcher.names)
    if o.label in FAMILIES:
        names.update(matcher.candidates(family=FAMILIES[o.label]))
    if len(names) < 2:
        return next(iter(names), None)
    x, y, right, bottom = o.item.box
    if min(right - x, bottom - y) < 3 or o.item.mask.all():
        return next((n for n in choices if n in names), min(names))
    size = [o.width, max(0.45 * o.width, min(o.width, o.span[1])), o.height]
    best = matcher.rank(rgb, mask=o.item.mask, candidates=names, size_m=size, limit=1)[0]
    o.info.update(similarity=best.score, candidates=len(names))
    return best.name


def _blocks(label, w, d, h, color, levels=()):
    """Fit a static assembly to the observation, with separate contact parts."""
    finish = ra.Finish(color)
    trim = ra.Finish(tuple(np.asarray(color) * 0.65))
    parts = []

    def part(name, x, y, z, width, depth, height, surface=finish):
        parts.append(ra.Part(name, (x, y, z), (width, depth, height), surface))

    t = min(0.018, w / 10, d / 10, h / 6)
    if label in ("sink", "kitchen trash can"):
        part("bottom", 0, 0, t / 2, w, d, t, trim)
        for sign, side in ((1, "right"), (-1, "left")):
            part(side, sign * (w - t) / 2, 0, (h + t) / 2, t, d, h - t)
            part("rim_" + side, 0, sign * (d - t) / 2, (h + t) / 2, w - 2 * t, t, h - t)
    elif label == "stove":
        part("hob", 0, 0, h * 0.4, w, d, h * 0.8)
        for i in range(4):
            part(
                f"burner_{i}",
                (-1) ** i * w / 4,
                (-1) ** (i // 2) * d / 4,
                h * 0.9,
                w * 0.3,
                d * 0.3,
                h * 0.2,
                trim,
            )
    elif levels:
        part("back", 0, (d - t) / 2, h / 2, w, t, h, trim)
        for sign, side in ((1, "right"), (-1, "left")):
            part(side, sign * (w - t) / 2, -t / 2, h / 2, t, d - t, h)
        for i, z in enumerate((*levels, h)):
            part(f"shelf_{i}", 0, -t / 2, z - t / 2, w - 2 * t, d - t, t)
    else:
        top = min(0.04, h / 8)
        part("top", 0, 0, h - top / 2, w, d, top)
        part("body", 0, t / 2, (h - top) / 2, w, d - t, h - top, trim)
        count = max(1, round(w / 0.44))
        for i in range(count):
            x = w * ((i + 0.5) / count - 0.5)
            part(f"door_{i}", x, (t - d) / 2, (h - top) / 2, w / count * 0.98, t, (h - top) * 0.98)
    return ra.ggg.dumps(ra.Asset("fitted_fixture", tuple(parts)), inline=True)


def _node(o, data, xy, base, yaw, kind, role="object"):
    o.info.update(geometry=kind, size_m=np.ptp(ra.ggg.loads(data).bounds, axis=0).tolist())
    return Node.aligned(
        o.name, o.label, data, (*xy, base), yaw, role=o.item.role or role, evidence=o.info
    )


def _layout(kept, camera, depth, rgb, yaw, evidence):
    """Fit candidate furniture runs, scoring their projections in the source camera."""
    from .validation import validate

    if not any(o.label in STRUCTURE for o in kept):
        return [], [], yaw
    if "room_yaw_rad" in evidence:
        fixed = evidence["room_yaw_rad"]
        return _fixtures(kept, fixed, camera, depth, refine=True) + (fixed,)
    measured = room_yaw(rgb, camera, yaw)
    candidates = [measured]
    if evidence.get("depth") == "monocular" and sum(o.label == "cabinet" for o in kept) >= 2:
        # Depth PCA and image lines can be biased by different faces of a corner.
        candidates.extend([yaw, 0, measured - 0.08, measured + 0.08])
    best = None
    for angle in dict.fromkeys(candidates):
        trial = [replace(o, info=o.info.copy()) for o in kept]
        nodes, surfaces = _fixtures(
            trial, angle, camera, depth, refine=evidence.get("depth") == "monocular"
        )
        if not nodes:
            continue
        quality = 0
        for node in nodes:
            score = agreement(camera, node, evidence["image_size"])
            if score is not None:
                quality += score - 0.18
        if len(candidates) > 1:
            quality -= 1.2 * len(validate(Scene(camera, nodes))["issues"])
        if best is None or quality > best[0]:
            best = (quality, angle, nodes, surfaces, trial)
    if best is None:
        return _fixtures(kept, measured, camera, depth) + (measured,)
    _, angle, nodes, surfaces, trial = best
    for o, new in zip(kept, trial, strict=True):
        o.info = new.info
    return nodes, surfaces, angle


def _fixtures(observations, yaw, camera, depth, *, refine=False):
    """Fit separate perpendicular runs instead of flattening the room into one wall."""
    groups = {0: [], 1: [], -1: []}
    for o in observations:
        if o.label not in STRUCTURE or o.item.reference:
            continue
        run = 0
        if o.label in ("cabinet", "kitchen shelf", "countertop"):
            along, _ = o.xy @ _axes(yaw)
            if abs(np.cos(o.yaw - yaw)) < 0.65 and o.span[0] > 1.4 * o.span[1]:
                run = -1 if along > 0 else 1
        groups[run].append(o)
    # A close side bank can present an end panel parallel to the back wall.
    rear = [(o.xy @ _axes(yaw))[1] for o in groups[0] if o.label == "cabinet" and o.low > 0.65]
    for o in list(groups[0]):
        if o.label != "cabinet" or o.low <= 0.65 or len(rear) < 2:
            continue
        x, y = o.xy @ _axes(yaw)
        side = -1 if x > 0 else 1
        if np.median(rear) - y > 0.85 and groups[side]:
            groups[0] = [a for a in groups[0] if a is not o]
            groups[side].append(o)
    planes = {}
    for run, fixtures in groups.items():
        rear = [
            (o.xy @ _axes(yaw + run * np.pi / 2))[1] + 0.32
            for o in fixtures
            if o.label == "cabinet" and o.low > 0.65
        ]
        if rear:
            planes[run] = float(np.median(rear))
    nodes, surfaces = [], []
    for run, fixtures in groups.items():
        if not fixtures:
            continue
        fitted, tops = _run(
            observations, fixtures, yaw + run * np.pi / 2, camera, depth, run, planes, refine
        )
        nodes.extend(fitted)
        surfaces.extend(tops)
    # A narrow side panel sometimes becomes a second full-depth cupboard in
    # the perpendicular run. Retain its mask for review before seating objects.
    cabinets = [n for n in nodes if n.label == "cabinet"]
    for node in cabinets:
        x, y, right, bottom = node.evidence["mask_xyxy"]
        if bottom - y < 3 * (right - x):
            continue
        bounds = box(node.place)
        for other in cabinets:
            if other not in nodes or abs(np.cos(node.yaw - other.yaw)) > 0.01:
                continue
            if other.evidence["score"] <= node.evidence["score"]:
                continue
            if min(bounds.overlap(box(other.place))) > 0.10:
                node.evidence["review"] = "overlapping_cabinet"
                nodes.remove(node)
                surfaces = [s for s in surfaces if s[0] != node.name]
                break
    # The short end of a return counter can get assigned to the other run.
    # Seat the slab on the nearest matching cabinet before placing its contents.
    bases = [box(n.place) for n in nodes if n.label == "cabinet" and box(n.place).bottom < 0.01]
    for i, slab in enumerate(nodes):
        if slab.label != "countertop":
            continue
        bounds = box(slab.place)
        seats = [
            b.top
            for b in bases
            if b.contains_xy(bounds.center) and abs(b.top - bounds.bottom) < 0.04
        ]
        if seats and bounds.bottom > 0.5:
            dz = min(seats, key=lambda z: abs(z - bounds.bottom)) - bounds.bottom
            if abs(dz) > 0.003:
                nodes[i] = replace(slab, translation=tuple(np.array(slab.translation) + [0, 0, dz]))
                surfaces = [
                    (name, box(nodes[i].place), z + dz, hob)
                    if name == slab.name
                    else (name, b, z, hob)
                    for name, b, z, hob in surfaces
                ]
    # A thin shelf prompt can duplicate a cabinet's trim.
    cabinets = [box(n.place) for n in nodes if n.label == "cabinet"]
    for n in list(nodes):
        if n.label == "kitchen shelf" and any(
            min(box(n.place).overlap(b)) > 0.003 for b in cabinets
        ):
            nodes.remove(n)
            surfaces = [s for s in surfaces if s[0] != n.name]
            n.evidence["review"] = "overlapping_cabinet"
    return nodes, surfaces


def _run(observations, fixtures, yaw, camera, depth_map, run, planes, refine):
    """Fit parallel cabinet fronts to a common back plane and infer shelf heights."""
    axes = _axes(yaw)
    upper = [o for o in fixtures if o.label == "cabinet" and o.low > 0.65]
    back = np.median([(o.xy @ axes)[1] + 0.32 for o in upper]) if upper else None
    counters = [o for o in fixtures if o.label == "countertop" and o.high > 0.2]
    nodes, surfaces = [], []
    levels_by_name = {
        o.name: slab_height(o, camera, axes, back) if refine else o.high for o in counters
    }
    intervals = []
    for o in fixtures:
        angle = yaw
        x, y = o.xy @ axes
        w = max(0.12, min(o.span[0], o.width * 1.3))
        base = 0.0
        h = max(0.1, o.high)
        levels = []
        if o.label == "cabinet":
            if o.low > 0.65 and abs(back - y - 0.32) > 0.75:
                o.info["review"] = "no_nearby_wall"
                continue
            d = 0.32 if o.low > 0.65 else 0.60
            if back is not None and abs(back - y - d) < 0.85:
                face = cabinet_face(o, camera, yaw, back - d)
                if face:
                    x, w = face
            elif run:
                w = o.span[0]
            if o.low > 0.65:
                base, h = o.low, max(0.12, o.height)
                # An open cabinet contains rows of individually detected dishes.
                left_edge, t, r, b = o.item.box
                bottoms = []
                for child in observations:
                    if child.label not in {"bottle", "cup", "mug", "bowl", "plate", "jar", "pot"}:
                        continue
                    a, _, c, f = child.item.box
                    if (
                        left_edge < (a + c) / 2 < r
                        and t < f <= b
                        and base - 0.06 < child.low < base + h - 0.08
                    ):
                        bottoms.append(max(0.02, child.low - base))
                if len(bottoms) >= 2:
                    for z in sorted([0.02, *bottoms]):
                        if not levels or z - levels[-1] > 0.11:
                            levels.append(z)
            # A base cupboard and the slab above it share a contact plane.
            # Use the nearest local worktop rather than averaging separate runs.
            tops = [
                (top.xy @ axes, levels_by_name[top.name])
                for top in counters
                if o.low <= 0.65
                and abs(top.high - h) < 0.25
                and abs((top.xy @ axes)[0] - x) < (w + top.width) / 2
                and abs((top.xy @ axes)[1] - y) < 0.8
            ]
            if tops:
                center, level = min(tops, key=lambda pair: np.linalg.norm(pair[0] - [x, y]))
                h = level - 0.04
                y = back - d / 2 if back is not None and abs(back - center[1]) < 1 else center[1]
            else:
                y = back - d / 2 if back is not None and abs(back - y - d) < 0.75 else y + d / 2
            for left, right, low, high, depth, thickness in intervals:
                if abs(y - depth) >= (d + thickness) / 2:
                    continue
                if min(high, base + h) - max(low, base) > 0.003:
                    if left < x < right:
                        o.info["review"] = "overlapping_cabinet"
                        break
                    if x - w / 2 < right <= x:
                        x, w = (x + w / 2 + right) / 2, x + w / 2 - right
                    elif x <= left < x + w / 2:
                        x, w = (x - w / 2 + left) / 2, left - x + w / 2
            if "review" in o.info:
                continue
            intervals.append((x - w / 2, x + w / 2, base, base + h, y, d))
        elif o.label in ("countertop", "kitchen shelf"):
            if o.high <= 0.2:
                o.info["review"] = "coincident_with_ground"
                continue
            d = 0.64 if o.label == "countertop" else 0.28
            if o.label == "kitchen shelf" and back is not None and abs(back - y) > 1:
                o.info["review"] = "no_nearby_wall"
                continue
            have_base = any(
                other.label in {"cabinet", "dishwasher", "oven"}
                and other.low <= 0.65
                and abs((other.xy @ axes)[0] - x) < (w + other.width) / 2
                and abs((other.xy @ axes)[1] - y) < 0.8
                for other in observations
            )
            if o.label == "kitchen shelf" or have_base:
                base, h = levels_by_name.get(o.name, h) - 0.04, 0.04
            if back is not None and abs(back - y) < 1:
                y = back - d / 2
        else:
            d = np.clip(o.span[1], 0.65, 1.05)
            if o.label == "kitchen island":
                y += max(0, d - 0.5 * o.span[1]) / 2
        design = None
        center = axes @ [x, y]
        if o.label in ("table", "dining table", "kitchen island"):
            fit = fit_top(o, depth_map, camera, yaw)
            if fit is not None:
                center, (w, d), angle, level = fit
                h = max(0.1, level)
                o.info["surface_fit"] = "horizontal_mask"
            design = "table" if o.label != "kitchen island" else "prep_island_1280mm"
            data = ra.ggg.dumps(fixed_design(design, (w, d, h), o.color), inline=True)
        elif o.label == "countertop" and not base and (case := storage(w, d, h - 0.04, o.color)):
            design = "cabinet"
            top = ra.Part(
                "worktop",
                (0, float(case.bounds.mean(0)[1]), h - 0.02),
                (w, d, 0.04),
                ra.Finish(o.color),
                bevel=0.004,
            )
            data = ra.ggg.dumps(
                ra.Asset("countertop", (*case.parts, top), case.joints), inline=True
            )
        elif o.label == "cabinet" and not levels and (case := storage(w, d, h, o.color)):
            design = "cabinet"
            data = ra.ggg.dumps(case, inline=True)
        elif o.label in ("countertop", "kitchen shelf") and base > 0:
            data = _proxy((w, d, h), o.color, True)
        else:
            data = _blocks(o.label, w, d, h, o.color, levels)
        if levels:
            o.info["shelf_tops_m"] = [*levels, h]
        if design:
            o.info.update(design=design)
        node = _node(
            o, data, center, base, angle, "catalog" if design else "fitted_blocks", "support"
        )
        nodes.append(node)
        bounds = box(node.place)
        for z in [*levels, h]:
            surfaces.append((node.name, bounds, base + z, False))
    if upper and nodes:
        # This is an inferred support for wall cupboards, never a detector hit.
        edges = [
            ((n.translation[:2] @ axes)[0], box(n.place).half[0])
            for n in nodes
            if n.label == "cabinet"
        ]
        if not edges:
            return nodes, surfaces
        left, right = min(x - w for x, w in edges) - 0.1, max(x + w for x, w in edges) + 0.1
        if run == 0:
            left = -planes[1] if 1 in planes else left - 0.7
            right = planes[-1] if -1 in planes else right + 0.7
        elif 0 in planes:
            if run == 1:
                right = planes[0]
                left -= 0.5
            else:
                left = -planes[0]
                right += 0.5
        if right - left < 0.10:
            return nodes, surfaces
        height = max(2.65, max(o.high for o in upper) + 0.1)
        wall = ra.ggg.dumps(
            fixed_design("plain_wall", (right - left, 0.04, height), (218, 213, 201)), inline=True
        )
        wall_name = {0: "inferred_wall", 1: "left_wall", -1: "right_wall"}[run]
        while any(o.name == wall_name for o in observations):
            wall_name += "_"
        nodes.append(
            Node.aligned(
                wall_name,
                {0: "back wall", 1: "left wall", -1: "right wall"}[run],
                wall,
                (*(axes @ [(left + right) / 2, back + 0.02]), 0),
                yaw,
                role="wall",
                evidence={"geometry": "inferred", "design": "plain_wall"},
            )
        )
    return nodes, surfaces


def _shelf_limits(half, radius):
    """Clear the side and back panels. Only the open front permits overhang."""
    margin = half[:2] - radius - 0.019
    lower = -margin
    # If depth is tight, move just far enough forward to clear the back panel.
    if margin[1] < 0:
        lower[1] = max(lower[1] - 0.06, margin[1])
    return lower, margin


def _seat(o, xy, yaw, surfaces, size, occupied, snap):
    """Find a nearby free footprint on the observed support, with bounded corrections."""
    half = np.array(size) / 2
    rotation = _axes(yaw)
    choices = []
    # Try a small neighbourhood around the nearest admissible centre. Restrict
    # the search to surfaces consistent with both observed elevation and XY.
    steps = 13 if o.label in {"chair", "stool"} else 6
    offsets = np.arange(-steps, steps + 1) * 0.04
    trials = np.stack(np.meshgrid(offsets, offsets), axis=-1).reshape(-1, 2)
    if o.label in FLOOR or o.low <= min(snap, 0.12):
        choices.append(("ground", 0.0, xy + trials, False))
    else:
        for name, bounds, top, hob in surfaces:
            if hob and o.label not in {"pan", "pot", "kettle"}:
                continue
            if abs(o.low - top) > snap:
                continue
            delta = (xy - bounds.center[:2]) @ bounds.rotation
            if o.label == "stove" or hob:
                delta = np.zeros(2)
            if o.label == "sink":
                # Leave a strip for a faucet behind the basin.
                delta[1] = -0.12
            radius = half[:2] @ np.abs(rotation.T @ bounds.rotation)
            if top < bounds.top - 1e-6:
                ceiling = min(z for key, _, z, _ in surfaces if key == name and z > top)
                lower, upper = _shelf_limits(bounds.half, radius)
                if np.any(lower > upper) or top + size[2] > ceiling - 0.019:
                    continue
            else:
                margin = bounds.half[:2] - radius - 0.019
                if np.any(margin < -0.06):
                    continue
                upper = np.maximum(0, margin)
                lower = -upper
            local = np.clip(delta, lower, upper) + trials
            local = local[((local >= lower - 1e-6) & (local <= upper + 1e-6)).all(axis=1)]
            if o.label == "sink":
                local = local[local[:, 1] <= -0.08]
            choices.append((name, top, bounds.center[:2] + local @ bounds.rotation.T, hob))
    best = None
    for parent, z, centers, hob in choices:
        distance = np.linalg.norm(centers - xy, axis=1)
        valid = distance <= (
            0.56 if o.label in {"chair", "stool"} else 0.28 if parent == "ground" else 0.42
        )
        # Vectorized separating-axis tests against already placed objects.
        for name, other in occupied.items():
            if name == parent or other.bottom >= z + size[2] - 0.001 or other.top <= z + 0.001:
                continue
            axes = np.column_stack((rotation, other.rotation))
            clearance = half[:2] @ abs(rotation.T @ axes) + other.half[:2] @ abs(
                other.rotation.T @ axes
            )
            valid &= (abs((centers - other.center[:2]) @ axes) >= clearance + 0.002).any(axis=1)
        if not valid.any():
            continue
        if parent != "ground" and (o.label == "stove" or hob):
            distance = distance + 2 * np.linalg.norm(centers - occupied[parent].center[:2], axis=1)
        i = np.argmin(np.where(valid, distance, np.inf))
        cost = distance[i] + 2 * abs(o.low - z)

        if best is None or cost < best[0]:
            best = cost, centers[i], z, parent
    if best is None:
        o.info["review"] = "no_clear_placement" if choices else "unverified_support"
        return xy, max(0.0, o.low)
    _, center, z, parent = best
    o.info.update(support=parent, support_shift_m=float(np.linalg.norm(center - xy)))
    return center, z


def _object(o, rgb, matcher, yaw, surfaces, occupied, snap):
    name = _choose(o, rgb, matcher)
    label = o.label
    if label == "stove" and not o.item.reference and o.height < 0.14:
        name = "induction_hob"
    if o.info.get("seating") and not o.item.reference:
        name = o.info["seating"]
    xy = o.xy.copy()
    if name:
        asset = catalog_model(name)
        native = np.ptp(asset.bounds, axis=0)
        ratio = (
            o.height / native[2]
            if label in APPLIANCES | FLOOR
            else max(o.width, o.height) / max(native)
        )
        if label == "dishwasher":
            for _, bounds, _, _ in surfaces:
                if 0.5 < bounds.bottom < 1.1 and bounds.contains_xy(xy, pad=0.15):
                    ratio = min(ratio, (bounds.bottom - 0.005) / native[2])
        if label == "stove":
            # Match the cooktop footprint to the nearby appliance or work surface.
            supports = [
                b
                for _, b, z, _ in surfaces
                if abs(o.low - z) <= snap and b.contains_xy(xy, pad=0.2)
            ]
            if supports:
                host = min(supports, key=lambda b: np.linalg.norm(xy - b.center[:2]))
                ratio = min(ratio, (2 * min(host.half[:2]) - 0.04) / max(native[:2]))
        factor = float(np.clip(ratio, 0.70, 1.35))
        if factor != ratio:
            o.info["warnings"].append("scale_limited")
        # Keep the native drive inertia for the powered espresso machine.
        if asset.fidelity == "L3" or o.item.reference or name == "espresso_machine":
            factor = 1.0
        else:
            asset = ra.customize(asset, scale=factor, color=o.color)
        data = ra.ggg.dumps(asset, inline=True)
        size = np.ptp(asset.bounds, axis=0)
        o.info.update(design=name, scale=factor)
        kind = "catalog"
    elif label in {"sink", "stove", "kitchen trash can"}:
        size = {
            "sink": (max(0.26, o.width), 0.32, 0.065),
            "stove": (max(0.35, o.width), 0.40, 0.03),
            "kitchen trash can": (o.width, o.width, o.height),
        }[label]
        data = _blocks(label, *size, o.color)
        kind = "fitted_blocks"
    else:
        size = (o.width, float(np.clip(o.span[1], 0.25 * o.width, o.width)), o.height)
        data = _proxy(size, o.color, False)
        kind = "box_proxy"
    if label in APPLIANCES and not o.item.reference:
        if abs(np.cos(o.yaw - yaw)) < 0.707:
            yaw += -np.sign((xy @ _axes(yaw))[0]) * np.pi / 2
        xy += _axes(yaw)[:, 1] * max(0, size[1] - o.span[1]) / 2
    xy, base = _seat(o, xy, yaw, surfaces, size, occupied, snap)
    role = "container" if label in {"bowl", "cup", "mug", "sink", "kitchen trash can"} else "object"
    return _node(o, data, xy, base, yaw, kind, role)


def assemble(camera, depth, rgb, items, names, evidence, matcher):
    camera, depth = room_scale(camera, depth, items, evidence)
    observations = []
    for name, item in zip(names, items, strict=True):
        try:
            observations.append(_observe(name, item, rgb, depth, camera))
        except ValueError as exc:
            if str(exc) not in {"insufficient_depth", "insufficient_depth_inliers"}:
                raise
            evidence["skipped"].append({"name": name, "label": item.label, "reason": str(exc)})

    def priority(o):
        # Prefer a complete cabinet over a single door at similar confidence.
        score = o.item.score
        if o.label == "cabinet":
            score += 0.02 * np.log(o.width)
        return o.label == "kitchen island", score

    kept = []
    for o in sorted(observations, key=priority, reverse=True):
        duplicate = next((other for other in kept if _duplicate(o, other)), None)
        if duplicate:
            evidence["skipped"].append(
                {"name": o.name, "label": o.label, "reason": "duplicate", "target": duplicate.name}
            )
        else:
            kept.append(o)
    if not kept:
        raise ValueError("No kitchen detections with sufficient depth")
    angles = [o.yaw for o in kept if o.label in STRUCTURE | APPLIANCES]
    yaw = float(np.angle(np.mean(np.exp(4j * np.array(angles)))) / 4) if angles else 0.0
    nodes, surfaces, yaw = _layout(kept, camera, depth, rgb, yaw, evidence)
    for o in kept:
        if o.label == "chair" and any(
            n.label == "kitchen island" and box(n.place).contains_xy(o.xy, pad=0.9) for n in nodes
        ):
            o.info["seating"] = "counter_stool"
    occupied = {n.name: box(n.place) for n in nodes}

    def review(o):
        evidence["skipped"].append({"name": o.name, "label": o.label, "reason": o.info["review"]})

    for o in sorted(
        kept,
        key=lambda a: (
            a.label not in FLOOR,
            a.label not in APPLIANCES,
            a.label not in {"sink", "stove"},
            a.label != "faucet",
        ),
    ):
        if o.name in occupied:
            continue
        if "review" in o.info:
            review(o)
            continue
        node = _object(o, rgb, matcher, yaw, surfaces, occupied, evidence["snap_m"])
        if "review" in o.info:
            review(o)
            continue
        nodes.append(node)
        occupied[o.name] = box(node.place)
        if o.label in APPLIANCES or (o.label == "stove" and o.info.get("support") != "ground"):
            bounds = box(node.place)
            surfaces.append((o.name, bounds, bounds.top, o.label == "stove"))
    if not nodes:
        raise ValueError(
            "No supported placements. Check the floor plane or supply a wider kitchen view"
        )
    evidence.update(
        placement="kitchen",
        room_yaw_rad=yaw,
        detections=len(items),
        scale_source="sensor"
        if evidence["depth"] == "provided"
        else "anchored"
        if evidence["height"] == "supplied"
        or "measured_distances" in evidence
        or "depth_anchors" in evidence
        else "estimated",
    )
    for node in nodes:
        match = agreement(camera, node, evidence["image_size"])
        if match is not None:
            node.evidence["projection_iou"] = match
    nodes.extend(undercounter_bays(tuple(nodes), camera, depth, rgb))
    scene = Scene(camera, tuple(nodes), evidence)
    by_name = {n.name: n for n in nodes}
    for edge in scene.relations():
        if edge["relation"] in ("on", "mounted_candidate"):
            by_name[edge["subject"]].evidence.setdefault("support", edge["object"])
    return scene


def preview_meshes(nodes):
    """Yield one closed-pose mesh per distinct native asset."""
    seen = set()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "asset.glb"
        for node in nodes:
            key = sha256(node.record).hexdigest()
            if key not in seen:
                seen.add(key)
                ra.export(node.place.asset, path)
                yield key, path.read_bytes()


def write_previews(root, scene):
    """Cache native closed-pose GLBs for Studio without replacing jointed GGG models."""
    previews = {}
    for key, raw in preview_meshes(scene.nodes):
        digest = sha256(raw).hexdigest()
        (root / "assets" / (digest + ".glb")).write_bytes(raw)
        previews[key] = digest
    (root / "studio-models.json").write_text(json.dumps(previews, indent=2) + "\n")

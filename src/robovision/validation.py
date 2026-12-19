"""Collision and support checks with an optional independent RoboPhysics rollout."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import roboassets as ra
from roboassets.solids import body_frame
from scipy.spatial import ConvexHull

from .spatial import box


def _shapes(place):
    if place.asset.compound:
        return [box(place, p) for p in place.asset.parts if p.visible]
    return [box(place, p) for p in place.asset.parts if p.collision]


def _patch(a, b):
    """Intersect the XY projections of two contact boxes by clipping four sides."""
    points = (
        np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * a.half[:2]
    ) @ a.rotation.T + a.center[:2]
    for axis in (0, 1):
        for sign in (-1, 1):
            if not len(points):
                return []
            d = (points - b.center[:2]) @ b.rotation[:, axis] * sign - b.half[axis]
            clipped = []
            for i, x in enumerate(points):
                if (d[i - 1] > 0) != (d[i] > 0):
                    clipped.append(x + (points[i - 1] - x) * d[i] / (d[i] - d[i - 1]))
                if d[i] <= 0:
                    clipped.append(x)
            points = np.asarray(clipped)
    return points


def shared_volume(a, b):
    """Fraction of the smaller disjoint box proxy occupied by the other proxy."""
    left, right = _shapes(a), _shapes(b)
    smaller = min(sum(8 * np.prod(shape.half) for shape in group) for group in (left, right))
    if smaller <= 0:
        return 0.0
    overlap = 0.0
    for x in left:
        for y in right:
            height = min(x.top, y.top) - max(x.bottom, y.bottom)
            if height <= 0 or x.separation(y)[0] <= 0:
                continue
            patch = _patch(x, y)
            if len(patch) < 3:
                continue
            u, v = (np.asarray(patch) - x.center[:2]).T
            area = abs(u @ np.roll(v, 1) - v @ np.roll(u, 1)) * 0.5
            overlap += height * area
    return float(min(overlap / smaller, 1))


def _support_center(place):
    if not place.asset.movable and place.asset.joints:
        # A fixed mechanism mounts at its base. A projecting spout or lever
        # can put the centre of its envelope well outside this footprint.
        shapes = _shapes(place)
        bottom = min(part.bottom for part in shapes)
        base = [part for part in shapes if part.bottom <= bottom + 1e-6]
        rotation = place.root[:3, :3]
        lo = np.min([part.center @ rotation - part.half for part in base], axis=0)
        hi = np.max([part.center @ rotation + part.half for part in base], axis=0)
        return rotation @ ((lo + hi) / 2)
    if not place.asset.movable:
        return box(place).center
    principal, _ = body_frame(place.asset)
    return (place.root @ principal)[:3, 3]


def _balance_shifts(place, others, tolerance=0.003):
    """Move the body's mass center just inside the support polygon, then recheck contacts."""
    center = _support_center(place)[:2]
    lower = _shapes(place)
    patches = []
    for other in others:
        for base in _shapes(other):
            for foot in lower:
                if abs(foot.bottom - base.top) <= tolerance and foot.center[2] > base.center[2]:
                    patch = _patch(foot, base)
                    if len(patch) >= 3:
                        patches.extend(patch)
    if len(patches) < 3:
        return
    xy = np.asarray(patches) - center
    if np.linalg.matrix_rank(xy - xy[0]) < 2:
        return
    hull = ConvexHull(xy)
    points = xy[hull.vertices]
    edges = np.roll(points, -1, axis=0) - points
    # Project the origin on each edge, clamping to its two endpoints.
    t = -np.sum(edges * points, axis=1) / np.sum(edges * edges, axis=1)
    projections = points + edges * t.clip(0, 1)[:, None]
    nearest = projections[np.argmin(np.linalg.norm(projections, axis=1))]
    inward = points.mean(axis=0) - nearest
    inward /= max(1e-12, np.linalg.norm(inward))
    for margin in (0.003, 0.006, 0.012):
        yield np.r_[nearest + margin * inward, 0.0]


def _balanced(patches, center, tolerance):
    # A body can bridge independent support patches even if its center is
    # above empty space. The net force must lie in their convex hull.
    if len(patches) < 3:
        return False
    data = np.array(patches) - center[:2]
    if np.linalg.matrix_rank(data - data[0]) < 2:
        return False
    return bool((ConvexHull(data).equations[:, 2] <= tolerance).all())


def _probe(places, steps, tolerance):
    if not any(p.asset.movable or p.asset.joints for p in places):
        return {"status": "no_dynamic_objects", "steps": 0}, []
    if any(p.asset.fidelity == "L3" for p in places):
        return {"status": "requires_coupled_solver", "steps": 0}, []
    world = ra.make_world(places)
    initial = world.observe()
    keys = {
        p.name: (world.key(p.name + ".body", "position"), world.key(p.name + ".body", "rotation"))
        for p in places
        if p.asset.movable
    }
    starts = {n: (initial[a].copy(), initial[b].copy()) for n, (a, b) in keys.items()}
    drifts = dict.fromkeys(keys, 0.0)
    rotations = drifts.copy()
    joints = {
        p.name + "." + j.name: world.key(p.name + "." + j.name, "q")
        for p in places
        for j in p.asset.joints
    }
    joint_motion = dict.fromkeys(joints, 0.0)
    done = 0
    while done < steps:
        delta = min(10, steps - done)
        obs = world.step(steps=delta)
        done += delta
        for name, (pos, rot) in keys.items():
            start, r = starts[name]
            shift = float(np.linalg.norm(obs[pos] - start))
            angle = float(np.arccos(np.clip((np.trace(obs[rot] @ r.T) - 1) / 2, -1, 1)))
            if not np.isfinite(shift + angle):
                raise ValueError("Nonfinite body trajectory")
            drifts[name] = max(drifts[name], shift)
            rotations[name] = max(rotations[name], angle)
        for name, key in joints.items():
            value = abs(float(obs[key]))
            if not np.isfinite(value):
                raise ValueError("Nonfinite joint trajectory")
            joint_motion[name] = max(value, joint_motion[name])
    issues = [
        {"kind": "unstable", "object": n, "displacement_m": drifts[n], "rotation_rad": rotations[n]}
        for n in keys
        if drifts[n] > tolerance or rotations[n] > 0.09
    ]
    return {
        "status": "simulated",
        "steps": steps,
        "seconds": world.time,
        "peak_displacement_m": drifts,
        "peak_rotation_rad": rotations,
        "joint_travel": joint_motion,
    }, issues


def validate(scene, *, tolerance=0.003, steps=0):
    """Return review findings. Conservative oriented boxes approximate round parts."""
    if not 0 <= tolerance < np.inf or type(steps) is not int or steps < 0:
        raise ValueError("Use a nonnegative tolerance and integer step count")
    if scene.evidence.get("unanchored"):
        return {
            "ok": False,
            "issues": [{"kind": "unanchored"}],
            "simulation": {"status": "missing_support", "steps": 0},
            "tolerance_m": tolerance,
        }
    places = {p.name: p for p in scene.places}
    shapes = {n: _shapes(p) for n, p in places.items()}
    if any(not s for s in shapes.values()):
        raise ValueError("Each scene object needs collision geometry")
    edges = scene.relations(tolerance=tolerance)
    mounted = {e["subject"] for e in edges if e["relation"] == "mounted_candidate"}
    inside = {(e["subject"], e["object"]) for e in edges if e["relation"] == "inside"}
    bounds = {n: box(p) for n, p in places.items()}
    supported = set()
    centered = set()
    patches = {n: [] for n in places}
    issues = []
    bottoms = {n: min(b.bottom for b in parts) for n, parts in shapes.items()}
    for name, bottom in bottoms.items():
        if bottom < -tolerance:
            issues.append({"kind": "below_ground", "object": name, "penetration_m": float(-bottom)})
        if bottom <= tolerance:
            supported.add(name)
            centered.add(name)
    for a, b in combinations(places, 2):
        if min(bounds[a].overlap(bounds[b])) < -tolerance:
            continue
        for child, parent in ((a, b), (b, a)):
            radial = places[parent].asset.radial
            if (child, parent) in inside and radial and radial.capacity:
                floor = bounds[parent].bottom + radial.sections[0][0]
                if abs(bottoms[child] - floor) <= tolerance:
                    supported.add(child)
                    centered.add(child)
                break
        else:
            deepest = 0.0
            for left in shapes[a]:
                for right in shapes[b]:
                    overlap, z = left.overlap(right)
                    if overlap <= 0:
                        continue
                    deepest = max(deepest, min(overlap, z))
                    for name, top, base in ((a, left, right), (b, right, left)):
                        if (
                            abs(top.bottom - base.top) <= tolerance
                            and top.center[2] > base.center[2]
                        ):
                            supported.add(name)
                            patches[name].extend(_patch(top, base))
            if deepest > tolerance:
                issues.append(
                    {"kind": "intersection", "object": a, "other": b, "penetration_m": deepest}
                )
    for name in places:
        if name in mounted:
            continue
        if patches[name]:
            center = _support_center(places[name])
            if _balanced(patches[name], center, tolerance):
                centered.add(name)
        if name not in supported:
            issues.append({"kind": "unsupported", "object": name})
        elif name not in centered:
            issues.append({"kind": "overhang", "object": name})
    simulation = {"status": "not_requested", "steps": 0}
    if steps:
        simulation, extra = _probe(tuple(places.values()), steps, tolerance)
        issues.extend(extra)
        if simulation["status"] == "requires_coupled_solver":
            issues.append({"kind": "incomplete_simulation"})
    return {"ok": not issues, "issues": issues, "simulation": simulation, "tolerance_m": tolerance}


def _compound_shifts(a, b):
    """Find the first collision-free offset along each local horizontal axis."""
    left, right = _shapes(a), _shapes(b)
    axes = np.column_stack((left[0].rotation, right[0].rotation))
    # For each vertically overlapping pair, the four separating-axis tests
    # bound an interval of translations that leave the pair intersecting.
    pairs = [(x, y) for x in left for y in right if min(x.top, y.top) > max(x.bottom, y.bottom)]
    if not pairs:
        return
    distances = np.array([x.center[:2] - y.center[:2] for x, y in pairs]) @ axes
    widths = np.array(
        [
            x.half[:2] @ abs(x.rotation.T @ axes) + y.half[:2] @ abs(y.rotation.T @ axes)
            for x, y in pairs
        ]
    )
    candidates = []
    angles = np.arange(16) * np.pi / 8
    radial = np.column_stack((np.cos(angles), np.sin(angles)))
    for direction in np.unique(np.vstack([axes.T, -axes.T, radial]).round(12), axis=0):
        rates = direction @ axes
        moving = abs(rates) > 1e-9
        possible = (abs(distances[:, ~moving]) < widths[:, ~moving]).all(1)
        if not possible.any():
            continue
        d, w = distances[possible][:, moving], widths[possible][:, moving]
        lo = -d / rates[moving] - w / abs(rates[moving])
        hi = -d / rates[moving] + w / abs(rates[moving])
        start, end = lo.max(1), hi.min(1)
        shift = 0.0
        for idx in np.argsort(start):
            if start[idx] > shift:
                break
            if end[idx] > shift:
                shift = float(end[idx]) + 0.0001
        if shift > 0:
            candidates.append(shift * direction)
    yield from sorted(candidates, key=np.linalg.norm)


def _corrections(scene, issues):
    nodes = {n.name: n for n in scene.nodes}
    boxes = {n.name: box(n.place) for n in scene.nodes}

    def movable(name):
        return nodes[name].role not in {"wall", "support"} and nodes[name].place.asset.movable

    for issue in issues:
        name = issue["object"]
        item = boxes[name]
        if issue["kind"] in ("unsupported", "below_ground") and movable(name):
            levels = [0.0]
            for key, other in boxes.items():
                if (
                    key != name
                    and other.center[2] < item.center[2]
                    and other.contains_xy(item.center)
                ):
                    levels.append(other.top)
            for z in sorted(levels, key=lambda z: abs(z - item.bottom)):
                yield {name: np.array([0.0, 0.0, z - item.bottom])}
        elif issue["kind"] == "overhang" and movable(name):
            others = [n.place for n in scene.nodes if n.name != name]
            for shift in _balance_shifts(nodes[name].place, others):
                yield {name: shift}
        elif issue["kind"] == "intersection":
            key = issue["other"]
            depth, axis = item.separation(boxes[key])
            if depth <= 0:
                continue
            delta = np.r_[axis * (depth + 0.0001), 0.0]
            if movable(name) and movable(key):
                yield {name: delta / 2, key: -delta / 2}
            if movable(name):
                yield {name: delta}
            if movable(key):
                yield {key: -delta}
            a, b = nodes[name].place, nodes[key].place
            if a.asset.compound or b.asset.compound:
                for shift in _compound_shifts(a, b):
                    delta = np.r_[shift, 0.0]
                    if movable(name) and movable(key):
                        for share in (0.5, 0.25, 0.75, 0.1, 0.9):
                            yield {name: delta * share, key: -delta * (1 - share)}
                    if movable(name):
                        yield {name: delta}
                    if movable(key):
                        yield {key: -delta}


def _joint_offsets(scene, issues, start, limit):
    """Project nearby boxes together, keeping previously clear pairs separated."""
    nodes = {n.name: n for n in scene.nodes}
    places = {p.name: p for p in scene.places}
    bounds = {name: box(place) for name, place in places.items()}
    active = {
        key
        for key, place in places.items()
        if nodes[key].role not in {"support", "wall"} and place.asset.movable
    }
    contacts = {(i["object"], i["other"]) for i in issues if i["kind"] == "intersection"}
    if not contacts or not active:
        return
    constraints = []
    for a, b in combinations(bounds, 2):
        movable = int(a in active) + int(b in active)
        if not movable:
            continue
        left, right = bounds[a], bounds[b]
        if min(left.top, right.top) - max(left.bottom, right.bottom) <= 0.003:
            continue
        distance, axis = left.separation(right)
        if (a, b) in contacts:
            # Leave unresolvable penetrations alone. Final acceptance checks every collider.
            if distance > 2 * limit * movable:
                continue
        elif distance > 0 or distance < -2 * limit * movable:
            continue
        constraints.append((a, b, distance + 0.0001, axis, movable))
    offsets = {key: np.zeros(3) for key in nodes}
    prior = {key: np.asarray(nodes[key].translation) - start[key] for key in active}
    for _ in range(48):
        movement = 0.0
        for a, b, gap, axis, count in constraints:
            missing = gap - axis @ (offsets[a][:2] - offsets[b][:2])
            if missing <= 1e-7:
                continue
            for key, sign in ((a, 1), (b, -1)):
                if key not in active:
                    continue
                old = offsets[key][:2].copy()
                xy = prior[key][:2] + old + axis * (sign * missing / count)
                radius = np.sqrt(max(0, limit**2 - prior[key][2] ** 2))
                xy *= min(1.0, radius * (1 - 1e-9) / max(np.linalg.norm(xy), 1e-12))
                offsets[key][:2] = xy - prior[key][:2]
                movement = max(movement, np.linalg.norm(offsets[key][:2] - old))
        if movement < 1e-7:
            break
    changes = {k: v for k, v in offsets.items() if np.linalg.norm(v) > 1e-7}
    if changes:
        yield changes


def refine(scene, *, limit=0.03, joint=False):
    """Try small rigid translations. Keep only strict subsets of the original findings."""
    if not 0 < limit < np.inf:
        raise ValueError("Use a positive displacement budget in metres")
    start = {n.name: np.array(n.translation) for n in scene.nodes}
    current = scene
    findings = validate(current)["issues"]

    def signatures(issues):
        return {(i["kind"], i["object"], i.get("other")): i.get("penetration_m", 0) for i in issues}

    def proposals():
        for offsets in _corrections(current, findings):
            yield offsets, False
        if joint:
            for offsets in _joint_offsets(current, findings, start, limit):
                yield offsets, True

    while findings:
        before = signatures(findings)
        for offsets, simultaneous in proposals():
            nodes = []
            for n in current.nodes:
                if n.name not in offsets:
                    nodes.append(n)
                    continue
                xyz = n.translation + offsets[n.name]
                shift = xyz - start[n.name]
                if np.linalg.norm(shift) > limit:
                    break
                evidence = {
                    **n.evidence,
                    "adjustment_m": shift.tolist(),
                    "initial_translation_m": start[n.name].tolist(),
                }
                nodes.append(replace(n, translation=tuple(xyz), evidence=evidence))
            if len(nodes) != len(current.nodes):
                continue
            candidate = replace(current, nodes=tuple(nodes))
            issues = validate(candidate)["issues"]
            after = signatures(issues)
            if after.keys() < before.keys() and (
                not simultaneous or all(value <= before[key] + 1e-8 for key, value in after.items())
            ):
                current, findings = candidate, issues
                break
        else:
            break
    return current

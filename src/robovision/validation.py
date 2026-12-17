"""Collision and support checks with an optional independent RoboPhysics rollout."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import roboassets as ra

from .spatial import box


def _shapes(place):
    if place.asset.compound:
        return [box(place, p) for p in place.asset.parts if p.visible]
    return [box(place, p) for p in place.asset.parts if p.collision]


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
                            center = (
                                shapes[name][0].center
                                if places[name].asset.movable and not places[name].asset.compound
                                else bounds[name].center
                            )
                            if base.contains_xy(center, tolerance):
                                centered.add(name)
            if deepest > tolerance:
                issues.append(
                    {"kind": "intersection", "object": a, "other": b, "penetration_m": deepest}
                )
    for name in places:
        if name in mounted:
            continue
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


def refine(scene, *, limit=0.03):
    """Try small rigid translations. Keep only strict subsets of the original findings."""
    if not 0 < limit < np.inf:
        raise ValueError("Use a positive displacement budget in metres")
    start = {n.name: np.array(n.translation) for n in scene.nodes}
    current = scene
    findings = validate(current)["issues"]

    def signatures(issues):
        return {(i["kind"], i["object"], i.get("other")) for i in issues}

    while findings:
        before = signatures(findings)
        for offsets in _corrections(current, findings):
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
            if signatures(issues) < before:
                current, findings = candidate, issues
                break
        else:
            break
    return current

"""Conservative hypotheses from visible masks. These are never motor commands."""

from itertools import product

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

PROMPTS = (
    "hand",
    "robot gripper",
    "cup",
    "mug",
    "bottle",
    "can",
    "plate",
    "bowl",
    "cabinet",
    "door",
    "drawer",
    "handle",
    "button",
)
FIXTURES = {
    "cabinet",
    "dishwasher",
    "refrigerator",
    "door",
    "handle",
    "button",
    "drawer",
    "wall",
    "floor",
    "desk",
    "table",
    "countertop",
    "shelf",
    "oven",
    "sink",
    "faucet",
}
PARENTS = {
    "handle": {"cup", "mug", "door", "cabinet", "drawer", "refrigerator", "dishwasher"},
    "door": {"cabinet", "refrigerator", "dishwasher", "microwave"},
    "drawer": {"cabinet", "desk"},
    "button": {"microwave", "dishwasher", "fan", "remote"},
}


def _word(entity):
    words = entity["label"].lower().replace("_", " ").split()
    return words[-1] if words else ""


def _points(pixels, depth, k):
    v, u = pixels.T
    z = depth[v, u]
    fx, fy, cx, cy = k
    valid = np.isfinite(z) & (z > 0)
    return np.column_stack(((u - cx) / fx, (v - cy) / fy, np.ones(len(u))))[valid] * z[valid, None]


def relations(nodes, obs, masks, depth, k, containers):
    words = {key: _word(nodes[key]) for key in masks}
    actors = {key for key, w in words.items() if w in {"hand", "gripper"}}
    targets = sorted(words.keys() - actors)

    outlines = {}

    def outline(key):
        if key not in outlines:
            mask = masks[key]
            outlines[key] = np.argwhere(mask & ~binary_erosion(mask))
        return outlines[key]

    for a, b in product(sorted(actors), targets):
        radius = max(2, 0.015 * min(masks[a].shape))
        left, right = (np.asarray(obs[x]["box_xyxy"]) for x in (a, b))
        if (np.maximum(left[:2], right[:2]) - np.minimum(left[2:], right[2:]) > radius).any():
            continue
        p, q = outline(a), outline(b)
        distance, idx = cKDTree(q).query(p, distance_upper_bound=radius + 1e-6)
        hit = np.isfinite(distance)
        if hit.sum() < 3 or len(np.unique(idx[hit])) < 3:
            continue
        rel = {"subject": a, "object": b, "relation": "near_image", "gap_px": float(distance.min())}
        if depth is not None and k is not None:
            # The same depth pixel cannot be evidence for two distinct surfaces.
            pp, qq = p[hit], q[np.unique(idx[hit])]
            x, y = (
                _points(pp[~masks[b][tuple(pp.T)]], depth, k),
                _points(qq[~masks[a][tuple(qq.T)]], depth, k),
            )
            if min(len(x), len(y)) < 3:
                continue
            gaps, nearest = cKDTree(y).query(x)
            if len(np.unique(nearest[gaps <= 0.025])) < 3:
                continue
            rel.update(relation="near_3d", gap_m=float(gaps.min()))
        yield rel

    for a in targets:
        if words[a] in PARENTS:
            candidates = []
            size = masks[a].sum()
            for b in targets:
                if words[b] in PARENTS[words[a]] and masks[b].sum() > size:
                    overlap = (masks[a] & masks[b]).sum() / size
                    if overlap >= 0.75:
                        candidates.append((float(overlap), -int(masks[b].sum()), b))
            if candidates:
                overlap, _, b = max(candidates)
                yield {
                    "subject": a,
                    "object": b,
                    "relation": "part_of_candidate",
                    "coverage": overlap,
                }
        point = obs[a].get("surface_world_m")
        if point is not None and a not in containers:
            for b, (inv, lo, hi) in containers.items():
                pos = (inv @ np.r_[point, 1])[:3]
                if (pos > lo).all() and (pos < hi).all():
                    yield {
                        "subject": a,
                        "object": b,
                        "relation": "inside_candidate",
                        "evidence": "surface_in_bounds",
                    }


def _event(name, pair, start, end, evidence, **fields):
    return dict(
        event=name,
        subject=pair[0],
        object=pair[1],
        start_frame=start["frame"],
        end_frame=end["frame"],
        start_s=start["time_s"],
        end_s=end["time_s"],
        evidence=evidence,
        **fields,
    )


def _inside(row, target):
    return {
        r["object"]
        for r in row["relations"]
        if r["relation"] == "inside_candidate" and r["subject"] == target
    }


def _episode(states, pair, start, end, kind, size, fixed, anchored):
    first, last = states[start], states[end]
    yield _event("contact_candidate", pair, first, last, kind)
    actor, target = pair
    if target in anchored or end - start < 2:
        return
    metric = fixed and kind == "near_3d"
    field = "surface_world_m" if metric else "center_px"
    if not metric and "stabilized_px" in first["observations"][target]:
        field = "stabilized_px"
    track = [s["observations"] for s in states[start : end + 1]]
    if not all(field in row[k] for row in track for k in pair):
        return
    a, b = (np.array([row[k][field] for row in track]) for k in pair)
    da, db = a - a[0], b - b[0]
    scale = 1 if metric else min(size)
    moved = np.linalg.norm(db, axis=1)
    together = (moved >= 0.035 * scale) & (np.linalg.norm(da - db, axis=1) <= 0.6 * moved)
    if np.count_nonzero(together) < 2:
        return
    finish = start + int(np.flatnonzero(together)[-1])
    yield _event("carry_candidate", pair, first, states[finish], field)
    if metric and (lift := np.flatnonzero(together & (db[:, 2] > 0.03))).size:
        yield _event("pick_up_candidate", pair, first, states[start + int(lift[0])], field)
    # Require two visible, separated samples. Missing depth and dropped masks aren't releases.
    rest = states[end + 1 : end + 3]
    if len(rest) < 2:
        return
    for row in rest:
        if row.get("stabilization", {}).get("status") == "reset":
            return
        current = row["observations"]
        if any(
            k not in current or current[k].get("recovered") or field not in current[k] for k in pair
        ):
            return
        if any(r["subject"] == actor and r["object"] == target for r in row["relations"]):
            return
        if row is rest[-1] and (
            np.linalg.norm(np.subtract(current[actor][field], current[target][field]))
            <= np.linalg.norm(a[-1] - b[-1]) + 0.02 * scale
        ):
            return
    yield _event("release_candidate", pair, last, rest[0], field)
    if (
        metric
        and np.linalg.norm(np.subtract(*(s["observations"][target][field] for s in rest))) <= 0.015
    ):
        for container in sorted(
            (_inside(rest[0], target) & _inside(rest[1], target)) - _inside(first, target)
        ):
            yield _event(
                "place_inside_candidate", (target, container), last, rest[1], field, actor=actor
            )


def interactions(states, size, fixed, nodes=None):
    anchored = {
        k
        for k, v in (nodes or {}).items()
        if v["type"] == "object"
        and (
            v.get("role") in ("wall", "support")
            or v.get("movable") is False
            or _word(v) in FIXTURES
        )
    }
    active = {}
    for i, row in enumerate([*states, None]):
        current = (
            {}
            if row is None
            else {
                (r["subject"], r["object"]): r["relation"]
                for r in row["relations"]
                if r["relation"] in ("near_image", "near_3d")
            }
        )
        for pair, (start, kind) in list(active.items()):
            if (
                current.get(pair) != kind
                or row.get("stabilization", {}).get("status") == "reset"
                or any(row["observations"][k].get("recovered") for k in pair)
            ):
                del active[pair]
                if i - start >= 2:
                    yield from _episode(states, pair, start, i - 1, kind, size, fixed, anchored)
        for pair, kind in current.items():
            active.setdefault(pair, (i, kind))

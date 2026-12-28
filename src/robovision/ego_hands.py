"""Humanola v2.1 metric hand tracks. A curled hand is evidence of motion, not contact."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

SIDES = ("left", "right")
# Project a palm landmark onto robot axes (forward, left, up), preserving handedness.
AXES = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
LANDMARKS = {0: "wrist", 5: "index_mcp", 9: "middle_mcp", 13: "ring_mcp", 17: "pinky_mcp"}


def manifest(root):
    meta = Path(root) / "meta"
    info = json.loads((meta / "info.json").read_text())
    frame = info["coordinate_frame"]
    names = info["features"]["observation.state"]["names"]
    if (
        info["robot_type"] != "human_egocentric"
        or info["fps"] != 30
        or (frame["world_up"], frame["units"]) != ("-Y", "meters")
        or len(names) != 188
    ):
        raise ValueError("Expected Humanola metric world hands at 30 Hz")
    for i, side in enumerate(SIDES):
        for k, name in LANDMARKS.items():
            offset = i * 94 + 3 * k
            if names[offset : offset + 3] != [f"{side}_{name}_{a}" for a in "xyz"]:
                raise ValueError("Unexpected hand landmark layout")
        if names[i * 94 + 93] != f"{side}_grip_closure":
            raise ValueError("Missing hand closure channel")
    rows = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()]
    if sorted(r["episode_index"] for r in rows) != list(range(info["total_episodes"])):
        raise ValueError("Missing or duplicate episode IDs")
    return rows


def tracks(path, meta):
    """Read just the motion columns. Exclude inconsistent task IDs before splitting."""
    import pyarrow.parquet as pq

    cols = [
        "episode_index",
        "frame_index",
        "timestamp",
        "task_index",
        "observation.state",
        "tracking_quality",
        *(f"observation.hand_present.{side}" for side in SIDES),
    ]
    table = pq.read_table(path, columns=cols)
    n = len(table)
    if (
        n != meta["length"]
        or not np.array_equal(table["frame_index"], np.arange(n))
        or not np.all(np.asarray(table["episode_index"]) == meta["episode_index"])
        or not np.allclose(np.asarray(table["timestamp"]), np.arange(n) / 30, rtol=0, atol=1e-4)
    ):
        raise ValueError("Unexpected recording or frame clock")
    if not np.all(np.asarray(table["task_index"]) == meta["task_index"]):
        raise ValueError("Task ID differs from episode metadata")
    state = table["observation.state"].combine_chunks()
    if state.null_count or not np.all(np.asarray(state.value_lengths()) == 188):
        raise ValueError("Invalid hand state width")
    values = state.flatten().to_numpy().reshape(n, 2, 94)
    hands = {}
    for i, side in enumerate(SIDES):
        valid = (np.asarray(table[cols[6 + i]]) == 1) & np.isin(
            np.asarray(table["tracking_quality"]), [0, 2 - i]
        )
        joints = values[:, i, :63].reshape(n, 21, 3)[:, list(LANDMARKS)]
        closure = values[:, i, 93]
        valid &= np.isfinite(joints).all(axis=(1, 2)) & (closure >= 0) & (closure <= 1)
        width = np.linalg.norm(joints[:, 1] - joints[:, -1], axis=1)
        valid &= (width > 0.025) & (width < 0.14)
        hands[side] = (joints.mean(axis=1) @ AXES.T, closure, valid)
    return hands


def windows(hands):
    """One moving palm per disjoint two-second interval. Prefer sustained curl and travel."""
    counts = Counter()
    accepted = []
    for start in range(0, len(hands["left"][0]) - 60, 61):
        region = slice(start, start + 61)
        candidates = []
        for side, (points, grip, valid) in hands.items():
            xyz = points[region]
            if not valid[region].all() or np.linalg.norm(np.diff(xyz, axis=0), axis=1).max() > 0.06:
                counts["tracking"] += 1
                continue
            closure = float(np.median(grip[region]))
            if closure < 0.32:
                counts["low_curl"] += 1
                continue
            knots = gaussian_filter1d(xyz, 1.5, axis=0, mode="nearest")[::10]
            travel = np.linalg.norm(np.diff(knots, axis=0), axis=1)
            delta = np.linalg.norm(knots[-1, :2] - knots[0, :2])
            if delta < 0.06 or delta < 0.35 * travel.sum():
                counts["short_or_return"] += 1
                continue
            # Translation only. Neither stretch a small gesture nor shrink a large one.
            target = knots.copy()
            target[:, :2] += [0.45, 0] - (knots[0, :2] + knots[-1, :2]) / 2
            target[:, 2] += 0.08 - knots[:, 2].min()
            if (
                np.abs(target[:, :2] - [0.45, 0]).max() > 0.16
                or target[:, 2].max() > 0.20
                or travel.max() > 0.14
            ):
                counts["outside_workspace"] += 1
                continue
            candidates.append(
                {
                    "side": side,
                    "start_frame": start,
                    "end_frame": start + 60,
                    "median_closure": closure,
                    "score": float(delta * closure),
                    "lift_path_m": target.tolist(),
                }
            )
        if candidates:
            counts["other_hand"] += len(candidates) - 1
            accepted.append(max(candidates, key=lambda c: c["score"]))
    return sorted(accepted, key=lambda c: -c["score"]), dict(counts)


def load(root):
    for meta in manifest(root):
        i = meta["episode_index"]
        path = Path(root) / "data" / f"chunk-{i // 1000:03d}" / f"episode_{i:06d}.parquet"
        row = {
            "episode": i,
            "task": meta["task_index"],
            "label": meta["tasks"][0],
            "frames": meta["length"],
        }
        try:
            row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            hands = tracks(path, meta)
        except (ValueError, FileNotFoundError) as exc:
            row["rejected"] = str(exc)
            yield row, None
            continue
        yield row, hands

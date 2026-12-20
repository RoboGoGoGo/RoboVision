"""Compare single-image predictions to measured geometry and a held-out camera."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .features import GRID
from .real_model import QUERIES, SceneDecoder, instances
from .scans import SAMPLE, S, project, rays
from .train_scans import cached, index

METHODS = ("frozen", "scaled", "trained")


def validate_checkpoint(state, meta):
    training = [row for row in meta["scans"] if row["fold"] == "Training"]
    if state["training"] != training or state["encoder"] != meta["encoder"]:
        raise ValueError("Incompatible backbone or training split")


def masks_score(masks, labels, valid):
    a = masks.reshape(QUERIES, -1).astype(np.float32)
    b = (
        ((labels[None] == np.arange(1, QUERIES + 1)[:, None, None]) & valid)
        .reshape(QUERIES, -1)
        .astype(np.float32)
    )
    common = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1) - common
    # Disjoint masks on each side guarantee unique matches above 0.5.
    return Counter(
        matches=int((common > 0.5 * union).sum()),
        expected=int(a.any(1).sum()),
        predicted=int(b.any(1).sum()),
        intersection=int((a.any(0) & b.any(0)).sum()),
        union=int((a.any(0) | b.any(0)).sum()),
        empty=int(not b.any()),
    )


def view_score(depths, K, K2, T, target, colors, other):
    """Z-buffer the geometries onto identical target cells. Missing counts as wrong."""
    directions = rays(K)[SAMPLE]
    buffers = []
    for d in depths:
        pts = (directions * d[..., None]).reshape(-1, 3)
        moved = pts @ T[:, :3].T + T[:, 3]
        u, v, keep = project(moved, K2)
        keep &= pts[:, 2] > 0
        idx = np.flatnonzero(keep)
        cells = (v[idx] // S) * GRID[1] + u[idx] // S
        # Select the nearest sample per target cell.
        order = np.lexsort((moved[idx, 2], cells))
        dest, first = np.unique(cells[order], return_index=True)
        selected = idx[order[first]]
        depth = np.zeros(np.prod(GRID), np.float32)
        rgb = np.zeros((np.prod(GRID), 3), np.float32)
        depth[dest] = moved[selected, 2]
        rgb[dest] = colors[SAMPLE].reshape(-1, 3)[selected]
        buffers.append((depth, rgb))
    z = target[SAMPLE].flatten()
    measured = buffers[0][0]
    overlap = (z > 0) & (measured > 0)
    if overlap.sum() < 100:
        return Counter(sparse=1)
    residual = np.abs(z - measured)
    if np.median(residual[overlap]) > 0.1:
        return Counter(inconsistent=1)
    # Only score pixels known to be visible in both real views.
    comparable = overlap & (residual < 0.1)
    stats = Counter(views=1, pixels=int(comparable.sum()))
    for key, (d, rgb) in zip(METHODS, buffers[1:], strict=True):
        good = comparable & (np.abs(z - d) < 0.1)
        stats[key + "_close"] = int(good.sum())
        color_error = np.abs(other[SAMPLE].reshape(-1, 3) - rgb).mean(1)
        stats[key + "_rgb"] = int((good & (color_error < 25)).sum())
    return stats


def summarize(c):
    def ratio(a, b):
        return round(c[a] / c[b], 5) if c[b] else None

    return {
        "frames": c["frames"],
        "foreground_iou": ratio("intersection", "union"),
        "empty_frames": c["empty"],
        "expected_instances": c["expected"],
        "predicted_instances": c["predicted"],
        "matched_at_iou_over_half": c["matches"],
        "precision": ratio("matches", "predicted"),
        "recall": ratio("matches", "expected"),
        "scored_views": c["views"],
        "sparse_views": c["sparse"],
        "inconsistent_views": c["inconsistent"],
        "rear_cells": c["rear_cells"],
        **{
            metric: ratio(metric, denom)
            for metric, denom in [("rear_mae", "rear_cells"), ("constant_gap_mae", "rear_cells")]
            + [
                (name + suffix, denom)
                for name in METHODS
                for suffix, denom in [
                    ("_abs_rel", "cells"),
                    ("_close", "pixels"),
                    ("_rgb", "pixels"),
                ]
            ]
        },
    }


@torch.no_grad()
def evaluate(dataset, cache, checkpoint):
    meta = index(dataset, cache)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validate_checkpoint(state, meta)
    model = SceneDecoder().eval()
    model.load_state_dict(state["model"])
    # Frozen prior for occlusion distance, learned exclusively from training depth.
    gaps = []
    ratios = []
    for row in meta["scans"]:
        if row["fold"] == "Training":
            with np.load(dataset / (row["video"] + ".npz")) as f:
                z, h = f["depth"][1:], f["rear"][1:]
                gaps.append((h - z)[h > 0])
                cached_depth = torch.load(
                    cache / (row["video"] + ".pt"), weights_only=True, map_location="cpu"
                )["depth"]
                baseline = cached_depth[1:, 0, S // 2 :: S, S // 2 :: S].float().numpy()
                ratios.append((z / baseline)[z > 0])
    gap = float(np.median(np.concatenate(gaps)))
    scale = float(np.median(np.concatenate(ratios)))
    total = Counter()
    visits = {}
    for row in meta["scans"]:
        if row["fold"] != "Validation":
            continue
        f, b, truth, depth, rear = cached(dataset, cache, row)
        score, masks, z, h = model(f, b)
        labels = instances(score, masks).numpy()
        base = b[:, 0, S // 2 :: S, S // 2 :: S].float()
        c = Counter(frames=len(f))
        valid = depth > 0
        c["cells"] = int(valid.sum())
        for name, est in (("frozen", base), ("scaled", base * scale), ("trained", z)):
            c[name + "_abs_rel"] = float(((est[valid] - depth[valid]).abs() / depth[valid]).sum())
        keep = rear > 0
        c["rear_cells"] = int(keep.sum())
        c["rear_mae"] = float((h[keep] - rear[keep]).abs().sum())
        c["constant_gap_mae"] = float((z[keep] + gap - rear[keep]).abs().sum())
        with np.load(dataset / (row["video"] + ".npz")) as scan:
            data = [
                scan[key][1:] for key in ("K", "K2", "transform", "target", "rgb", "target_rgb")
            ]
        for i, label in enumerate(labels):
            c.update(masks_score(truth[i].numpy(), label, valid[i].numpy()))
            c.update(
                view_score(
                    [depth[i].numpy(), base[i].numpy(), base[i].numpy() * scale, z[i].numpy()],
                    *(a[i] for a in data),
                )
            )
        total.update(c)
        visits[row["video"]] = summarize(c)
    return {
        "epoch": state["epoch"],
        "training": state["config"],
        "median_gap_m": gap,
        "training_scale": scale,
        "overall": summarize(total),
        "by_scan": visits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "cache", "checkpoint"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(evaluate(args.dataset, args.cache, args.checkpoint), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()

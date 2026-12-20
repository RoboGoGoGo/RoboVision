"""Held-out geometry, object and view tests. Only the front RGB enters predict()."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .camera import render
from .model import RoomModel
from .rooms import sample


def load(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = RoomModel()
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


def objects(room):
    return {(int(x), int(y), int(k)) for (x, y), k in zip(room.positions, room.kinds, strict=True)}


def compare(goal, guess, front=None, rear=None):
    if front is None:
        front = render(goal)
    if rear is None:
        rear = render(goal, True)
    gt, pred = goal.volume() > 0, guess.volume() > 0
    overlap = gt & pred
    hidden = ~front[1]
    expected, actual = objects(goal), objects(guess)
    same_inventory = expected == actual
    counts = {
        "complete_inventory": (int(same_inventory), 1),
        "exact_scene": (int(same_inventory and np.array_equal(goal.volume(), guess.volume())), 1),
        "objects": (len(expected & actual), len(expected) + len(actual) - len(expected & actual)),
        "volume": (overlap.sum(), (gt | pred).sum()),
        "hidden": ((overlap & hidden).sum(), ((gt | pred) & hidden).sum()),
    }
    for name, view, reverse in (("front", front, False), ("rear", rear, True)):
        rgb, _, labels = render(guess, reverse)
        foreground = (view[2] != 0) | (labels != 0)
        counts[name + "_rgb"] = ((foreground & (rgb == view[0]).all(-1)).sum(), foreground.sum())
    return np.array(list(counts.values())), list(counts)


def evaluate(model, device, start, n, output, physics=False):
    drift = {}
    totals = {}
    previous = None
    for offset in range(0, n, 32):
        goals = [sample(i + start) for i in range(offset, min(offset + 32, n))]
        fronts = [render(r) for r in goals]
        photos = np.stack([item[0] for item in fronts])
        predictions = model.predict(torch.from_numpy(photos).to(device))
        for i, (room, front, guess) in enumerate(zip(goals, fronts, predictions, strict=True)):
            rear = render(room, True)
            for name, pred in (("model", guess), ("shifted", previous)):
                if pred is None:
                    continue
                counts, keys = compare(room, pred, front, rear)
                totals[name] = totals.get(name, 0) + counts
            if physics:
                from .native import settle
                from .physics import separate, write_physics
                from .rooms import export

                folder = output / str(start + offset + i)
                folder.mkdir()
                placed = separate(guess)
                totals["placed"] = totals.get("placed", 0) + compare(room, placed, front, rear)[0]
                write_physics(placed, folder, guess)
                export(placed, folder / "room.glb", folder / "assets")
                drift[folder.name] = settle(folder / "physics.json")
            previous = guess
            if offset + i == 0:
                first_case = room, front, rear
            if offset + i < 4:
                Image.fromarray(front[0]).save(output / f"input-{i}.png")
                row = np.hstack([front[0], render(guess)[0], render(guess, True)[0], rear[0]])
                Image.fromarray(row).save(output / f"views-{i}.png")
    room, front, rear = first_case
    totals["shifted"] = totals.get("shifted", 0) + compare(room, previous, front, rear)[0]
    if physics:
        (output / "drift.json").write_text(json.dumps(drift, indent=2) + "\n")
    return {
        name: {k: round(float(a / b), 5) for k, (a, b) in zip(keys, counts, strict=True)}
        for name, counts in totals.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--start", type=int, default=100000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--physics",
        action="store_true",
        help="Export every scene and measure 5 s of gravity in RoboPhysics",
    )
    args = parser.parse_args()
    model, state = load(args.checkpoint, args.device)
    if args.start < state["config"]["samples"] or args.samples < 2:
        parser.error("Use at least two scenes and seeds outside the training range.")
    args.output.mkdir(parents=True, exist_ok=False)
    results = evaluate(model, args.device, args.start, args.samples, args.output, args.physics)
    if args.physics:
        results["engine"] = "RoboPhysics"
    results.update(epoch=state["epoch"], start=args.start, samples=args.samples)
    report = json.dumps(results, indent=2)
    (args.output / "metrics.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

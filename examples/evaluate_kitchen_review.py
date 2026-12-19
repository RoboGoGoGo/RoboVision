"""Compare saved kitchen reviews on the same source detections, including abstentions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2  # noqa: F401  Use part masks for all scores.

from robovision.kitchen_review import load_photo
from robovision.photo_worker import _mask_fit
from robovision.recording import Recording


def score(scene, items, names):
    nodes = {n.name: n for n in scene.nodes}
    return [
        _mask_fit(scene.camera, nodes[k], items[k].mask) if k in nodes else 0.0
        for k in sorted(names)
    ]


def compare(source, outputs):
    scenes = sorted(p.name for p in source.iterdir() if (p / "scene.json").exists())
    if len(set(outputs)) != len(outputs):
        raise ValueError("Supply distinct result directories")
    if not scenes:
        raise ValueError("No input scenes")
    scores = {"input": []}
    summaries = {}
    methods = {}
    for name in scenes:
        identity, baseline, _, items, _ = load_photo(source / name)
        original = Recording.load(source / name)
        names = None
        for output in outputs:
            directory = output / name
            take = Recording.load(directory)
            result = take.scene()
            check = json.loads(take.read("validation.json"))
            review = result.evidence["kitchen_review"]
            method = review["model"]
            if methods.setdefault(output, method) != method or method == "input":
                raise ValueError("Inconsistent method names")
            if len(set(methods.values())) != len(methods):
                raise ValueError("Duplicate review method")
            if review["source_recording"] != identity or result.camera != baseline.camera:
                raise ValueError(f"Mismatched input for {directory}")
            for key, digest in original.data["sha256"].items():
                if key.startswith("frames/"):
                    take.read(key)
                    if digest != take.data["sha256"][key]:
                        raise ValueError(f"Changed source observation for {directory}")
            decisions = review["decisions"]
            keys = {r["name"] for r in decisions}
            if len(keys) != len(decisions) or (names is not None and keys != names):
                raise ValueError(f"Mismatched decision set for {directory}")
            if names is None:
                names = keys
                scores["input"].extend(score(baseline, items, names))
            scores.setdefault(method, []).extend(score(result, items, names))
            totals = summaries.setdefault(method, Counter())
            totals.update(row["status"] for row in decisions)
            totals["invalid_replies"] += sum(not c["valid"] for c in review["calls"])
            simulation = check["simulation"]
            totals["passed_100_steps"] += int(
                check["ok"] and simulation["status"] == "simulated" and simulation["steps"] >= 100
            )
    if not scores["input"]:
        raise ValueError("No review decisions")
    return {
        "scenes": scenes,
        "detections_reviewed": len(scores["input"]),
        "mean_source_mask_iou": {k: round(sum(v) / len(v), 4) for k, v in scores.items()},
        "counts": summaries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("outputs", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.source, args.outputs), indent=2))

"""Forecast held-out Panda motion before and after one RGB observation."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from robovision.forecast import ToolMotion, carry, correct_grasp, slide
from robovision.panda_data import load_panda

CHECK = 36
VARIANTS = {"blue", "orange", "still", "weak", "offset", "reduced", "release", "sweep"}


def fit(source):
    from roboscenario import vla

    doc, _ = load_panda(source)
    rows = {k: r for k, r in doc["episodes"].items() if r["split"] == "train"}

    def training():
        for key, row in rows.items():
            t = vla._trajectory(source, key, row, doc["size"], 2)
            yield t["action"][:, :3], t["tcp"]

    return ToolMotion.fit(training()), {r["case"] for r in rows.values()}, len(rows)


def center(rgb):
    """Front-camera color baseline for these three saturated product textures."""
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    mask = (r > b + 22) & ((g > r * 0.80) | (g < r * 0.40))
    y, x = np.nonzero(mask)
    if len(x) < 16:
        return None
    return np.array([np.median(x), np.median(y)])


def predict(model, actions, start, initial, observed, camera):
    tool = model.predict(start, actions[:, :3])
    # Closed from the outset indicates the scripted lateral push primitive.
    if actions[0, 3] > 0:
        motion = np.zeros_like(tool)
        motion[30:] = slide(tool[30:], [0, -1, 0], 0.075, 0.14)
        return motion, motion.copy(), "push"
    motion = carry(tool, actions[:, 3])
    corrected, status = correct_grasp(
        motion,
        CHECK,
        center(initial),
        center(observed),
        camera["K"],
        camera["camera_to_parent_cv"],
        height=0.40,
    )
    return motion, corrected, status


def errors(motion, truth):
    e = np.linalg.norm(motion - truth, axis=1)
    return {
        "future_mm": float(1000 * e[CHECK + 1 :].mean()),
        "end_mm": float(1000 * e[-1]),
        "forecast_lift": bool(motion[CHECK + 1 :, 2].max() > 0.04),
    }


def summarize(rows):
    result = {
        "episodes": len(rows),
        "feedback": dict(Counter(r["feedback"] for r in rows)),
        "lifted": sum(r["lifted"] for r in rows),
    }
    for mode in ("stationary", "planned", "corrected"):
        result[mode] = {
            metric: round(float(np.mean([r[mode][metric] for r in rows])), 3)
            for metric in ("future_mm", "end_mm")
        }
        result[mode]["false_lifts"] = sum(
            r[mode]["forecast_lift"] and not r["lifted"] for r in rows
        )
        result[mode]["missed_lifts"] = sum(
            not r[mode]["forecast_lift"] and r["lifted"] for r in rows
        )
    return result


def evaluate(source, root):
    from roboscenario import panda_physics as pp
    from roboscenario import vla
    from roboscenario.panda_vla import _view_start

    model, trained, count = fit(source)
    rows = json.loads((root / "interventions.json").read_bytes())
    groups = defaultdict(list)
    for row in rows.values():
        groups[row["case"]].append(row)
    if not groups or trained.intersection(groups):
        raise ValueError("Need held-out layouts")
    for group in groups.values():
        if (
            len(group) != len(VARIANTS)
            or {r["variant"] for r in group} != VARIANTS
            or len({(r["start"], r["view_start"]) for r in group}) != 1
        ):
            raise ValueError("Expected eight matched actions per layout")

    results = []
    for key, row in rows.items():
        camera = row["camera"]
        t = vla._trajectory(root, key, row, camera["width"], 2)
        prior, corrected, feedback = predict(
            model, t["action"], t["tcp"][0], t["rgb"][0, 0], t["rgb"][CHECK, 0], camera
        )
        # Open privileged files only after both forecasts have been computed.
        trace = vla._archive(root, "physics", key, row["sha256"])
        streams = vla._archive(root, "evaluation", key, row["evaluation_sha256"])
        streams["rgb"] = t["rgb"]
        start = pp.start_hash(
            {
                **trace,
                "rgb": streams["rgb"][:, 0],
                "depth": streams["depth_m"][:, 0],
                "instance": streams["instance"][:, 0],
            }
        )
        view = _view_start({k: v[0] for k, v in streams.items()})
        if (
            start != row["start"]
            or view != row["view_start"]
            or any(not np.array_equal(t[k], trace[k]) for k in ("action", "time", *vla.PROPRIO))
        ):
            raise ValueError("Mismatched trajectory or camera")
        truth = trace["object"] - trace["object"][0]
        results.append(
            {
                "case": row["case"],
                "variant": row["variant"],
                "product": row["label"],
                "lifted": bool(truth[CHECK + 1 :, 2].max() > 0.04),
                "stationary": errors(np.zeros_like(prior), truth),
                "planned": errors(prior, truth),
                "corrected": errors(corrected, truth),
                "feedback": feedback,
            }
        )
    return {
        "training_episodes": count,
        "training_layouts": len(trained),
        "weights": model.weights,
        "checkpoint": CHECK,
        "test_layouts": len(groups),
        "overall": summarize(results),
        "by_action": {
            name: summarize([r for r in results if r["variant"] == name])
            for name in sorted(VARIANTS)
        },
        "by_product": {
            name: summarize([r for r in results if r["product"] == name])
            for name in sorted({r["product"] for r in results})
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.training, args.root)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["overall"], indent=2))

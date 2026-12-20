"""Forecast held-out Panda motion before and after one RGB observation."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from robovision.forecast import ToolMotion, carry, correct_grasp, slide
from robovision.panda_bench import views
from robovision.panda_data import load_panda
from robovision.world import World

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


def predict(model, actions, start, initial, observed, camera, fingers):
    tool = model.predict(start, actions[:, :3])
    # Closed from the outset indicates the scripted lateral push primitive.
    if actions[0, 3] > 0:
        motion = np.zeros_like(tool)
        motion[30:] = slide(tool[30:], [0, -1, 0], 0.075, 0.14)
        return motion, motion.copy(), "push", motion.copy(), motion.copy()
    motion = carry(tool, actions[:, 3])
    first_pixel, current_pixel = center(initial), center(observed)
    aperture = abs(fingers[0] - fingers[1])

    def feedback(first, current, gap=None):
        return correct_grasp(
            motion,
            CHECK,
            first,
            current,
            camera["K"],
            camera["camera_to_parent_cv"],
            height=0.40,
            aperture=gap,
        )

    corrected, status = feedback(first_pixel, current_pixel)
    gap, _ = feedback(None, None, aperture)
    combined, _ = feedback(first_pixel, current_pixel, aperture)
    return motion, corrected, status, gap, combined


def errors(motion, truth):
    e = np.linalg.norm(motion - truth, axis=1)
    return {
        "future_mm": float(1000 * e[CHECK + 1 :].mean()),
        "end_mm": float(1000 * e[-1]),
        "forecast_lift": bool(motion[CHECK + 1 :, 2].max() > 0.04),
    }


def render_scores(streams, motions):
    """Independent geometric diagnostic. Use privileged masks only on the scoring side."""
    depth = streams["depth_m"]
    visible = (streams["instance"] == 10) & (depth > 0)
    pose = streams["camera_to_world_cv"]
    size = depth.shape[-1]
    cameras = [
        np.asarray(v.description(size)["K"])[[0, 1, 0, 1], [0, 1, 2, 2]] for v in views(size)
    ]
    world = World()
    for i, k in enumerate(cameras):
        mask = visible[0, i]
        if mask.any():
            world.update(
                streams["rgb"][0, i],
                np.where(mask, depth[0, i], 0),
                k,
                pose[0, i],
                masks={"payload": mask},
            )
    if not world.frames:
        raise ValueError("Initial payload not visible")
    result = {}
    for name, path in motions.items():
        scores = []
        for step in (48, 60, 92):
            prediction = world.render(
                cameras[0], pose[0, 0], (size, size), radius=1, offsets={"payload": path[step]}
            )
            valid = visible[step, 0]
            union = valid | np.isfinite(prediction)
            good = valid & (np.abs(prediction - depth[step, 0]) <= 0.02)
            if not union.any():
                raise ValueError("No visible or predicted object")
            scores.append(good.sum() / union.sum())
        result[name] = float(np.mean(scores))
    return result


def summarize(rows):
    result = {
        "episodes": len(rows),
        "feedback": dict(Counter(r["feedback"] for r in rows)),
        "lifted": sum(r["lifted"] for r in rows),
    }
    for mode in ("stationary", "planned", "corrected", "gap_only", "combined"):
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
    result["render_within_2cm_over_union"] = {
        k: round(float(np.mean([r["renders"][k] for r in rows])), 5) for k in rows[0]["renders"]
    }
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
    if len({g[0]["start"] for g in groups.values()}) != len(groups):
        raise ValueError("Repeated physical start across test layouts")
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
        prior, corrected, feedback, gap, combined = predict(
            model,
            t["action"],
            t["tcp"][0],
            t["rgb"][0, 0],
            t["rgb"][CHECK, 0],
            camera,
            t["q"][CHECK, 7:9],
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
                "gap_only": errors(gap, truth),
                "combined": errors(combined, truth),
                "feedback": feedback,
                "renders": render_scores(
                    streams,
                    {
                        "stationary": np.zeros_like(prior),
                        "planned": prior,
                        "rgb": corrected,
                        "combined": combined,
                        "measured_translation": truth,
                    },
                ),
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

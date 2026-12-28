"""Forecast displacement from past motion, holding out source tasks and robot bodies."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from robovision.demonstration import Episode
from robovision.ego_hands import load


def samples(xyz):
    """Four past 100 ms displacements and one future 400 ms displacement, in mm."""
    xyz = 1000 * np.asarray(xyz, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 9 or not np.isfinite(xyz).all():
        raise ValueError("Invalid 10 Hz motion")
    history = np.lib.stride_tricks.sliding_window_view(np.diff(xyz, axis=0), 4, axis=0)
    return history[:-4], xyz[8:] - xyz[4:-4]


def human(hands):
    """Evaluate both hands even outside selected transfers. Filter only tracking failures."""
    for points, _, valid in hands.values():
        for i in range(0, len(points) - 60, 61):
            xyz = points[i : i + 61]
            if (
                valid[i : i + 61].all()
                and np.linalg.norm(np.diff(xyz, axis=0), axis=1).max() <= 0.06
            ):
                yield samples(xyz[::3])


def robot(episode):
    if (
        episode.info["controls"]["source"] != "simulation"
        or len(episode.steps) != 61
        or episode.info["controls"]["state_names"][9:12] != ["block_x_m", "block_y_m", "block_z_m"]
        or not np.allclose([r["time_s"] for r in episode.steps], np.arange(61) / 10)
    ):
        raise ValueError("Expected a six-second block replay at 10 Hz")
    # Only the carry phase. Exclude the common scripted lift and release.
    return samples([r["state"][9:12] for r in episode.steps[18:43]])


def datasets(directory, batch):
    report = json.loads((batch / "batch.json").read_text())
    if report["schema"] != "robovision/ego-batch/1":
        raise ValueError("Expected an ego batch")
    records = {row["episode"]: row for row in report["sources"] if not row.get("rejected")}
    groups = {name: {} for name in ("human", "panda", "sawyer")}
    seen = set()
    for row, hands in load(directory):
        key = row["episode"]
        if key not in records:
            continue
        if (
            hands is None
            or row["sha256"] != records[key]["sha256"]
            or row["task"] != records[key]["task"]
        ):
            raise ValueError("Human source changed")
        seen.add(key)
        groups["human"].setdefault(row["task"], []).extend(human(hands))
    if seen != set(records):
        raise ValueError("Missing human source")
    for trial in report["trials"]:
        if "directory" not in trial:
            continue
        path = (batch / trial["directory"]).resolve()
        if not path.is_relative_to(batch.resolve()):
            raise ValueError("Invalid batch path")
        episode = Episode(path)
        payload = episode.info["entities"]["payload"]
        row = records[trial["episode"]]
        if (
            row["task"] != trial["task"]
            or payload["source_recording"] != row["sha256"]
            or payload["robot"] != trial["arm"]
            or payload["source_event"]["task_index"] != row["task"]
        ):
            raise ValueError("Episode does not match its source and arm")
        groups[trial["arm"]].setdefault(row["task"], []).append(robot(episode))
    return groups


def combine(pairs):
    x, y = zip(*pairs, strict=True)
    return np.concatenate(x), np.concatenate(y)


def fit(groups, held_out):
    """Ridge regression with one lag weight shared across XYZ per time step."""
    x, y = combine([pair for task, items in groups.items() if task != held_out for pair in items])
    a = x.reshape(-1, 4)
    # Fixed regularizer equivalent to 1 mm RMS noise in each input delta.
    return np.linalg.solve(a.T @ a + len(a) * np.eye(4), a.T @ y.ravel())


def spline_control():
    """A random walk with the same timing and clamped cubic interpolation, no recorded inputs."""
    rng = np.random.default_rng(0)
    knots = np.cumsum(rng.normal(0, 0.025, (256, 7, 3)), axis=1)
    paths = CubicSpline(np.arange(7), knots, axis=1, bc_type="clamped")(np.linspace(0, 6, 25))
    return fit({"synthetic": [samples(path) for path in paths]}, held_out=None)


def evaluate(groups):
    tasks = sorted(set.intersection(*[{k for k, v in g.items() if v} for g in groups.values()]))
    if len(tasks) < 2:
        raise ValueError("Need at least two tasks with both robot bodies and human motion")
    random_walk = spline_control()
    folds = []
    for task in tasks:
        weights = {name: fit(group, task) for name, group in groups.items()}
        for test, train in [("panda", "sawyer"), ("sawyer", "panda"), ("human", "panda")]:
            x, y = combine(groups[test][task])
            predictions = {
                "hold": np.zeros_like(y),
                "last_velocity": x[:, :, -1] * 4,
                "mean_velocity": x.sum(axis=2),
                "synthetic_fit": x @ random_walk,
                "human_fit": x @ weights["human"],
                "robot_fit": x @ weights[train],
            }
            error = {
                k: float(np.sqrt(np.mean(np.sum((v - y) ** 2, axis=1))))
                for k, v in predictions.items()
            }
            folds.append(
                {
                    "test": test,
                    "task": task,
                    "robot_train": train,
                    "samples": len(x),
                    "rmse_mm": error,
                    "weights": {k: w.tolist() for k, w in weights.items()},
                }
            )
    macro = {
        name: {
            metric: float(np.mean([r["rmse_mm"][metric] for r in folds if r["test"] == name]))
            for metric in folds[0]["rmse_mm"]
        }
        for name in groups
    }
    return {
        "schema": "robovision/ego-forecast/1",
        "horizon_s": 0.4,
        "tasks": tasks,
        "synthetic_weights": random_walk.tolist(),
        "mean_task_rmse_mm": macro,
        "folds": folds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("batch", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(datasets(args.dataset, args.batch))
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report["mean_task_rmse_mm"], indent=2))

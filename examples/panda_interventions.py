"""Replay perturbed pick commands in native physics from held-out Panda starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from robovision.panda_bench import ProductRig
from robovision.panda_data import _capture, load_panda
from robovision.recording import encode, publish


def alternatives(actions):
    """Diagnostic actions derived from a privileged teacher. Never train a policy on them."""
    from roboscenario.panda_scene import segment

    miss = actions.copy()
    # Offset the approach and lift, then rejoin the original path while above the table.
    miss[:, 1] += 0.10 * np.interp(np.arange(len(actions)), [0, 9, 37, 51], [0, 1, 1, 0])
    yield "offset", miss
    slip = actions.copy()
    slip[slip[:, 3] > 0, 3] = 1.0
    yield "reduced", slip
    drop = actions.copy()
    drop[45:, 3] = -7.0
    yield "release", drop
    pick = actions[16, :3]
    side = pick + [0, 0.10, 0]
    end = pick - [0, 0.04, 0]
    yield (
        "sweep",
        np.concatenate(
            [
                segment(actions[0, :3], side + [0, 0, 0.08], steps=15, grip=6),
                segment(side + [0, 0, 0.08], side, steps=15, grip=6),
                segment(side, end, steps=28, grip=6),
                segment(end, end, steps=8, grip=6),
                segment(end, end + [0, 0, 0.08], steps=15, grip=6),
                segment(end + [0, 0, 0.08], end + [0, 0, 0.08], steps=11, grip=6),
            ]
        ),
    )


def simulate(job):
    from roboscenario import panda_physics as pp
    from roboscenario import vla
    from roboscenario.panda_vla import _store, _view_start

    root, path, case, key = job
    doc, payload = load_panda(path)
    env = payload.robot()
    row = doc["episodes"][key]
    original = vla._archive(path, "physics", key, row["sha256"])
    plans = {}
    for tag in ("blue", "orange", "still", "weak"):
        name = case["id"] + "-" + tag
        plans[tag] = vla._trajectory(path, name, doc["episodes"][name], doc["size"], 2)["action"]
    plans.update(alternatives(plans["blue"]))
    initial_start = initial_view = None
    results = {}
    for tag, actions in plans.items():
        scene, _ = payload.reset(env, case["layout"])
        trace = pp.execute(env, None, actions)
        streams = _capture(ProductRig(env, scene["targets"], payload, doc["size"]), trace)
        start = pp.start_hash(
            {
                **trace,
                "rgb": streams["rgb"][:, 0],
                "depth": streams["depth_m"][:, 0],
                "instance": streams["instance"][:, 0],
            }
        )
        view = _view_start({k: v[0] for k, v in streams.items()})
        if any(not np.array_equal(trace[k][0], original[k][0]) for k in (*pp.OBS, "link_loads")):
            raise ValueError(f"{key} unmatched archived physical start")
        if results and (start, view) != (initial_start, initial_view):
            raise ValueError(f"{key} unmatched physical or camera start")
        initial_start, initial_view = start, view
        name = key + "-" + tag
        trajectory = {k: trace[k] for k in ("time", "action", *vla.PROPRIO)}
        trajectory["rgb"] = streams.pop("rgb")
        results[name] = {
            "parent": key,
            "case": case["id"],
            "label": doc["payload"]["label"],
            "camera": doc["cameras"][0],
            "variant": tag,
            "start": start,
            "view_start": view,
            "sha256": _store(root, "physics", name, trace, None),
            "trajectory_sha256": _store(root, "trajectories", name, trajectory, None),
            "evaluation_sha256": _store(root, "evaluation", name, streams, None),
        }
    print(key, flush=True)
    return results


def collect(paths, output, workers):
    from roboscenario import panda_physics as pp

    jobs = []
    with publish(output) as root:
        for folder in ["physics", "trajectories", "evaluation"]:
            (root / folder).mkdir()
        for path in paths:
            doc, _ = load_panda(path)
            schedule = doc["schedule"]
            for case in pp.plan(schedule["seed"], **schedule["layouts"]):
                if case["split"] == "test":
                    jobs.append((root, path, case, case["id"] + "-blue"))
        if not jobs or len({j[-1] for j in jobs}) != len(jobs):
            raise ValueError("Provide disjoint test layouts")
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            rows = {k: r for group in pool.map(simulate, jobs) for k, r in group.items()}
        (root / "interventions.json").write_bytes(encode(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.paths, args.output, args.workers)

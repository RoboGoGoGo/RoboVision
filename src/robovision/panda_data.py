"""Record and independently replay Panda demonstrations with a RoboVision payload."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .panda_bench import Payload, ProductRig, views
from .recording import _digest, encode, publish

GENERATOR = "robovision/panda/1"


def _closure_path(start, pick, target, closure, weak):
    """Split the lateral move in two to reduce swing of a top-grasped object."""
    from roboscenario.panda_physics import CONTROL_HZ
    from roboscenario.panda_scene import segment

    grip = 0.01 if weak else closure.force
    above = pick + [0, 0, 0.063]
    across = target + [0, 0, 0.063]
    release = target + [0, 0, 0.0004]
    # Two equal, overlapping smooth steps, half a swing period apart.
    # Keep timing independent of the measured motion and the outcome.
    steps = 24
    delay = closure.half_period * CONTROL_HZ
    if not 0 < delay < steps / 2:
        raise ValueError("Payload swing period exceeds the lateral transfer window")
    u = np.arange(1, steps + 1) - np.array([[0], [delay]])
    u = np.clip(u / (steps - delay), 0, 1)
    fraction = (u**2 * (3 - 2 * u)).mean(axis=0)
    lateral = above + fraction[:, None] * (across - above)
    return np.concatenate(
        [
            segment(start, pick, steps=10, grip=-6),
            segment(pick, pick, steps=4, grip=-6),
            segment(pick, pick, steps=9, grip=grip),
            segment(pick, above, steps=8, grip=grip),
            segment(above, above, steps=2, grip=grip),
            np.column_stack([lateral, np.full(steps, grip)]),
            segment(across, across, steps=2, grip=grip),
            segment(across, release, steps=8, grip=grip),
            segment(release, release, steps=6, grip=grip),
            segment(release, release, steps=6, grip=-7),
            segment(release, across, steps=9, grip=-7),
            segment(across, across, steps=4, grip=-7),
        ]
    )


def _commands(scene, row, obs, floor, closure):
    from roboscenario import panda_physics as pp
    from roboscenario.panda_scene import _sample

    if row["goal"] == "still":
        return pp.teacher(scene, "still", obs, floor)
    pick = obs["object"].copy()
    # Leave space between the palm and the top. Use the same approach,
    # clearance, timing and lateral bend across the counterfactual actions.
    if closure:
        pick[2] = floor + closure.height
    else:
        pick[2] += max(0, scene["half_extents"][2] - 0.033)
    target = np.r_[scene["targets"][row["goal"]], pick[2]]
    if closure:
        return _closure_path(obs["tcp"], pick, target, closure, row["control"])
    return _sample(obs["tcp"], pick, target, 3, 0.01 if row["control"] else 9.0)


def _capture(rig, trace):
    fields = "q", "v", "object", "rotation"
    frames = [rig.capture({k: trace[k][t] for k in fields}) for t in range(len(trace["time"]))]
    return {k: np.stack([frame[k] for frame in frames]) for k in frames[0]}


def _layout(job, *, root, size):
    """Recreate one physical start and all the alternative instructions and controls."""
    from roboscenario import panda_physics as pp
    from roboscenario import vla
    from roboscenario.panda_vla import _store, _view_start

    layout, entries, previous = job
    payload = Payload.load(root / "payload")
    env = payload.robot()
    rows = {}
    for key, identity in entries.items():
        expected = previous.get(key)
        scene, initial = payload.reset(env, layout)
        actions = _commands(scene, identity, initial, env.floor, payload.closure)
        trace = pp.execute(env, None, actions)
        measured = payload.measure(trace, scene, identity["goal"], env.floor)
        streams = _capture(ProductRig(env, scene["targets"], payload, size), trace)
        view_start = _view_start({k: v[0] for k, v in streams.items()})
        start = pp.start_hash(
            {
                **trace,
                "rgb": streams["rgb"][:, 0],
                "depth": streams["depth_m"][:, 0],
                "instance": streams["instance"][:, 0],
            }
        )
        trajectory = {k: trace[k] for k in ("time", "action", *vla.PROPRIO)}
        trajectory["rgb"] = streams.pop("rgb")
        row = {
            **identity,
            "measurements": measured,
            "status": "success" if measured["success"] else "failure",
            "start": start,
            "view_start": view_start,
        }
        for folder, arrays, name in (
            ("physics", trace, "sha256"),
            ("trajectories", trajectory, "trajectory_sha256"),
            ("evaluation", streams, "evaluation_sha256"),
        ):
            row[name] = _store(root, folder, key, arrays, expected[name] if expected else None)
        if expected is not None and encode(row) != encode(expected):
            raise ValueError(f"{key} replay changed the measured outcome or camera start")
        rows[key] = row
    return rows


def _metadata(payload, schedule, size):
    from roboscenario import panda_physics as pp
    from roboscenario import vla

    if type(size) is not int or not 64 <= size <= 256:
        raise ValueError("Choose a square image size from 64 to 256")
    return {
        "format": vla.FORMAT,
        "generator": GENERATOR,
        "source_sha256": payload.node.evidence["scan_sha256"],
        "payload": payload.description(),
        "size": size,
        "contract": vla.CONTRACT,
        "schedule": schedule,
        "simulation": {
            "source": "RoboPhysics",
            "physics_hz": 20 * pp.CONTROL_HZ,
            "workcell": payload.workcell(),
            "pads": pp.PAD_MODEL,
            "teacher": "Fixed closure with two half-period lateral steps"
            if payload.closure
            else "RoboScenario smooth pick and place, path seed 3",
            "weak_control_N": 0.01,
        },
        "cameras": [v.description(size) for v in views(size)],
    }


def _schedule(seed, train, development, test):
    return {
        "seed": seed,
        "revision": 2,
        "layouts": {"train": train, "development": development, "test": test},
        "reserved_goal": None,
    }


def _run(path, doc, workers, previous=None):
    from roboscenario import panda_physics as pp
    from roboscenario import vla

    if type(workers) is not int or workers < 1:
        raise ValueError("Expected a positive worker count")
    schedule = doc["schedule"]
    cases = pp.plan(schedule["seed"], **schedule["layouts"])
    groups = vla._groups(schedule, 4 * len(cases))
    jobs = [
        (case["layout"], entries, {k: previous[k] for k in entries} if previous else {})
        for case, entries in zip(cases, groups, strict=True)
    ]
    run = partial(_layout, root=path, size=doc["size"])
    if workers == 1:
        results = list(map(run, jobs))
    else:
        with ProcessPoolExecutor(min(len(jobs), workers), mp_context=get_context("spawn")) as pool:
            results = list(pool.map(run, jobs))
    return {key: row for group in results for key, row in group.items()}


def _summary(doc):
    from roboscenario import vla

    moves = [r for r in doc["episodes"].values() if r["goal"] != "still" and not r["control"]]
    return {
        **vla.summary(doc),
        "payload": doc["payload"],
        "transfer_attempts": len(moves),
        "successful_transfers": sum(r["status"] == "success" for r in moves),
        "weak_controls": sum(r["control"] for r in doc["episodes"].values()),
    }


def export_panda(source, output, *, seed=51, train=4, development=1, test=2, size=96, workers=1):
    """Simulate four matched trials per layout. Keep the full record of every attempt."""
    from roboscenario import vla

    payload = Payload.load(source)
    doc = _metadata(payload, _schedule(seed, train, development, test), size)
    with publish(output) as root:
        for name in ("payload", "physics", "trajectories", "evaluation"):
            (root / name).mkdir()
        saved = root / "payload"
        scan = (Path(source) / "scan.json").read_bytes()
        if _digest(scan) != doc["source_sha256"]:
            raise ValueError("Source scan changed while copying")
        (saved / "scan.json").write_bytes(scan)
        (saved / "model.ggg").write_bytes(payload.node.record)
        (saved / "model.glb").write_bytes(payload.node.visual)
        doc["episodes"] = _run(root, doc, workers)
        (root / "manifest.json").write_bytes(encode(doc))
        return _summary(vla.manifest(root))


def load_panda(path):
    """Verify the payload and capture configuration independently of the stored outcomes."""
    from roboscenario import vla
    from roboscenario.room_rgbd_capture import local_file

    root = Path(path)
    doc = vla.manifest(root)
    for name in ("scan.json", "model.ggg", "model.glb"):
        local_file(root, f"payload/{name}")
    payload = Payload.load(root / "payload")
    schedule = doc["schedule"]
    expected = _schedule(schedule["seed"], **schedule["layouts"])
    metadata = _metadata(payload, expected, doc["size"])
    if encode({k: v for k, v in doc.items() if k != "episodes"}) != encode(metadata):
        raise ValueError("Panda configuration or payload mismatch")
    return doc, payload


def audit_panda(path, *, workers=1):
    """Resimulate and rerender all attempts, verifying every channel including failures."""
    doc, _ = load_panda(path)
    _run(Path(path), doc, workers, previous=doc["episodes"])
    return {**_summary(doc), "replayed": True}

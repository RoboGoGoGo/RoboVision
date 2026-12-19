"""Fit RGB and language policies on Panda demonstrations, then execute on new layouts."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from robopolicy import path_bc
from roboscenario import panda_physics as pp
from roboscenario import vla
from roboscenario.panda_vla import _view_start

from robovision.lerobot import LeRobotSource
from robovision.panda_bench import Payload, ProductRig
from robovision.panda_data import load_panda
from robovision.recording import encode, publish


class ExportedTraining:
    """Check the local training split and measure video loss against every original frame."""

    def __init__(self, directory, sources):
        self.data = LeRobotSource(directory)
        self.native = vla.TrainingSet(sources)
        self.errors = {}
        if not self.data.panda:
            raise ValueError("Expected a RoboVision panda-export directory")
        membership = self.native.summary()
        for source, path in zip(membership["sources"], sources, strict=True):
            source["scan_sha256"] = vla.manifest(path)["source_sha256"]
        if membership != self.data.panda["training"] or len(self.data.episodes) != len(self.native):
            raise ValueError("Export and native training membership differ")

    def __len__(self):
        return len(self.native)

    def summary(self):
        return self.data.panda["training"]

    def __iter__(self):
        for index, (path, key, row, count, indices) in enumerate(self.native._episodes):
            ep = self.data.episode(index)
            link = self.data.panda["episodes"][index]
            if link["key"] != key or link["trajectory_sha256"] != row["trajectory_sha256"]:
                raise ValueError("Exported trajectory order or source changed")
            raw = vla._trajectory(path, key, row, self.native.cameras[0]["width"], count)
            terminal, images = ep.terminal
            states = np.concatenate([raw[k] for k in vla.PROPRIO], axis=1).astype("f4")
            if (
                row["instruction"] != ep.instruction
                or not np.array_equal(ep.actions, raw["action"].astype("f4"))
                or not np.array_equal(ep.states, states[:-1])
                or not np.array_equal(terminal, states[-1])
            ):
                raise ValueError("Changed commands, instruction or state")
            decoded = list(ep.frames())
            rgb = {}
            for name, j in indices.items():
                camera = "observation.images." + name
                if not np.array_equal(images[camera], raw["rgb"][-1, j]):
                    raise ValueError("Changed terminal image")
                rgb[name] = np.stack([frame[camera] for frame in decoded])
                error = np.abs(rgb[name].astype(np.int16) - raw["rgb"][:-1, j])
                self.errors.setdefault(name, []).extend(error.mean(axis=(1, 2, 3)))
            q, v, tcp = np.split(ep.states.astype("f4"), [9, 18], axis=1)
            yield {
                "inputs": {"instruction": ep.instruction, "rgb": rgb, "q": q, "v": v, "tcp": tcp},
                "action": ep.actions.astype("f4"),
            }

    def fit(self, root):
        views = ("front", "wrist")
        model = path_bc.learn(self, views)
        checkpoint = root / "rgb_language.json"
        checkpoint.write_bytes(encode(model))
        return {
            "training_episodes": len(self),
            "views": model["views"],
            "sha256": pp.digest(checkpoint),
            "decoded_rgb": {
                name: {
                    "frames": len(errors),
                    "mean_absolute_error": round(float(np.mean(errors)), 5),
                    "worst_frame_mae": round(float(max(errors)), 5),
                }
                for name, errors in self.errors.items()
            },
        }


def rollout(job):
    source, folder, checkpoint, digest, layout, size, key, row = job
    factory = path_bc.Factory(checkpoint)
    if factory.sha256 != digest:
        raise ValueError("Changed policy checkpoint")
    payload = Payload.load(source / "payload")
    env = payload.robot()
    scene, initial = payload.reset(env, layout)
    rig = ProductRig(env, scene["targets"], payload, size)
    frame = rig.capture(initial)
    if _view_start(frame) != row["view_start"]:
        raise ValueError("Evaluation start differs from recorded observation")
    inputs = {k: initial[k].copy() for k in vla.PROPRIO}
    inputs["instruction"] = row["instruction"]
    inputs["rgb"] = {v.name: frame["rgb"][i] for i, v in enumerate(rig.rig.views)}
    actions = factory()(inputs)
    trace = pp.execute(env, None, actions)
    result = payload.measure(trace, scene, row["goal"], env.floor)
    file = folder / (key + ".npz")
    np.savez_compressed(file, **trace)
    return key, {"goal": row["goal"], "sha256": pp.digest(file), **result}


def evaluate(source, split, root, models, pool):
    doc, _ = load_panda(source)
    schedule = doc["schedule"]
    cases = pp.plan(schedule["seed"], **schedule["layouts"])
    layouts = {c["id"]: c["layout"] for c in cases if c["split"] == split}
    if not layouts:
        raise ValueError(f"No {split} layouts")
    report = {}
    for name, info in models.items():
        folder = root / name
        folder.mkdir(parents=True)
        jobs = [
            (
                source,
                folder,
                root.parent / (name + ".json"),
                info["sha256"],
                layouts[row["case"]],
                doc["size"],
                key,
                row,
            )
            for key, row in doc["episodes"].items()
            if row["split"] == split and not row["control"]
        ]
        # Evaluate every requested goal, including any for which the teacher failed.
        outcomes = dict(pool.map(rollout, jobs) if pool else map(rollout, jobs))
        moves = [r for r in outcomes.values() if r["goal"] != "still"]
        holds = [r for r in outcomes.values() if r["goal"] == "still"]
        report[name] = {
            "successful_transfers": sum(r["success"] for r in moves),
            "transfer_attempts": len(moves),
            "median_target_error_mm": round(
                float(np.median([r["target_error_m"] for r in moves])) * 1000, 2
            ),
            "successful_holds": sum(r["success"] for r in holds),
            "hold_attempts": len(holds),
        }
        (folder / "outcomes.json").write_bytes(encode(outcomes))
    return {
        "label": doc["payload"]["label"],
        "manifest_sha256": pp.digest(source / "manifest.json"),
        "score": report,
    }


def experiment(args, root, pool):
    sources = args.sources
    datasets = [*sources, *args.transfer]
    # Check all splits and cross-product transfer sets for duplicate starts.
    vla.TrainingSet(datasets)
    for source in datasets:
        load_panda(source)
    if args.lerobot:
        models = {"rgb_language": ExportedTraining(args.lerobot, sources).fit(root)}
    else:
        models = {
            name: path_bc.fit(sources, root / (name + ".json"), views=views)
            for name, views in (("rgb_language", ("front", "wrist")), ("language", ()))
        }
    results = []
    for i, source in enumerate(datasets):
        scores = evaluate(source, args.split, root / f"dataset-{i}", models, pool)
        results.append({**scores, "held_out_dataset": i >= len(sources)})
    report = {"models": models, "split": args.split, "evaluations": results}
    (root / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+", help="Panda datasets used for training")
    parser.add_argument(
        "--transfer", type=Path, nargs="+", default=[], help="Unseen product datasets"
    )
    parser.add_argument(
        "--lerobot", type=Path, help="Verify and train RGB policy from panda-export"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--split", choices=("development", "test"), default="test")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    with publish(args.output) as root:
        if args.workers == 1:
            report = experiment(args, root, None)
        else:
            with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
                report = experiment(args, root, pool)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

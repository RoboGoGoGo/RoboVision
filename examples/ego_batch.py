"""Turn Humanola hand-motion Parquet files into replay-checked simulated robot episodes."""

import argparse
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ego_carry import HOME, export, rollout, verify

from robovision.demonstration import Episode
from robovision.ego_hands import load, windows
from robovision.recording import publish

CREDIT = {
    "dataset": "Humanola Inc., Egocentric Hand-Pose Dataset — Sample Delivery",
    "url": "https://huggingface.co/datasets/humanola-inc/egocentric-sample",
    "license": "CC BY 4.0",
    "changes": "Tracked palm motion translated into simulated block transfers",
}


def transfer(job):
    root, row, segment, arm = job
    path = np.array(segment["lift_path_m"])
    key = f"ep{row['episode']:06d}-f{segment['start_frame']:06d}"
    event = {
        "event": "palm_motion",
        "dataset": CREDIT,
        "episode": row["episode"],
        "task_index": row["task"],
        "task": row["label"],
        **{k: segment[k] for k in ("start_frame", "end_frame", "side", "median_closure")},
    }
    source = {"event": event, "label": segment["side"] + " hand", "recording": row["sha256"]}
    attempts, result = rollout(arm, path[:, :2], lift=path[:, 2])
    entry = {
        "motion": key,
        "episode": row["episode"],
        "task": row["task"],
        "arm": arm,
        "attempts": attempts,
    }
    if result is None:
        return entry
    folder = root / key
    folder.mkdir(exist_ok=True)
    export(folder, arm, source, *result, target=path)
    episode = Episode(folder / arm)
    commands = verify(episode, arm, path[:, :2])
    entry.update(
        directory=f"{key}/{arm}", observations=len(episode.steps), replayed_commands=commands
    )
    return entry


def build(directory, output, workers=1):
    rows = []
    with publish(output) as root:
        jobs = []
        for row, hands in load(directory):
            rows.append(row)
            if hands is None:
                continue
            segments, rejections = windows(hands)
            row.update(segments=segments, rejections=rejections)
            jobs.extend((root, row, seg, arm) for seg in segments for arm in HOME)
        if workers == 1:
            trials = list(map(transfer, jobs))
        else:
            with ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                trials = list(pool.map(transfer, jobs))
        passed = [r for r in trials if "directory" in r]
        summary = {
            "recordings": len(rows),
            "excluded": sum("rejected" in r for r in rows),
            "selected": len({r["motion"] for r in trials}),
            "attempted_pairs": len(trials),
            "verified_pairs": len(passed),
            "verified_motions": len({r["motion"] for r in passed}),
            "commands": sum(r["replayed_commands"] for r in passed),
            "failures": dict(
                Counter(r["attempts"][-1]["reason"] for r in trials if "directory" not in r)
            ),
        }
        report = {
            "schema": "robovision/ego-batch/1",
            "attribution": CREDIT,
            "summary": summary,
            "sources": rows,
            "trials": trials,
        }
        (root / "batch.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    stats = build(args.dataset, args.output, args.workers)
    print(json.dumps(stats, indent=2))
    if not stats["verified_pairs"]:
        raise SystemExit("No verified transfers. See batch.json for exclusions and failures.")

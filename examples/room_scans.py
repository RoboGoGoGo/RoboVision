"""Acquire one upright ARKitScenes scan per visit for single-image learning."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from public_data import ARKIT, Cache, document, metadata, sample


def select(rows, training, validation, seed):
    groups = {"Training": {}, "Validation": {}}
    for row in rows:
        visit, key = row["visit_id"], row["video_id"]
        if row["sky_direction"] != "Up" or not visit.isdecimal():
            continue
        if not key.isdecimal():
            raise ValueError("Invalid video ID")
        groups[row["fold"]].setdefault(visit, []).append(key)
    overlap = groups["Training"].keys() & groups["Validation"].keys()
    jobs = []
    for fold, count in (("Training", training), ("Validation", validation)):
        for visit in sample(groups[fold].keys() - overlap, count, seed):
            key = min(groups[fold][visit])
            jobs.append(
                {
                    "fold": fold,
                    "visit": visit,
                    "video": key,
                    "path": f"arkitscenes/{fold}/{key}.zip",
                }
            )
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--training", type=int, default=40)
    p.add_argument("--validation", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-gib", type=int, default=8)
    p.add_argument("--index", type=Path, required=True)
    args = p.parse_args()
    data = metadata(args.root / "arkitscenes/metadata.csv", ARKIT + "/metadata.csv")
    jobs = select(csv.DictReader(data.splitlines()), args.training, args.validation, args.seed)
    cache = Cache(args.root, args.max_gib * 1024**3)

    def fetch(job):
        url = f"{ARKIT}/{job['fold']}/{job['video']}.zip"
        receipt = cache.fetch((job["path"], url, False))
        return {**job, "sha256": receipt["sha256"], "bytes": receipt["size"]}

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(fetch, jobs))
    document(args.index, records)
    print(len(records), "visits", sum(x["bytes"] for x in records), "bytes")


if __name__ == "__main__":
    main()

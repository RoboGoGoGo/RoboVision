"""Add calibrated views to a scan and repeat rejected MuJoCo picks on corresponding surfaces."""

import argparse
import json
import shutil
from pathlib import Path

from evaluate_scan_pick import HOME, base_position, evaluate
from scan_ycb import sweep_from_zip

from robovision import rescan
from robovision.recording import publish
from robovision.segment import Segmenter


def replay(scan, bases):
    trials = []
    for obj in scan.doc["objects"]:
        for arm in HOME:
            if not scan.doc.get("support"):
                trials.append(
                    {
                        "arm": arm,
                        "object_id": obj["id"],
                        "mode": "capture",
                        "success": False,
                        "reason": "no local support",
                    }
                )
            else:
                trials.extend(
                    evaluate(scan.doc, arm, obj["id"], "capture", base=bases.get(obj["id"]))
                )
    return {
        "manifest_sha256": scan.digest,
        "bases": {key: value.tolist() for key, value in bases.items()},
        "trials": trials,
    }


def outcomes(report):
    return {(r["object_id"], r["arm"]): r for r in report["trials"]}


def changes(pairs, first, current):
    rows = []
    results = outcomes(current)
    for (target, arm), start in outcomes(first).items():
        match = pairs.get(target)
        row = {"original": target, "arm": arm, "before": start["reason"]}
        if match is None:
            rows.append(dict(row, status="unmatched"))
            continue
        final = results[match["id"], arm]
        if start["success"]:
            status = "retained" if final["success"] else "regressed"
        else:
            status = "recovered" if final["success"] else "rejected"
        rows.append(dict(row, current=match["id"], after=final["reason"], status=status))
    return rows


def run(sweep, ids, detector, output, *, initial=4, rounds=1, source=None, selection="ranked"):
    if not 1 <= rounds <= 29 or selection not in ("ranked", "next"):
        raise ValueError("Choose 1–29 rounds and ranked or next selection")
    if source is None and not 3 <= initial <= min(32, len(ids)):
        raise ValueError("Choose 3–32 initial frames within the recording")
    with publish(output) as root:
        if source is None:
            source = root / "scan-0.zip"
            rescan.build(source, rescan.subset(sweep, ids, ids[:initial]), ids[:initial], detector)
        else:
            # Keep reports portable even when resuming from a previous run.
            if source.stat().st_size > 220 * 1024**2:
                raise ValueError("Survey ZIP exceeds 220 MiB")
            source = shutil.copyfile(source, root / "scan-0.zip")
        first = current = rescan.read(source, sweep, ids)
        report = {
            "rounds": [],
            "selection": selection,
            "depth_verified": "depth_sha256" in first.doc,
        }
        anchors = {}
        previous = previous_trials = None
        for i in range(rounds + 1):
            pairs = rescan.compare(first, current, sweep, ids) if i else {}
            identities = {v["id"]: k for k, v in pairs.items()}
            bases = {}
            for item in current.doc["objects"]:
                target = item["id"]
                original = identities.get(target) if i else target
                surface = item["contact"]["support"]
                if original is not None and surface is not None:
                    if original not in anchors:
                        anchors[original] = base_position(current.doc["supports"][surface])
                    bases[target] = anchors[original]
            trials = replay(current, bases)
            if not i:
                baseline = trials
            name = f"picks-{i}.json"
            (root / name).write_text(json.dumps(trials, indent=2))
            row = {
                "scan": Path(source).name,
                "frames": current.doc["input_frames"],
                "trials": name,
                "sha256": current.digest,
                "objects": len(current.doc["objects"]),
            }
            report["rounds"].append(row)
            if i:
                row["geometry"] = pairs
                row["replay"] = changes(pairs, baseline, trials)
                if i > 1:
                    row["previous_replay"] = changes(
                        rescan.correspond(previous, current), previous_trials, trials
                    )
                row["new_or_unmatched"] = [
                    o["id"] for o in current.doc["objects"] if o["id"] not in identities
                ]
            failed = {
                target for (target, _), trial in outcomes(trials).items() if not trial["success"]
            }
            if not failed:
                report["stop"] = "no rejected picks" if current.doc["objects"] else "no tracks"
                break
            if i == rounds or len(row["frames"]) >= 32:
                report["stop"] = "round limit" if i == rounds else "camera limit"
                break
            scores = rescan.rank(current, failed, sweep, ids)
            row["scores"] = scores
            if not scores or (max(scores.values()) <= 0 and selection == "ranked"):
                report["stop"] = "no unused frames" if not scores else "no positive view score"
                break
            choice = max(scores, key=scores.get) if selection == "ranked" else min(scores)
            row["selected"] = choice
            remaining = sorted([*row["frames"], choice])
            source = root / f"scan-{i + 1}.zip"
            rescan.build(source, rescan.subset(sweep, ids, remaining), remaining, detector)
            previous, previous_trials = current, trials
            current = rescan.read(source, sweep, ids)
        (root / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recording", type=Path, help="RGB-D scan recording directory or YCB-Video BOP test ZIP"
    )
    parser.add_argument(
        "--scene", type=int, choices=range(48, 60), help="YCB-Video scene for a BOP archive"
    )
    start = parser.add_mutually_exclusive_group()
    start.add_argument(
        "--initial", type=int, default=4, help="Number of starting frames (default 4)"
    )
    start.add_argument(
        "--from-scan", type=Path, help="Continue an existing calibrated scan from this recording"
    )
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--selection", choices=["ranked", "next"], default="ranked")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("-o", "--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    if args.scene is None:
        sweep, ids = rescan.recording(args.recording)
    else:
        sweep, ids = sweep_from_zip(args.recording, args.scene)
    result = run(
        sweep,
        ids,
        Segmenter(device=args.device),
        args.output,
        initial=args.initial,
        rounds=args.rounds,
        source=args.from_scan,
        selection=args.selection,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

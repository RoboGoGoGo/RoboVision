"""Compare RGB cuboid fits with and without a first-view check on YCB-Video clips."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from evaluate_twins import evaluate
from real_capture import camera_k, movie
from real_score import Reference

import robovision as rv
from robovision.box_source import _register_keys
from robovision.registration import _cv
from robovision.video import decode

# Nominal longest edges (metres), rounded from oriented YCB model bounds.
LENGTHS = {2: 0.214, 3: 0.176, 8: 0.089}
WINDOWS = [(0, 60), (0, 24), (12, 36), (24, 48), (36, 60)]


def score(ref, j, keys, held, directory):
    start = keys[0]
    code = ref.poses[start][j]["obj_id"]
    result = {
        "scene": ref.root,
        "id": code,
        "first": start,
        "length": len(keys),
        "longest_m": LENGTHS[code],
    }
    # Generate the RGB clip before registration. Only the first mask and
    # pinhole calibration are provided. Sensor depth is never read by the fit.
    clip = movie(ref.z, ref.root, keys, directory)
    stop = {}
    try:
        with closing(decode(clip)) as stream:
            selected = rv.keyframes(
                stream,
                ref.mask(start, j),
                intrinsics=camera_k(ref.camera[start], 1),
                limit=16,
                min_motion=0.045,
                plane_recoveries=[],
                tracking_stop=stop,
            )
        selected, registration, points = _register_keys(selected)
    except ValueError as exc:
        result.update(baseline={"error": str(exc)}, checked={"error": str(exc)})
        return result
    result["keyframes"] = [k.index for k in selected]
    if stop:
        result["tracking_stop"] = stop
    for name, samples in [("baseline", None), ("checked", points)]:
        if stop and name == "baseline":
            result[name] = {"error": stop["reason"]}
            continue
        try:
            scan = rv.fit_box_views(
                [k.frame for k in selected],
                alignment=registration,
                samples=samples,
                longest=LENGTHS[code],
            )
            scan.save(directory / name)
        except ValueError as exc:
            result[name] = {"error": str(exc)}
            continue
        index = scan.fusion["sweep"]["retained"][0]
        anchor = keys[selected[index].index]
        node = rv.Node.from_scan(directory / name)
        result[name] = evaluate(node, anchor, j, ref, held)
        result[name]["size_m"] = scan.size.tolist()
        if name == "checked":
            result["first_view_check"] = scan.fusion["box"]["first_view_check"]
    return result


def run(job):
    archive, models, scene, j, begin, end = job
    _cv().setNumThreads(2)
    with ZipFile(archive) as z, ZipFile(models) as m, TemporaryDirectory() as folder:
        ref = Reference(z, m, scene, 1)
        keys = sorted(ref.camera, key=int)
        held = keys[2::5]
        inputs = [k for k in keys if k not in held][begin:end]
        return score(ref, j, inputs, held, Path(folder))


def jobs(archive, models):
    with ZipFile(archive) as z, ZipFile(models) as m:
        for scene in range(48, 60):
            root = f"test/{scene:06d}"
            ref = Reference(z, m, root, 1)
            keys = sorted(ref.camera, key=int)
            inputs = [k for k in keys if k not in keys[2::5]]
            for j, obj in enumerate(ref.poses[inputs[0]]):
                if obj["obj_id"] not in LENGTHS:
                    continue
                for begin, end in WINDOWS:
                    if ref.info[inputs[begin]][j]["visib_fract"] >= 0.95:
                        yield archive, models, root, j, begin, end


def summary(rows):
    methods = ("baseline", "checked")
    paired = [r for r in rows if all("error" not in r[key] for key in methods)]
    metrics = ("full_iou", "visible_iou", "span_error", "surface_f1_10mm")
    return {
        "attempts": len(rows),
        "accepted": {k: sum("error" not in r[k] for r in rows) for k in methods},
        "paired": len(paired),
        "improved_full": sum(r["checked"]["full_iou"] > r["baseline"]["full_iou"] for r in paired),
        "unchanged_full": sum(
            r["checked"]["full_iou"] == r["baseline"]["full_iou"] for r in paired
        ),
        "paired_medians": {
            key: {
                m: float(np.median([r[key][m] for r in paired])) if paired else None
                for m in metrics
            }
            for key in methods
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="ycbv_test_bop19.zip")
    parser.add_argument("models", type=Path, help="ycbv_models.zip")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run, list(jobs(args.archive, args.models))))
    report = {"summary": summary(rows), "clips": rows}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))

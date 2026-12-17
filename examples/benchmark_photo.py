"""Time complete RGB capture and compare placement with optional sensor assistance."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from evaluate_scene import frames, score

import robovision as rv


def sparse(depth):
    """Five fixed locations independent of annotations and detector output."""
    h, w = depth.shape
    samples = []
    for a, b in ((2, 2), (1, 1), (1, 3), (3, 1), (3, 3)):
        u, v = w * a // 4, h * b // 4
        patch = depth[max(0, v - 2) : v + 3, max(0, u - 2) : u + 3]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if len(valid):
            samples.append((u, v, float(np.median(valid))))
    return samples


def summary(rows):
    errors = [e * 1000 for r in rows for e in r["errors_m"]]

    def percentiles(seq):
        return np.percentile(seq, [50, 90]).round(2).tolist() if seq else None

    return {
        "frames": len(rows),
        "failures": sum("failure" in r for r in rows),
        "targets": sum(r["targets"] for r in rows),
        "matches": len(errors),
        "other_nodes": sum(r.get("objects", 0) for r in rows) - len(errors),
        "center_mm_p50_p90": percentiles(errors),
        "capture_ms_p50_p90": percentiles([r["ms"] for r in rows if "failure" not in r]),
        "clean_after_refine": sum(r.get("issues") == [] for r in rows),
        "peak_allocated_mib": max((r.get("peak_mib", 0) for r in rows), default=0) or None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", choices=("maskrcnn", "grounded", "hybrid"), default="grounded")
    parser.add_argument("--frame", choices=("first", "middle"), default="middle")
    parser.add_argument("--assistance", choices=("none", "sparse", "calibrated"), default="none")
    parser.add_argument("--tabletop", action="store_true")
    for key in ("detector", "sam", "depth", "clip"):
        parser.add_argument("--" + key + "-dir", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    detector = rv.Segmenter(
        args.backend, device=args.device, detector_dir=args.detector_dir, sam_dir=args.sam_dir
    )
    predictor = rv.IndoorDepth(device=args.device, model_dir=args.depth_dir)
    clip = rv.Recognizer(device=args.device, model_dir=args.clip_dir)
    cuda = args.device.startswith("cuda")
    if cuda:
        import torch

    rows = []
    for root, frame, image, depth, k, _, truth in frames(
        args.directory, middle=args.frame == "middle"
    ):
        row = {"scene": root, "frame": frame, "targets": len(truth), "errors_m": []}
        options = {"tabletop": args.tabletop, "predictor": predictor, "recognizer": clip}
        if args.assistance != "none":
            options["anchors"] = sparse(depth)
            row["anchor_count"] = len(options["anchors"])
        if args.assistance == "calibrated":
            options["intrinsics"] = k
        # Warm the actual models once. Exclude archive reads, scoring, repair and file writes.
        if not rows:
            detector(image)
            predictor(image)
            clip.rank(image, mask=np.indices(depth.shape)[0] > 0)
        if cuda:
            torch.cuda.synchronize(args.device)
            torch.cuda.reset_peak_memory_stats(args.device)
        start = perf_counter()
        try:
            observations = detector(image)
            scene = rv.capture(image, instances=observations, **options)
        except ValueError as exc:
            row["failure"] = str(exc)
        if cuda:
            torch.cuda.synchronize(args.device)
        row["ms"] = round((perf_counter() - start) * 1000, 2)
        if cuda:
            row["peak_mib"] = round(torch.cuda.max_memory_allocated(args.device) / 2**20)
        if "failure" not in row:
            row["objects"] = sum(n.role in ("object", "container") for n in scene.nodes)
            row["errors_m"] = score(scene, observations, truth)
            row["issues"] = rv.validate(rv.refine(scene))["issues"]
            scene.save(args.output / root.split("/")[-1])
        rows.append(row)
        print(root, frame, row.get("failure", len(row["errors_m"])), row["ms"], flush=True)
    report = {k: getattr(args, k) for k in ("backend", "frame", "device", "assistance", "tabletop")}
    if cuda:
        report["gpu"] = torch.cuda.get_device_name(args.device)
    report.update(rows=rows, summary=summary(rows))
    (args.output / "benchmark.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["summary"])
    if report["summary"]["failures"]:
        raise SystemExit("Some captures failed. See benchmark.json.")


if __name__ == "__main__":
    main()

"""Summarize local copies of Proxima-1 demo metadata without fetching or running assets."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path


def summarize(root):
    hashes = {}

    def read(name):
        raw = (root / name).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        return json.loads(raw)

    bundle = read("bundle.json")
    manifest = read("sim_scene_manifest.json")
    report = read("sim_report.json")
    if not bundle["id"] == manifest["scene_id"] == report["scene_id"]:
        raise ValueError(f"Mixed scene identities in {root}")
    objects = manifest["objects"]
    stats = report["failure_stats"]
    tests = report["plausibility"]["tests"]
    dynamic = {o["body_name"] for o in objects if o["is_dynamic"]}
    if (
        len(objects) != stats["exported_object_count"]
        or len(dynamic) != stats["final_dynamic_count"]
        or len({o["body_name"] for o in objects}) != len(objects)
    ):
        raise ValueError(f"Manifest and report disagree in {root}")
    counts = {}
    for key in ("T1", "T2", "T3", "T4"):
        rows = tests[key]["per_object"]
        bodies = {o["body_name"] for o in rows}
        expected = len(dynamic) if key == "T1" else tests[key]["metrics"]["tested_count"]
        if not bodies <= dynamic or len(bodies) != len(rows) or len(rows) != expected:
            raise ValueError(f"Invalid body sample for {key} in {root}")
        counts[key] = dict(Counter(o["verdict"] for o in rows))
    return {
        "scene": bundle["id"],
        "sha256": hashes,
        "frame": manifest["coordinate_frame"],
        "textures": bundle["hasTextures"],
        "pbr_maps": bundle["hasPbrMaps"],
        "exported": len(objects),
        "visual_paths": len({o["visual_glb"] for o in objects}),
        "roles": dict(Counter(o["role"] for o in objects)),
        "intended_movable": stats["intended_movable_count"],
        "dynamic": len(dynamic),
        "dynamic_wake_on_interaction": sum(
            o["is_dynamic"] and o["wake_on_interact"] for o in objects
        ),
        "dynamic_with_colliders": sum(o["is_dynamic"] and bool(o["colliders"]) for o in objects),
        "shifted_over_1mm": sum(o["pose_offset_mm"] > 1 for o in objects),
        "max_offset_mm": max(o["pose_offset_mm"] for o in objects),
        "settle_seconds": tests["T1"]["metrics"]["sim_duration_s"],
        "max_drift_m": tests["T1"]["metrics"]["max_drift_m"],
        "snagged": sum(o["snagged"] for o in tests["T4"]["per_object"]),
        "object_verdicts": counts,
        "scene_verdicts": {k: v["verdict"] for k, v in tests.items()},
        "overall": report["plausibility"]["overall_verdict"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    results = [summarize(root) for root in parser.parse_args().directories]
    if len({r["scene"] for r in results}) != len(results):
        parser.error("Duplicate scene")
    print(json.dumps(sorted(results, key=lambda r: r["scene"]), indent=2, allow_nan=False))

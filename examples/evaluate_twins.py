"""Compare reloaded GLBs on the reserved views of real_capture.py's RGB-D clips."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from evaluate_surfaces import pose
from PIL import Image
from real_capture import camera_k
from real_metrics import diameter, fscore, overlap, samples
from real_score import Reference

import robovision as rv
from robovision.appearance import project_base_color
from robovision.preview import _mesh

# Closed packages, bottles, cans and the drill. IDs group results after fitting.
TARGETS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15}


def _transform(row):
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = pose(row)
    return transform


def evaluate(node, anchor, instance, ref, held):
    fusion = node.evidence["scan"]["fusion"]
    mesh = _mesh(node.visual)
    target = ref.poses[anchor][instance]
    code = target["obj_id"]
    # Keep the original pose error. Transfer between ground truth cameras
    # only, without centering, rescaling or fitting against any test masks.
    object_from_asset = np.linalg.inv(_transform(target)) @ fusion["first_camera_from_asset"]
    full, visible = [], []
    for key in held:
        camera = _transform(ref.poses[key][instance]) @ object_from_asset
        k = camera_k(ref.camera[key], 1)
        mask = ref.mask(key, instance, False)
        _, prediction = project_base_color(mesh, camera, k, mask.shape)
        full.append(overlap(mask, prediction))
        visible.append(overlap(ref.mask(key, instance), prediction))
    mesh.apply_transform(object_from_asset)
    true_size = ref.dims[str(code)]["diameter"] * 0.001
    return {
        "anchor": anchor,
        "full_iou": float(np.median(full)),
        "visible_iou": float(np.median(visible)),
        "full_per_view": full,
        "span_error": abs(diameter(mesh.vertices) / true_size - 1),
        "surface_f1_10mm": fscore(samples(mesh), ref.truth(code)),
        "triangles": len(mesh.faces),
    }


def run(directory, row, ref, out):
    take = rv.Recording.load(directory)
    keys = sorted(ref.camera, key=int)
    if row["held_out"] != keys[2::5] or row["inputs"] != [k for k in keys if k not in keys[2::5]]:
        raise ValueError("Unexpected frame split")
    if max(r["frame"] for r in take.data["frames"]) >= len(row["inputs"]):
        raise ValueError("Frame outside input clip")
    for old in take.scene().nodes:
        if old.visual is None or "view_indices" not in old.evidence:
            continue
        index = old.evidence["view_indices"][0]
        frame = take.data["frames"][index]
        anchor = row["inputs"][frame["frame"]]
        mask = np.asarray(Image.open(BytesIO(take.read(frame["objects"][old.name]["mask"])))) > 0
        score, j = max(
            (overlap(mask, ref.mask(anchor, k)), k) for k in range(len(ref.poses[anchor]))
        )
        code = ref.poses[anchor][j]["obj_id"]
        if score < 0.5 or code not in TARGETS:
            continue
        path = out / Path(ref.root).name / old.name
        # Pass no object class, dimensions, ground truth pose or evaluation data.
        report = rv.export_twin(directory, path, select=old.name)
        item = {
            "scene": ref.root,
            "track": old.name,
            "label": old.label,
            "id": code,
            "status": report["status"],
            "source_mask_iou": score,
            "held_out": row["held_out"],
            "baseline": evaluate(old, anchor, j, ref, row["held_out"]),
        }
        if report["status"] == "built":
            node = rv.Node.from_scan(path)
            first = node.evidence["scan"]["fusion"]["sweep"]["video_frames"][0]
            item.update(
                selection=report["selection"],
                reference=report["reference"],
                input_fit=report["metrics"]["mask_iou"],
                twin=evaluate(node, row["inputs"][first], j, ref, row["held_out"]),
            )
        else:
            item["reason"] = report["reason"]
        yield item


def summary(items):
    built = [r for r in items if "twin" in r]
    result = {
        "tested": len(items),
        "built": len(built),
        "review": len(items) - len(built),
        "held_out_projections": sum(len(t["held_out"]) for t in built),
    }
    if built:
        for field in ("full_iou", "visible_iou", "surface_f1_10mm", "span_error", "triangles"):
            result[field] = {
                key: float(np.median([t[key][field] for t in built]))
                for key in ("baseline", "twin")
            }
        result["improved_full_iou"] = sum(
            t["twin"]["full_iou"] > t["baseline"]["full_iou"] for t in built
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("captures", type=Path, help="A real_capture.py output containing video-depth")
    p.add_argument("archive", type=Path, help="ycbv_test_bop19.zip")
    p.add_argument("models", type=Path, help="ycbv_models.zip")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    rows = json.loads((a.captures / "capture.json").read_text())["rows"]
    a.output.mkdir(parents=True)
    items = []
    with ZipFile(a.archive) as archive, ZipFile(a.models) as models:
        for row in rows:
            if row["mode"] != "video-depth" or row.get("error"):
                continue
            ref = Reference(archive, models, row["scene"], 1)
            directory = a.captures / Path(ref.root).name / row["mode"] / "recording"
            for item in run(directory, row, ref, a.output):
                items.append(item)
                print(
                    item["scene"],
                    item["track"],
                    item["id"],
                    item.get("selection", "review"),
                    item.get("reference"),
                    round(item["baseline"]["full_iou"], 3),
                    round(item.get("twin", {}).get("full_iou", 0), 3),
                    flush=True,
                )
    result = {"summary": summary(items), "rows": items}
    (a.output / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["summary"])


if __name__ == "__main__":
    main()

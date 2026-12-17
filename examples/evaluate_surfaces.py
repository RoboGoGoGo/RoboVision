"""Compare single-view box and mesh silhouettes in the input and a second YCB-V view."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import roboassets as ra
import robographics as rg
from benchmark_photo import sparse
from evaluate_real import photo
from evaluate_scene import frames

import robovision as rv


def pose(row):
    return np.asarray(row["cam_R_m2c"]).reshape(3, 3), np.asarray(row["cam_t_m2c"]) * 0.001


def direction(row):
    r, t = pose(row)
    return -(r.T @ t) / np.linalg.norm(t)


def second_view(source, poses, info):
    """Choose by viewing angle alone among frames where this object is at least half visible."""
    candidates = []
    axis = direction(source)
    for key in sorted(poses, key=int):
        for i, p in enumerate(poses[key]):
            if p["obj_id"] != source["obj_id"] or info[key][i]["visib_fract"] < 0.5:
                continue
            angle = float(np.degrees(np.arccos(np.clip(axis @ direction(p), -1, 1))))
            if angle >= 15:
                candidates.append((abs(angle - 30), key, i, angle))
    return min(candidates)[1:] if candidates else None


def target_camera(camera, source, target, k):
    # Transfer the camera, never align a reconstruction to the annotated object center.
    a, x = pose(source)
    b, y = pose(target)
    change = b @ a.T
    rotation = change @ camera.basis.T
    eye = np.array([0, 0, camera.height_m]) - rotation.T @ (y - change @ x)
    return rg.Camera(
        tuple(eye), tuple(eye + rotation[2]), up=tuple(-rotation[1]), intrinsics=tuple(k)
    )


def overlap(renderer, model, camera, mask):
    foreground = renderer.render(model, camera).instance > 0
    return float((foreground & mask).sum() / max(1, (foreground | mask).sum()))


def objects(scene):
    skins = scene.skins()
    return {
        node.name: ra.Visuals(
            [node.place], skins={node.name: skins[node.name]} if node.visual else {}
        ).scene
        for node in scene.nodes
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resolution", type=int, default=48)
    parser.add_argument(
        "--monocular",
        action="store_true",
        help="Predict depth from RGB while keeping the same camera and masks",
    )
    parser.add_argument("--depth-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--anchors", action="store_true", help="Correct monocular scale at five fixed pixels"
    )
    args = parser.parse_args()
    if args.anchors and not args.monocular:
        parser.error("--anchors requires --monocular")
    if args.depth_dir and not args.monocular:
        parser.error("--depth-dir requires --monocular")
    predictor = (
        rv.IndoorDepth(device=args.device, model_dir=args.depth_dir) if args.monocular else None
    )
    args.output.mkdir(parents=True, exist_ok=False)
    renderer = rg.Renderer(640, 480, shadow_size=256)
    rows = []
    elapsed = []
    with ZipFile(args.directory / "ycbv_test_bop19.zip") as data:
        for root, frame, rgb, depth, k, up, truth in frames(args.directory, middle=True):
            key = str(int(frame))
            options = {
                "instances": [rv.Instance("object", 1.0, mask) for mask, _ in truth],
                "intrinsics": k,
                "up": up,
                "depth": depth if predictor is None else None,
                "predictor": predictor,
                "anchors": sparse(depth) if args.anchors else None,
            }
            boxes = rv.capture(rgb, **options)
            start = perf_counter()
            mesh = rv.capture(rgb, **options, mesh=True, resolution=args.resolution)
            elapsed.append(perf_counter() - start)
            path = args.output / root.split("/")[-1]
            mesh.save(path)
            mesh = rv.Scene.load(path)
            models = {"box": objects(boxes), "mesh": objects(mesh)}
            nodes = {n.name: n for n in mesh.nodes}
            poses, info, cameras = [
                json.loads(data.read(f"{root}/{n}.json"))
                for n in ("scene_gt", "scene_gt_info", "scene_camera")
            ]
            indices = [j for j, item in enumerate(info[key]) if item["visib_fract"] >= 0.5]
            for i, j in enumerate(indices):
                source = poses[key][j]
                name = f"object_{i:03d}"
                node = nodes.get(name)
                row = {
                    "scene": root,
                    "object": source["obj_id"],
                    "frame": frame,
                    "glb_bytes": len(node.visual) if node and node.visual else 0,
                    "triangles": node.evidence.get("scan", {}).get("triangles", 0) if node else 0,
                }
                views = [("source", key, j, mesh.camera.render_camera())]
                second = second_view(source, poses, info)
                if second:
                    other, idx, angle = second
                    intrinsics = np.array(cameras[other]["cam_K"])[[0, 4, 2, 5]]
                    target = target_camera(mesh.camera, source, poses[other][idx], intrinsics)
                    row.update(other_frame=other, angle_deg=angle)
                    views.append(("second", other, idx, target))
                for view, number, index, camera in views:
                    full = (
                        np.asarray(photo(data, f"{root}/mask/{int(number):06d}_{index:06d}.png"))
                        > 0
                    )
                    for kind, group in models.items():
                        row[f"{view}_{kind}"] = (
                            overlap(renderer, group[name], camera, full) if name in group else 0.0
                        )
                rows.append(row)
            print(root, len(indices), round(elapsed[-1], 3), flush=True)
    metrics = {
        "resolution": args.resolution,
        "depth": "sparse" if args.anchors else "monocular" if args.monocular else "sensor",
        "targets": len(rows),
        "reconstructed": sum(r["glb_bytes"] > 0 for r in rows),
        "median_capture_ms": round(float(np.median(elapsed)) * 1000, 2),
    }
    for name in (
        "glb_bytes",
        "triangles",
        "angle_deg",
        "source_box",
        "source_mesh",
        "second_box",
        "second_mesh",
    ):
        values = [r[name] for r in rows if name in r]
        metrics[name] = {"n": len(values), "median": float(np.median(values)) if values else None}
    result = {"metrics": metrics, "rows": rows, "capture_seconds": elapsed}
    (args.output / "surfaces.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

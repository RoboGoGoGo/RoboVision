"""Run detection and export on public BOP RGB and depth data, without object annotations."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from evaluate_real import photo
from PIL import Image
from real_perception import load

import robovision as rv
from robovision.recording import Writer, entities_for, world_from_first
from robovision.registration import _cv


def save_photo(root, image, instances, depth, options, *, adjust=True):
    scene = rv.capture(image, instances=instances, depth=depth, mesh=True, **options)
    if adjust and not scene.evidence.get("unanchored"):
        scene = rv.refine(scene, limit=0.03, joint=True)
    scene.save(root)
    writer = Writer(root, "photo")
    row = writer.frame(0, np.asarray(image), depth=depth, pose=world_from_first(scene.camera))
    tracks = []
    for i, item in enumerate(instances):
        key = f"object_{i:03d}"
        writer.observe(row, key, item)
        tracks.append((key, item.label))
    writer.finish(
        entities=entities_for(scene, tracks), calibration={"intrinsics": scene.camera.intrinsics}
    )
    return scene


def camera_k(camera, scale):
    k = np.asarray(camera["cam_K"])[[0, 4, 2, 5]].astype(float)
    k[:2] *= scale
    k[2:] = (k[2:] + 0.5) * scale - 0.5
    return k


def movie(z, root, keys, out):
    cv = _cv()
    path = out / "clip.avi"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("Need an MJPEG encoder")
    try:
        for i, key in enumerate(keys):
            name = f"{int(key):06d}.png"
            rgb = photo(z, f"{root}/rgb/{name}").convert("RGB")
            writer.write(cv.cvtColor(np.asarray(rgb), cv.COLOR_RGB2BGR))
            (out / f"{i:06d}.png").write_bytes(z.read(f"{root}/depth/{name}"))
    finally:
        writer.release()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="ycbv_test_bop19.zip or hope_val_realsense.zip")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=[
            "rgb",
            "rgb-k",
            "rgb-k-anchor",
            "depth",
            "video",
            "video-depth",
            "video-colmap",
            "video-anchor",
            "video-k-anchor",
        ],
    )
    parser.add_argument("--depth-model", choices=("indoor", "da3"))
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--scenes", nargs="+", type=int)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument(
        "--tracking",
        choices=("flow", "auto"),
        default="flow",
        help="The original video benchmark used optical flow",
    )
    parser.add_argument("--allow-unanchored", action="store_true")
    parser.add_argument("--scan-all", action="store_true")
    parser.add_argument(
        "--as-captured",
        action="store_true",
        help="Keep original photo placements without joint scene refinement",
    )
    parser.add_argument(
        "--perception", type=Path, help="Cached first-frame predictions from real_perception.py"
    )
    for name in ("detector", "sam", "depth"):
        parser.add_argument("--" + name + "-dir", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    hope = args.archive.name == "hope_val_realsense.zip"
    modes = args.mode or (["rgb", "depth"] if hope else ["rgb", "depth", "video", "video-depth"])
    if hope and any(mode.startswith("video") for mode in modes):
        raise ValueError("Use HOPE for single photos")
    if (
        args.perception
        and args.threshold is not None
        and not any(m.startswith("video") for m in modes)
    ):
        raise ValueError("Set the threshold when building the perception cache")
    if args.perception and args.depth_model is None and any(m.startswith("rgb-k") for m in modes):
        raise ValueError("Specify --depth-model to recompute depth with supplied intrinsics")
    detector = predictor = None
    if not args.perception or any(mode.startswith("video") for mode in modes):
        detector = rv.Segmenter(
            "hybrid", device=args.device, detector_dir=args.detector_dir, sam_dir=args.sam_dir
        )
    use_cache_depth = args.perception and args.depth_model is None
    if (any(m.startswith("rgb") for m in modes) and not use_cache_depth) or any(
        m.startswith("video") and m != "video-depth" for m in modes
    ):
        model = rv.MetricDepth if args.depth_model == "da3" else rv.IndoorDepth
        predictor = model(device=args.device, model_dir=args.depth_dir)
    video_predictor = predictor
    results = {
        "archive": args.archive.name,
        "steps": args.steps,
        "tracking": args.tracking,
        "depth_model": "cached" if use_cache_depth else args.depth_model or "indoor",
        "threshold": args.threshold,
        "refine_photos": not args.as_captured,
        "allow_unanchored": args.allow_unanchored,
        "scan_all": args.scan_all,
        "rows": [],
    }
    with ZipFile(args.archive) as z:
        for file in sorted(f for f in z.namelist() if f.endswith("/scene_camera.json")):
            root = file.rsplit("/", 1)[0]
            if args.scenes and int(Path(root).name) not in args.scenes:
                continue
            cameras = json.loads(z.read(file))
            keys = sorted(cameras, key=int)
            # Fixed by index before inspecting annotations. Both video modes see the same stream.
            held = keys[1:] if hope else keys[2::5]
            inputs = [k for k in keys if k not in held]
            c = cameras[inputs[0]]
            k = camera_k(c, 0.5 if hope else 1.0)
            filename = f"{int(inputs[0]):06d}.png"
            image = photo(z, f"{root}/rgb/{filename}").convert("RGB")
            depth = photo(z, f"{root}/depth/{filename}")
            if hope:
                image = image.resize((960, 540), Image.Resampling.LANCZOS)
                depth = depth.resize(image.size, Image.Resampling.NEAREST)
            measured = np.asarray(depth, dtype=float) * c["depth_scale"] * 0.001
            instances = None
            if args.perception:
                instances, estimated = load(
                    args.perception / f"{Path(root).name}.npz", f"{root}/rgb/{filename}"
                )

                if use_cache_depth:

                    def predictor(image, depth=estimated):
                        return depth

            clip = None
            with TemporaryDirectory(dir=args.output) as work:
                for mode in modes:
                    saved = args.output / Path(root).name / mode
                    scene_dir = saved / "recording"
                    saved.mkdir(parents=True)
                    row = {
                        "scene": root,
                        "mode": mode,
                        "held_out": held,
                        "inputs": inputs if mode.startswith("video") else inputs[:1],
                    }
                    start = perf_counter()
                    try:
                        anchors = None
                        if mode in ("rgb-k-anchor", "video-anchor", "video-k-anchor"):
                            u, v = image.width // 2, image.height // 2
                            # One axial range at a fixed location, without searching for a good pixel.
                            if not measured[v, u] > 0:
                                raise ValueError("Missing center depth")
                            anchors = [(u, v, float(measured[v, u]))]
                        if mode.startswith("video"):
                            clip = clip or movie(z, root, inputs, Path(work))
                            options = (
                                {
                                    "intrinsics": k,
                                    "up": np.reshape(c["cam_R_w2c"], (3, 3))[:, 2],
                                    "sensor_dir": Path(work),
                                    "depth_scale": c["depth_scale"] * 0.001,
                                }
                                if mode == "video-depth"
                                else {
                                    "predictor": video_predictor,
                                    "registration": "native" if mode == "video" else "colmap",
                                    "anchors": anchors,
                                    "intrinsics": k if mode == "video-k-anchor" else None,
                                }
                            )
                            rv.video_scene(
                                clip,
                                scene_dir,
                                device=args.device,
                                detector=detector,
                                threshold=args.threshold,
                                tabletop=True,
                                min_views=5,
                                tracking=args.tracking,
                                limit=12,
                                record=True,
                                preview=None,
                                **options,
                            )
                        else:
                            if instances is None:
                                instances = detector(image, threshold=args.threshold)
                            save_photo(
                                scene_dir,
                                image,
                                instances,
                                measured if mode == "depth" else None,
                                {
                                    "allow_unanchored": args.allow_unanchored,
                                    "scan_all": args.scan_all,
                                    "intrinsics": None if mode == "rgb" else k,
                                    "anchors": anchors,
                                    "predictor": None if mode == "depth" else predictor,
                                },
                                adjust=not args.as_captured,
                            )
                        scene = rv.Scene.load(scene_dir)
                        row["validation"] = rv.validate(scene, steps=args.steps)
                        row.update(rv.export_assets(scene_dir, saved / "library"))
                        row["seconds"] = round(perf_counter() - start, 3)
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        row["error"] = str(exc)
                    results["rows"].append(row)
                    print(
                        root,
                        mode,
                        row.get("unique_assets"),
                        row.get("validation", {}).get("ok"),
                        str(row.get("error", ""))[:120],
                        flush=True,
                    )
                    (args.output / "capture.json").write_text(
                        json.dumps(results, indent=2, allow_nan=False) + "\n"
                    )


if __name__ == "__main__":
    main()

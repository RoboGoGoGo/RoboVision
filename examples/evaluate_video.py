"""Rebuild tabletop scenes from public YCB-V sequences with automatic masks."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from evaluate_real import photo

import robovision as rv


def evaluate(archive, root, folder, detector, args):
    cameras = json.loads(archive.read(root + "/scene_camera.json"))
    keys = sorted(cameras, key=int)
    first = cameras[keys[0]]
    k = np.asarray(first["cam_K"])[[0, 4, 2, 5]]
    up = np.reshape(first["cam_R_w2c"], (3, 3))[:, 2]
    from robovision.registration import _cv

    cv = _cv()
    path = folder / "source.avi"
    stream = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
    if not stream.isOpened():
        raise RuntimeError("Install OpenCV with MJPEG support")
    try:
        for i, key in enumerate(keys):
            image = photo(archive, f"{root}/rgb/{int(key):06d}.png")
            stream.write(cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR))
            (folder / f"{i:06d}.png").write_bytes(archive.read(f"{root}/depth/{int(key):06d}.png"))
    finally:
        stream.release()
    out = folder / "scene"
    result = rv.video_scene(
        path,
        out,
        intrinsics=k,
        up=up,
        sensor_dir=folder,
        depth_scale=first["depth_scale"] * 0.001,
        device=args.device,
        detector=detector,
        tabletop=True,
        min_views=5,
        limit=12,
        steps=args.steps,
        preview=None,
    )
    # Evaluate identities and mask accuracy separately from contact stability.
    tracks = json.loads((out / "tracks.json").read_text())
    indices = json.loads((out / "cameras.json").read_text())["frame_indices"]
    gt = json.loads(archive.read(root + "/scene_gt.json"))
    used = {n.name for n in rv.Scene.load(out).nodes}
    matches = []
    for track in tracks:
        if track["name"] not in used:
            continue
        hits = {}
        for obs in track["observations"]:
            key = keys[indices[obs["view"]]]
            mask = cv.imread(str(out / obs["mask"]), cv.IMREAD_GRAYSCALE) > 0
            for j, obj in enumerate(gt[key]):
                truth = (
                    np.asarray(photo(archive, f"{root}/mask_visib/{int(key):06d}_{j:06d}.png")) > 0
                )
                iou = float((truth & mask).sum() / (truth | mask).sum())
                hits.setdefault(obj["obj_id"], []).append(iou)
        best = max(hits, key=lambda j: np.median(hits[j]))
        matches.append(
            {"track": track["name"], "target": best, "median_iou": float(np.median(hits[best]))}
        )
    result.update(matches=matches, targets=len(gt[keys[0]]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--detector-dir", type=Path)
    parser.add_argument("--sam-dir", type=Path)
    parser.add_argument("--steps", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    detector = rv.Segmenter(
        "hybrid", device=args.device, detector_dir=args.detector_dir, sam_dir=args.sam_dir
    )
    rows = []
    with ZipFile(args.directory / "ycbv_test_bop19.zip") as archive:
        for key in sorted(archive.namelist()):
            if not key.endswith("/scene_camera.json"):
                continue
            root = key.rsplit("/", 1)[0]
            folder = args.output / Path(root).name
            folder.mkdir()
            row = {"scene": root}
            try:
                row.update(evaluate(archive, root, folder, detector, args))
            except ValueError as exc:
                row.update(error=str(exc))
            rows.append(row)
            print(
                root,
                row.get("objects"),
                row.get("validation", {}).get("ok"),
                row.get("error"),
                flush=True,
            )
            (args.output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()

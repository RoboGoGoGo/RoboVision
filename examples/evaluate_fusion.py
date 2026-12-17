"""Compare automatic multi-view fits on the same unseen YCB-V cameras as evaluate_surfaces."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import robographics as rg
from evaluate_real import photo
from evaluate_surfaces import overlap, pose, second_view

import robovision as rv


def select(cameras, exclude):
    # Camera annotations control test sampling only. No camera pose is passed to registration.
    keys = sorted(cameras, key=int)
    first = keys[len(keys) // 2]
    centers = {}
    for key, c in cameras.items():
        centers[key] = -np.reshape(c["cam_R_w2c"], (3, 3)).T @ np.array(c["cam_t_w2c"]) * 0.001
    picked = [first]
    for _ in range(9):
        choices = []
        for k in keys:
            if k in exclude or min(np.linalg.norm(centers[k] - centers[i]) for i in picked) < 0.05:
                continue
            distance = np.linalg.norm(centers[k] - centers[picked[-1]])
            if distance < 0.35:
                choices.append((abs(distance - 0.18), k))
        if not choices:
            break
        picked.append(min(choices)[1])
    return picked, float(np.linalg.norm(centers[first] - centers[picked[1]]))


def metric_camera(scan, source, target, k):
    a, x = pose(source)
    b, y = pose(target)
    change = np.eye(4)
    change[:3, :3] = b @ a.T
    change[:3, 3] = y - change[:3, :3] @ x
    p = change @ np.array(scan.fusion["first_camera_from_asset"])
    eye = -p[:3, :3].T @ p[:3, 3]
    return rg.Camera(tuple(eye), tuple(eye + p[2, :3]), up=tuple(-p[1, :3]), intrinsics=tuple(k))


def benchmark(args):
    renderer = rg.Renderer(640, 480, shadow_size=256)
    with ZipFile(args.directory / "ycbv_test_bop19.zip") as z:
        for path in sorted(n for n in z.namelist() if n.endswith("/scene_camera.json")):
            root = path.rsplit("/", 1)[0]
            cameras, poses, info = [
                json.loads(z.read(f"{root}/{name}.json"))
                for name in ("scene_camera", "scene_gt", "scene_gt_info")
            ]
            first = sorted(cameras, key=int)[len(cameras) // 2]
            targets = [
                (p, second_view(p, poses, info))
                for j, p in enumerate(poses[first])
                if info[first][j]["visib_fract"] >= 0.5
            ]
            keys, baseline = select(cameras, {target[0] for _, target in targets})
            frames = []
            for key in keys:
                c = cameras[key]
                name = f"{int(key):06}.png"
                image = photo(z, f"{root}/rgb/{name}")
                depth = np.asarray(photo(z, f"{root}/depth/{name}")) * c["depth_scale"] * 0.001
                frames.append(
                    rv.Frame.capture(
                        image, intrinsics=np.array(c["cam_K"])[[0, 4, 2, 5]], depth=depth
                    )
                )
            up = np.reshape(cameras[first]["cam_R_w2c"], (3, 3))[:, 2]
            for mode in ("depth", "rgb"):
                if mode == "rgb":
                    frames = [replace(f, depth=None) for f in frames]
                start = perf_counter()
                try:
                    reg = rv.register(frames, baseline=baseline if mode == "rgb" else None)
                except ValueError as exc:
                    for obj, _ in targets:
                        yield {
                            "scene": root,
                            "item": obj["obj_id"],
                            "mode": mode,
                            "error": str(exc),
                        }
                    continue
                reg_time = perf_counter() - start
                for obj, (other, idx, angle) in targets:
                    item = obj["obj_id"]
                    full = np.asarray(photo(z, f"{root}/mask/{int(other):06d}_{idx:06d}.png")) > 0
                    intrinsics = np.array(cameras[other]["cam_K"])[[0, 4, 2, 5]]
                    masked = []
                    ids = []
                    for i, (frame, key) in enumerate(zip(frames, keys, strict=True)):
                        j = next(j for j, p in enumerate(poses[key]) if p["obj_id"] == item)
                        mask = (
                            np.asarray(photo(z, f"{root}/mask_visib/{int(key):06d}_{j:06d}.png"))
                            > 0
                        )
                        if mask.sum() >= 100:
                            masked.append(replace(frame, mask=mask))
                            ids.append(i)
                    row = {
                        "scene": root,
                        "item": item,
                        "mode": mode,
                        "inputs": keys,
                        "held_out": other,
                        "angle_deg": angle,
                        "views": len(ids),
                        "registration_s": reg_time,
                    }
                    subset = replace(
                        reg,
                        poses=tuple(reg.poses[i] for i in ids),
                        diagnostics=tuple(reg.diagnostics[i] for i in ids),
                    )
                    for use_prior, kind in ((False, "geometry"), (True, "completion")):
                        try:
                            start = perf_counter()
                            scan = rv.fuse(
                                masked,
                                alignment=subset,
                                up=up,
                                device=args.device,
                                completion=("detailed" if args.detailed else True)
                                if use_prior
                                else False,
                            )
                            if use_prior:
                                row["prior"] = scan.fusion["completion"]
                            row[kind + "_s"] = perf_counter() - start
                            camera = metric_camera(scan, obj, poses[other][idx], intrinsics)
                            model = rg.Scene()
                            out = args.output / f"{root.split('/')[-1]}-{item}-{mode}-{kind}.glb"
                            out.write_bytes(scan._encode(False)[1])
                            rg.load_asset(out).add_to(model)
                            row[kind] = overlap(renderer, model, camera, full)
                        except ValueError as exc:
                            row[kind + "_error"] = str(exc)
                    yield row
                print(root, mode, len(keys), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--detailed", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = list(benchmark(args))
    (args.output / "fusion.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    for mode in ("depth", "rgb"):
        cohort = [r for r in rows if r["mode"] == mode]
        for kind in ("geometry", "completion"):
            print(
                mode,
                kind,
                len(cohort),
                "median IoU",
                np.median([r.get(kind, 0.0) for r in cohort]),
                "failures",
                sum(kind not in r for r in cohort),
            )


if __name__ == "__main__":
    main()

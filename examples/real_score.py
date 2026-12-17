"""Score actual exported assets on real, unseen BOP frames and reference surfaces."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import roboassets as ra
import robographics as rg
import trimesh as tm
from evaluate_real import photo
from evaluate_surfaces import direction, pose, target_camera
from PIL import Image
from real_capture import camera_k
from real_metrics import assignment, diameter, fscore, overlap, samples, summary

import robovision as rv
from robovision.recording import world_from_first


def surface(item):
    payload = item.visual()
    if payload is None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.glb"
            ra.export(item.asset, path)
            payload = path.read_bytes()
    mesh = tm.load(BytesIO(payload), file_type="glb", force="mesh", process=False)
    mesh.vertices = mesh.vertices[:, [0, 2, 1]] * [1, -1, 1]
    if "visual" in item.data:
        # Match the rigid skin convention in roboassets.import_mesh.
        offset = mesh.bounds.mean(axis=0)
        offset[2] = mesh.bounds[0, 2]
        mesh.apply_translation(-offset)
    return mesh


class Reference:
    def __init__(self, z, models, root, scale):
        self.z = z
        self.models = models
        self.scale = scale
        self.root = root
        self.camera, self.poses, self.info = [
            json.loads(z.read(f"{root}/{name}.json"))
            for name in ("scene_camera", "scene_gt", "scene_gt_info")
        ]
        order = [tuple(p["obj_id"] for p in row) for row in self.poses.values()]
        if len(set(order)) != 1:
            raise ValueError("Need consistently ordered instances within a BOP scene")
        self.dims = json.loads(models.read("models_eval/models_info.json"))

        self.cache = {}

    def truth(self, code):
        if code in self.cache:
            return self.cache[code]
        data = self.models.read(f"models_eval/obj_{code:06d}.ply")
        self.cache[code] = samples(tm.load(BytesIO(data), file_type="ply", process=False)) * 0.001
        return self.cache[code]

    def mask(self, key, j, visible=True):
        kind = "mask_visib" if visible else "mask"
        im = photo(self.z, f"{self.root}/{kind}/{int(key):06d}_{j:06d}.png")
        if self.scale != 1:
            im = im.resize(
                (round(im.width * self.scale), round(im.height * self.scale)),
                Image.Resampling.NEAREST,
            )
        return np.asarray(im) > 0

    def targets(self, row):
        first = row["inputs"][0]
        targets = []
        for j, p in enumerate(self.poses[first]):
            if self.info[first][j]["visib_fract"] < 0.5:
                continue
            choices = []
            for k in row["held_out"]:
                if self.info[k][j]["visib_fract"] < 0.5:
                    continue
                angle = float(
                    np.degrees(
                        np.arccos(np.clip(direction(p) @ direction(self.poses[k][j]), -1, 1))
                    )
                )
                if angle >= 15:
                    choices.append((abs(angle - 30), k, angle))
            target = {"instance": j, "id": p["obj_id"]}
            if choices:
                _, k, angle = min(choices)
                target.update(held_out=k, angle_deg=angle)
            targets.append(target)
        return targets


def scores(ref, row, objects, frames, directory, renderer, preview):
    first = row["inputs"][0]
    validation = row.get("validation", {})
    result = {
        "scene": ref.root,
        "mode": row["mode"],
        "source": first,
        "targets": ref.targets(row),
        "exports": len(objects),
        "clean": validation.get("ok", False),
        "physics_steps": validation.get("simulation", {}).get("steps", 0),
        "issues": validation.get("issues", []),
    }
    if row.get("error"):
        result["error"] = row["error"]
        return result
    # Match once at the source frame, so no hidden test image chooses a track.
    keys = list(objects)
    gt = [ref.mask(first, t["instance"]) for t in result["targets"]]
    matrix = np.zeros((len(keys), len(gt)))
    for i, name in enumerate(keys):
        if name in frames:
            matrix[i] = [overlap(frames[name], truth) for truth in gt]
    for i, t in assignment(matrix):
        name = keys[i]
        node, item, camera = objects[name]
        target = result["targets"][t]
        j = target["instance"]
        source = ref.poses[first][j]
        rot, trans = pose(source)
        gt_points = ref.truth(target["id"]) @ rot.T + trans
        mesh = surface(item)
        place = item.place(center=node.translation, yaw=node.yaw)
        mesh.apply_transform(np.linalg.inv(world_from_first(camera)) @ place.root)
        center = mesh.bounds.mean(axis=0)
        points = samples(mesh)
        span = diameter(mesh.vertices)
        true_span = ref.dims[str(target["id"])]["diameter"] * 0.001
        target.update(
            track=name,
            label=item.label,
            mask_iou=float(matrix[i, t]),
            skin="visual" in item.data,
            center_mm=float(1000 * np.linalg.norm(center - trans)),
            span_mm=span * 1000,
            actual_span_mm=true_span * 1000,
            size_error=abs(span / true_span - 1),
            surface_f1=fscore(points, gt_points),
            centered_f1=fscore(points - center + trans, gt_points),
        )
        if "held_out" not in target:
            continue
        k = target["held_out"]
        other = ref.poses[k][j]
        view = target_camera(camera, source, other, camera_k(ref.camera[k], ref.scale))
        skin = item.skin()
        visual = ra.Visuals([place], skins={place.name: skin} if skin else {})
        frame = renderer.render(visual.scene, view)
        truth = ref.mask(k, j, False)
        target["test_iou"] = overlap(frame.instance > 0, truth)
        if preview:
            prediction = Image.fromarray(
                np.where((frame.instance > 0)[:, :, None], frame.rgb, 235).astype(np.uint8)
            )
            prediction.save(directory / f"{name}.png")
    return result


def evaluate(args):
    meta = json.loads((args.capture / "capture.json").read_bytes())
    hope = meta["archive"] == "hope_val_realsense.zip"
    renderer = None
    with (
        ZipFile(args.directory / meta["archive"]) as archive,
        ZipFile(args.directory / ("hope_models.zip" if hope else "ycbv_models.zip")) as models,
    ):
        for row in meta["rows"]:
            mode = row["mode"]
            name = Path(row["scene"]).name
            ref = Reference(archive, models, row["scene"], 0.5 if hope else 1.0)
            if renderer is None and any("held_out" in t for t in ref.targets(row)):
                renderer = rg.Renderer(960 if hope else 640, 540 if hope else 480, shadow_size=512)
            if set(row["inputs"]) & set(row["held_out"]):
                raise ValueError("Input and test frames overlap")
            source = args.capture / name / mode
            dest = args.output / name / mode
            dest.mkdir(parents=True)
            if row.get("error"):
                yield scores(ref, row, {}, {}, dest, renderer, False)
                continue
            take = rv.Recording.load(source / "recording")
            scene = take.scene()
            first = take.data["frames"][0]
            if first["frame"] != 0:
                raise ValueError("Recording does not start at the source frame")
            masks = {}
            with ra.ObservationLibrary(source / "library") as lib:
                objects = {}
                for node in scene.nodes:
                    item = lib.get(take.id, node.name)
                    if item.record() != node.record or item.visual() != node.visual:
                        raise ValueError("Catalog disagrees with reconstructed model")
                    if node.role not in ("object", "container"):
                        continue
                    objects[node.name] = (node, item, scene.camera)
                    if node.name in first["objects"]:
                        with Image.open(
                            BytesIO(take.read(first["objects"][node.name]["mask"]))
                        ) as im:
                            masks[node.name] = np.asarray(im) > 0
                yield scores(ref, row, objects, masks, dest, renderer, not args.no_images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Directory holding the BOP image and model archives"
    )
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--no-images", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for result in evaluate(args):
        rows.append(result)
        print(
            result["scene"],
            result["mode"],
            sum("track" in t for t in result["targets"]),
            flush=True,
        )
    overview = {
        mode: summary([r for r in rows if r["mode"] == mode])
        for mode in sorted({r["mode"] for r in rows})
    }
    print(json.dumps(overview, indent=2))
    capture = json.loads((args.capture / "capture.json").read_bytes())
    settings = {
        k: capture[k]
        for k in (
            "archive",
            "tracking",
            "depth_model",
            "threshold",
            "steps",
            "scan_all",
            "refine_photos",
            "allow_unanchored",
        )
        if k in capture
    }
    (args.output / "scores.json").write_text(
        json.dumps(
            {"settings": settings, "summary": overview, "rows": rows}, indent=2, allow_nan=False
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

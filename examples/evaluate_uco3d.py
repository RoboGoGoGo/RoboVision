"""Evaluate reloaded GLBs from uCO3D on four video frames excluded from reconstruction.

The RGB path samples the original MP4 without access to calibration or masks.
Reference poses are used only to compare camera coordinate systems in evaluation.
"""

import argparse
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2 as cv
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

import robovision as rv
from robovision.appearance import project_base_color
from robovision.reconstruction import SurfaceError


def _array(blob):
    return np.frombuffer(blob, "<f4").astype(float)


def _pose(row):
    # uCO3D stores PyTorch3D row-vector extrinsics with X left and Y up.
    flip = np.diag([-1.0, -1.0, 1.0])
    pose = np.eye(4)
    pose[:3, :3] = flip @ _array(row["_viewpoint_R"]).reshape(3, 3).T
    pose[:3, 3] = flip @ _array(row["_viewpoint_T"])
    return pose


def _centers(poses):
    return -np.einsum("nji,nj->ni", poses[:, :3, :3], poses[:, :3, 3])


def _interpolate(times, poses, queries):
    """Interpolate reference cameras onto the RGB sampling times, with clamped endpoints."""
    queries = np.clip(queries, times[0], times[-1])
    centers = _centers(poses)
    points = np.column_stack([np.interp(queries, times, x) for x in centers.T])
    rotation = Rotation.from_matrix(poses[:, :3, :3])
    result = np.tile(np.eye(4), (len(queries), 1, 1))
    result[:, :3, :3] = Slerp(times, rotation)(queries).as_matrix()
    result[:, :3, 3] = -np.einsum("nij,nj->ni", result[:, :3, :3], points)
    return result


def held_out(inputs, annotations):
    """Choose the annotated frame nearest the midpoint of four separated input gaps."""
    if len(inputs) != 16 or np.any(np.diff(inputs) <= 1):
        raise ValueError("Expected a 16-frame sweep with gaps")
    selected = []
    for i in (1, 5, 9, 13):
        left, right = inputs[i : i + 2]
        choices = np.flatnonzero((annotations > left) & (annotations < right))
        if not len(choices):
            raise ValueError("Missing a held-out annotation inside a sampling gap")
        selected.append(int(choices[np.argmin(np.abs(annotations[choices] - (left + right) / 2))]))
    return selected


def _decode(path, indices, shape, gray=False):
    stream = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
    try:
        for i in indices:
            if not stream.set(cv.CAP_PROP_POS_FRAMES, int(i)):
                raise ValueError("Unable to seek video")
            ok, image = stream.read()
            if (
                not ok
                or round(stream.get(cv.CAP_PROP_POS_FRAMES)) != i + 1
                or image.shape[:2] != shape
            ):
                raise ValueError("Video and calibration disagree")
            yield image[:, :, 0] if gray else cv.cvtColor(image, cv.COLOR_BGR2RGB)
    finally:
        stream.release()


class Sequence:
    """Read the published uCO3D preview camera format, without executing dataset code."""

    def __init__(self, root, db, path):
        self.path = path
        self.name = path.parent.name
        self.category = path.parts[-3]
        self.mask = path.with_name("mask_video.mkv")
        self.cloud = path.with_name("segmented_point_cloud.ply")
        meta = db.execute(
            "SELECT * FROM sequence_annots WHERE sequence_name=?", (self.name,)
        ).fetchone()
        if meta is None or meta["_video_path"] != path.relative_to(root).as_posix():
            raise ValueError("Wrong sequence metadata")
        self.rows = db.execute(
            "SELECT * FROM frame_annots WHERE sequence_name=? AND _viewpoint_R IS NOT NULL ORDER BY frame_number",
            (self.name,),
        ).fetchall()
        # Some preview annotations repeat a timestamp. Keep the earliest
        # frame annotation for that exposure before interpolating rotations.
        self.rows = [
            row
            for i, row in enumerate(self.rows)
            if i == 0 or row["frame_timestamp"] != self.rows[i - 1]["frame_timestamp"]
        ]
        self.up = _array(meta["_alignment_R"]).reshape(3, 3)[:, 1]
        self.poses = np.stack([_pose(r) for r in self.rows])
        self.times = np.array([r["frame_timestamp"] for r in self.rows])
        self.shape = tuple(int(x) for x in np.frombuffer(self.rows[0]["_image_size"], "<i4"))
        stream = cv.VideoCapture(str(path))
        try:
            self.fps = stream.get(cv.CAP_PROP_FPS)
            count = round(stream.get(cv.CAP_PROP_FRAME_COUNT))
        finally:
            stream.release()
        if not 0 < self.fps < np.inf or count < 32 or np.any(np.diff(self.times) <= 0):
            raise ValueError("Invalid video or annotations")
        self.indices = np.rint(self.times * self.fps).astype(int)
        self.training = np.linspace(0, count - 1, 16).round().astype(int)
        self.targets = held_out(self.training, self.indices)
        self.reference = _interpolate(self.times, self.poses, self.training / self.fps)

    def rectify(self, image, j):
        r = self.rows[j]
        if r["_viewpoint_intrinsics_format"] != "ndc_isotropic":
            raise ValueError("Unsupported uCO3D intrinsics")
        h, w = self.shape
        width, height = (round(x * 640 / max(h, w)) for x in (w, h))
        scale = np.array([width / w, height / h])
        f = _array(r["_viewpoint_focal_length"]) * min(h, w) / 2 * scale
        c = (np.array([w, h]) - _array(r["_viewpoint_principal_point"]) * min(h, w)) / 2 * scale
        k = np.array([[f[0], 0, c[0]], [0, f[1], c[1]], [0, 0, 1]])
        distortion = _array(r["_viewpoint_colmap_distortion_coeffs"])
        reduced = cv.resize(image, (width, height), interpolation=cv.INTER_AREA)
        return cv.undistort(reduced, k, distortion), (*f, *c)

    def images(self, *, masks=False):
        path = self.mask if masks else self.path
        for j, frame in zip(
            self.targets, _decode(path, self.indices[self.targets], self.shape, masks), strict=True
        ):
            image, k = self.rectify(frame, j)
            yield j, image > 127 if masks else image, k

    def capture(self, scanner, mode, flat_base=False):
        label = self.category.replace("_", " ")
        if mode in ("rgb", "refined"):
            return scanner.video(self.path, label=label, flat_base=flat_base)
        rgb = _decode(self.path, self.training, self.shape)
        masks = (
            _decode(self.mask, self.training, self.shape, True) if mode == "masks" else [None] * 16
        )
        views = []
        for i, image, mask in zip(self.training, rgb, masks, strict=True):
            j = np.abs(self.indices - i).argmin()
            pixels, k = self.rectify(image, j)
            if mask is not None:
                mask = self.rectify(mask, j)[0] > 127
            views.append(rv.Frame(pixels, k, mask=mask))
        poses = self.reference @ np.linalg.inv(self.reference[0])
        alignment = rv.Registration(tuple(poses), ({"method": "uco3d"},), "arbitrary")
        up = self.reference[0, :3, :3] @ self.up
        scan = scanner.scan(views, alignment, up=up, label=label, flat_base=flat_base)
        scan.fusion["sweep"]["video_frames"] = self.training.tolist()
        return scan


def sequences(root):
    root = Path(root).resolve()
    uri = (root / "metadata.sqlite").as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.row_factory = sqlite3.Row
        paths = sorted(root.glob("*/*/*/rgb_video.mp4"), key=lambda p: p.parts[-3])
        if not paths:
            raise ValueError("No uCO3D videos. Run examples/huggingface_data.py first")
        for path in paths:
            yield Sequence(root, db, path)


def similarity(predicted, reference):
    """Fit one similarity using retained training cameras only. No target masks or object points."""
    orientations = predicted[:, :3, :3]
    actual = reference[:, :3, :3]
    u, _, vt = np.linalg.svd(np.einsum("nji,njk->ik", actual, orientations))
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    source = _centers(predicted)
    target = _centers(reference)
    a = source - source.mean(0)
    b = target - target.mean(0)
    spread = np.sum(a * a)
    if spread <= 1e-12:
        raise ValueError("Insufficient camera separation for alignment")
    scale = np.sum((a @ rotation.T) * b) / spread
    if not 0 < scale < np.inf:
        raise ValueError("No positive scale for the predicted camera trajectory")
    transform = np.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = target.mean(0) - scale * rotation @ source.mean(0)
    cos = (np.einsum("nij,nij->n", orientations, actual @ rotation) - 1) / 2
    angles = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return transform, float(np.median(angles))


def silhouette(mesh, pose, k, shape):
    """Rasterize the union of projected triangles, including the back faces."""
    xyz = mesh.vertices @ pose[:3, :3].T + pose[:3, 3]
    uv = (xyz[:, :2] / np.maximum(xyz[:, 2:], 1e-8)) * k[:2] + k[2:]
    uv = np.rint(uv * 16).clip(-1e7, 1e7).astype(np.int32)
    valid = (xyz[mesh.faces, 2] > 1e-6).all(1)
    image = np.zeros(shape, np.uint8)
    for triangle in uv[mesh.faces[valid]]:
        cv.fillConvexPoly(image, triangle, 1, shift=4)
    return image > 0


def registered(sequence, directory):
    node = rv.Node.from_scan(directory)
    report = node.evidence["scan"]
    fusion = report["fusion"]
    sweep = fusion["sweep"]
    if not np.array_equal(sweep["video_frames"], sequence.training):
        raise ValueError("Different input frames from the evaluation protocol")
    retained = sweep["retained"]
    poses = np.asarray(fusion["camera_from_first"])
    match, angle = similarity(poses, sequence.reference[retained])
    camera = np.asarray(fusion["first_camera_from_asset"])
    # The saved glTF is Y up. Restore the simulation's Z-up basis.
    mesh = trimesh.load(Path(directory) / "model.glb", force="mesh", process=False)
    mesh.apply_transform([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    if not np.allclose(mesh.bounds, node.place.asset.bounds, atol=1e-5, rtol=1e-5):
        raise ValueError("Visual and simulation bounds disagree")
    mesh.apply_transform(match @ camera)
    return mesh, report, angle


def surface_distances(points, samples):
    """Evaluate both directions after camera alignment, in units of the robust cloud diagonal."""
    for xyz in (points, samples):
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError("Expected finite 3D cloud and surface samples")
    scale = np.linalg.norm(np.ptp(np.percentile(points, [2, 98], axis=0), axis=0))
    if not 0 < scale < np.inf:
        raise ValueError("Invalid segmented cloud")
    distance = cKDTree(samples).query(points)[0] / scale
    reverse = cKDTree(points).query(samples)[0] / scale
    return {
        "cloud_median_distance": round(float(np.median(distance)), 5),
        "cloud_within_5pct": round(float(np.mean(distance <= 0.05)), 5),
        "surface_p90_distance": round(float(np.percentile(reverse, 90)), 5),
        "surface_within_5pct": round(float(np.mean(reverse <= 0.05)), 5),
    }


def _review_tiles(rgb, foreground, color, rendered, projected):
    """Crop paired observations at exactly the same scale for Studio."""
    overlay = np.zeros((*foreground.shape, 4), np.uint8)
    overlay[projected & foreground] = [65, 79, 99, 255]
    overlay[projected & ~foreground] = [245, 94, 36, 255]
    overlay[~projected & foreground] = [61, 141, 220, 255]
    y, x = np.nonzero(projected | foreground | rendered)
    side = int(max(np.ptp(y), np.ptp(x)) * 1.08) + 2
    left = (int(x.min()) + int(x.max()) - side) // 2
    top = (int(y.min()) + int(y.max()) - side) // 2

    def tile(data):
        crop = Image.fromarray(data).crop((left, top, left + side, top + side))
        return np.asarray(crop.resize((256, 256), Image.Resampling.LANCZOS))

    source = tile(np.dstack([rgb, foreground.astype(np.uint8) * 255]))
    model = tile(np.dstack([color, rendered.astype(np.uint8) * 255]))
    return tile(overlay), np.vstack([source, model])


def _save_review(directory, tiles):
    # Keep reference pixels outside the asset itself.
    folder = directory.parent / ".robovision" / directory.name
    folder.mkdir(parents=True, exist_ok=True)
    for filename, strip in zip(
        ("checks.webp", "colors.webp"), zip(*tiles, strict=True), strict=True
    ):
        with NamedTemporaryFile("wb", dir=folder, delete=False) as temp:
            Image.fromarray(np.hstack(strip)).save(temp, format="WEBP", quality=92)
        Path(temp.name).replace(folder / filename)


def _targets(sequence, mesh, appearance):
    targets = []
    tiles = []
    frames = sequence.images() if appearance else None
    for j, mask, k in sequence.images(masks=True):
        if mask.sum() < 32:
            raise ValueError("Empty evaluation mask")
        projection = silhouette(mesh, sequence.poses[j], k, mask.shape)
        iou = (projection & mask).sum() / (projection | mask).sum()
        target = {"frame": int(sequence.indices[j]), "iou": round(float(iou), 5)}
        if frames is not None:
            index, rgb, _ = next(frames)
            if index != j or rgb.shape[:2] != mask.shape:
                raise ValueError("Held-out RGB and silhouette disagree")
            color, rendered = project_base_color(mesh, sequence.poses[j], k, mask.shape)
            hit = rendered & mask
            target["overlap_pixels"] = int(hit.sum())
            target["rgb_mae"] = (
                round(float(np.abs(rgb[hit].astype(float) - color[hit]).mean()), 4)
                if hit.any()
                else None
            )
            tiles.append(_review_tiles(rgb, mask, color, rendered, projection))
        targets.append(target)
    return targets, tiles


def score(sequence, directory, mode, flat_base=False, appearance=False, texture="local"):
    mesh, report, angle = registered(sequence, directory)
    fusion = report["fusion"]
    method = fusion["registration"][0]["method"]
    selection = fusion["sweep"]["masks"]
    expected = {
        "rgb": ("da3", "slimsam"),
        "refined": ("da3", "slimsam"),
        "calibrated": ("uco3d", "slimsam"),
        "masks": ("uco3d", "supplied"),
    }
    if (method, selection) != expected[mode] or fusion["object_label"] != sequence.category.replace(
        "_", " "
    ):
        raise ValueError("Saved scan does not match the requested category and mode")
    refinement = next(
        (r for r in fusion["registration"] if r.get("method") == "feature_refinement"), None
    )
    if (refinement is not None) != (mode == "refined"):
        raise ValueError("Saved scan does not match the requested refinement mode")
    if ("flat_base" in fusion) != flat_base:
        raise ValueError("Saved scan does not match the requested base assumption")
    selection = report.get("texture", {})
    requested = (
        "patches"
        if selection.get("fallback") == "patch_memory_limit"
        else selection.get("selection", "local")
    )
    if requested != texture:
        raise ValueError("Saved scan does not match the requested texture mode")
    targets, tiles = _targets(sequence, mesh, appearance)
    if tiles:
        if not report.get("sha256", {}).get("model.glb"):
            raise ValueError("Appearance review requires a scan with checksums")
        _save_review(Path(directory), tiles)
    points = trimesh.load(sequence.cloud, process=False).vertices
    return {
        "category": sequence.category,
        "sequence": sequence.name,
        "views": report["views"],
        "triangles": report["triangles"],
        "texture_coverage": round(report["projected_area_fraction"], 5),
        "median_rotation_error_deg": round(angle, 4),
        "targets": targets,
        **({"review_sha256": report["sha256"]["model.glb"]} if tiles else {}),
        **(
            {
                "texture": {
                    k: selection[k]
                    for k in (
                        "selection",
                        "observed_edges",
                        "initial_seams",
                        "seams",
                        "changed_faces",
                        "fallback",
                    )
                    if k in selection
                }
            }
            if texture == "patches"
            else {}
        ),
        **surface_distances(points, mesh.sample(32768, seed=42)),
        **({"flat_base": fusion["flat_base"]} if flat_base else {}),
        **(
            {"refinement": refinement, "edge_recovery": fusion["sweep"].get("edge_recovery", False)}
            if refinement is not None
            else {}
        ),
    }


def summarize(rows):
    iou = np.array([[t["iou"] for t in entry["targets"]] for entry in rows])
    loaded = [r for r in rows if "error" not in r]
    result = {
        "clips": len(rows),
        "loaded": len(loaded),
        "test_views": int(iou.size),
        "views_at_50": int((iou >= 0.5).sum()),
        "views_at_75": int((iou >= 0.75).sum()),
        "objects_at_50": int((np.median(iou, axis=1) >= 0.5).sum()),
        "median_iou": round(float(np.median(iou)), 5),
    }
    colors = [
        t["rgb_mae"] for row in loaded for t in row["targets"] if t.get("rgb_mae") is not None
    ]
    if any("rgb_mae" in t for row in loaded for t in row["targets"]):
        result["rgb_views"] = len(colors)
        result["median_rgb_mae"] = round(float(np.median(colors)), 4) if colors else None
    if loaded:
        for key in (
            "cloud_median_distance",
            "cloud_within_5pct",
            "surface_within_5pct",
            "surface_p90_distance",
            "median_rotation_error_deg",
            "texture_coverage",
        ):
            result[key] = round(float(np.median([r[key] for r in loaded])), 5)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Downloaded uco3d directory")
    parser.add_argument("output", type=Path, help="Output directory for scans and scores")
    parser.add_argument("--mode", choices=["rgb", "refined", "calibrated", "masks"], default="rgb")
    parser.add_argument(
        "--flat-base", action="store_true", help="Test the horizontal support assumption separately"
    )
    parser.add_argument(
        "--appearance",
        action="store_true",
        help="Compare unlit GLB color on held-out RGB frames and write local Studio review images",
    )
    parser.add_argument(
        "--texture",
        choices=["local", "patches"],
        default="local",
        help="Select source photographs per triangle or in coherent patches",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    for name in ("pose", "sam", "depth"):
        parser.add_argument(f"--{name}-dir", type=Path)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument(
        "--resume", action="store_true", help="Reuse existing scans of the same mode"
    )
    stage.add_argument(
        "--score-only", action="store_true", help="Evaluate scans already in OUTPUT/<category>"
    )
    args = parser.parse_args()
    cv.setNumThreads(1)
    scanner = rv.ObjectScanner(
        device=args.device,
        pose_dir=args.pose_dir,
        sam_dir=args.sam_dir,
        depth_dir=args.depth_dir,
        refine=args.mode == "refined",
    )
    args.output.mkdir(exist_ok=True, parents=True)
    if not args.score_only and not args.resume and any(args.output.glob("*/scan.json")):
        parser.error("Choose a new output directory or use --resume or --score-only")
    report = evaluate(args, scanner)
    print(json.dumps(report["summary"]))


def _publish(path, data):
    """Expose a complete snapshot even when another process reads during a write."""
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as out:
        out.write(payload)
    Path(out.name).replace(path)


def evaluate(args, scanner):
    total = sum(1 for _ in args.root.glob("*/*/*/rgb_video.mp4"))
    rows = []
    current = None
    started = time.time_ns() // 1_000_000

    def publish(status):
        _publish(
            args.output / "progress.json",
            {
                "schema": "robovision/run/1",
                "mode": args.mode,
                **({"flat_base": True} if args.flat_base else {}),
                **({"texture": "patches"} if args.texture == "patches" else {}),
                "started_ms": started,
                "updated_ms": time.time_ns() // 1_000_000,
                "total": total,
                "status": status,
                "current": current,
                "failed": [r["category"] for r in rows if "error" in r],
                "rows": rows,
            },
        )

    try:
        publish("running")
        for sequence in sequences(args.root):
            dest = args.output / sequence.category
            current = sequence.category
            publish("running")
            if not args.score_only and not (args.resume and dest.exists()):
                if dest.exists():
                    raise ValueError(
                        "Use a new output directory for each run, or --score-only to evaluate an existing run"
                    )
                try:
                    sequence.capture(scanner, args.mode, args.flat_base).save(
                        dest, texture=args.texture
                    )
                except (SurfaceError, ValueError) as exc:
                    print(sequence.category, "reconstruction failed", exc, flush=True)
            if dest.exists():
                row = score(
                    sequence, dest, args.mode, args.flat_base, args.appearance, args.texture
                )
                print(sequence.category, [round(t["iou"], 2) for t in row["targets"]], flush=True)
            else:
                row = {
                    "category": sequence.category,
                    "sequence": sequence.name,
                    "error": "missing_scan",
                    "targets": [
                        {"frame": int(sequence.indices[j]), "iou": 0.0} for j in sequence.targets
                    ],
                }
            rows.append(row)
            current = None
        report = {"mode": args.mode, "summary": summarize(rows), "rows": rows}
        if args.flat_base:
            report["flat_base"] = True
        if args.texture == "patches":
            report["texture"] = "patches"
        _publish(args.output / "scores.json", report)
    except BaseException:
        publish("failed")
        raise
    publish("complete")
    return report


if __name__ == "__main__":
    main()

"""Check a stationary product against later uCO3D views using camera alignment only."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import trimesh
from evaluate_uco3d import (
    _interpolate,
    _save_review,
    _targets,
    registered,
    sequences,
    similarity,
    surface_distances,
)
from PIL import Image, ImageDraw, ImageFont

import robovision as rv
from robovision.preview import _mesh, render_scan
from robovision.product_detection import _image, image_digest
from robovision.recording import encode


def save_studio(directory, metrics, fps, scan_digest):
    """Bind the two image strips to the exact saved scan and its reserved frames."""
    folder = directory.parent / ".robovision" / directory.name
    sidecar = {
        "schema": "robovision/product-checks/1",
        "sequence": metrics["sequence"],
        "fps": fps,
        "scan_sha256": scan_digest,
        "sha256": {
            name: sha256((folder / name).read_bytes()).hexdigest()
            for name in ("colors.webp", "checks.webp")
        },
        "inputs": metrics["input_frames"],
        **metrics["joint"],
    }
    with NamedTemporaryFile("wb", dir=folder, delete=False) as temp:
        temp.write(encode(sidecar))
    Path(temp.name).replace(folder / "orbit.json")


def targets(sequence, last_input):
    # Reserve the 16-view scan inputs and its four standard checks, even
    # when the corresponding older scan is unavailable. Exclude the 14
    # diagnostic views used during development of the water bottle fit.
    index = sequence.indices
    eligible = index > last_input + 10
    eligible &= np.abs(index[:, None] - sequence.training).min(1) > 3
    eligible[sequence.targets] = False
    if sequence.name == "70-1164-44120":
        development = np.linspace(np.searchsorted(index, 318), len(index) - 1, 14, dtype=int)
        eligible[development] = False
    choices = np.flatnonzero(eligible)
    if len(choices) < 24:
        raise ValueError("Need at least 24 unused views after the orbit")
    return choices[np.linspace(0, len(choices) - 1, 24).round().astype(int)]


def axis_errors(fusion, reference, up):
    # Assumes the product stands upright in the dataset's aligned scene.
    poses = np.asarray(fusion["camera_from_first"]) @ fusion["first_camera_from_asset"]
    cosine = (poses[:, :3, 2] * (reference[:, :3, :3] @ up)).sum(1)
    degrees = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
    return {
        "axis_error_deg": degrees.round(3).tolist(),
        "median_axis_error_deg": round(float(np.median(degrees)), 3),
        "max_axis_error_deg": round(float(degrees.max()), 3),
    }


def evaluate(sequence, directory, *, baseline=None, independent=None, preview=False):
    node = rv.Node.from_scan(directory)
    scan = node.evidence["scan"]
    fusion = scan["fusion"]
    twin = fusion["twin"]
    if twin["pose_source"] != "joint_profile_da3" or not twin.get("tracking"):
        raise ValueError("Expected a video processed with twin --orbit")
    fingerprint = twin["tracking"].get("first_frame_sha256")
    if not fingerprint and twin.get("detection"):
        fingerprint = twin["detection"]["views"][0]["image_sha256"]
    if not fingerprint or image_digest(_image(sequence.path)) != fingerprint:
        raise ValueError("The first RGB frame does not match the source of this scan")
    inputs = np.asarray(fusion["sweep"]["video_frames"])
    if not np.array_equal(inputs, [r["frame"] for r in twin["tracking"]["keyframes"]]):
        raise ValueError("Tracking timestamps disagree with the camera path")
    reference = _interpolate(sequence.times, sequence.poses, inputs / sequence.fps)
    match, angle = similarity(np.asarray(fusion["camera_from_first"]), reference)
    mesh = _mesh(node.visual)
    pose = match @ fusion["first_camera_from_asset"]
    mesh.apply_transform(pose)
    axis = pose[:3, 2] / np.linalg.norm(pose[:3, 2])
    points = trimesh.load(sequence.cloud, process=False).vertices
    sequence.targets = targets(sequence, inputs[-1])

    def quality(model, report, rotation, folder=None):
        rows, tiles = _targets(sequence, model, appearance=bool(folder))
        if tiles:
            _save_review(folder, tiles)
        iou = [r["iou"] for r in rows]
        return {
            "glb_sha256": report["sha256"]["model.glb"],
            "input_views": report["views"],
            "triangles": report["triangles"],
            "median_camera_error_deg": round(rotation, 4),
            "median_iou": round(float(np.median(iou)), 5),
            "minimum_iou": min(iou),
            **surface_distances(points, model.sample(32768, seed=42)),
            "targets": rows,
        }

    result = {
        "sequence": sequence.name,
        "category": sequence.category,
        "reference": twin["reference"],
        "scale_source": fusion["scale_source"],
        "input_frames": inputs.tolist(),
        "joint": {
            "upright_error_deg": round(
                float(np.rad2deg(np.arccos(np.clip(axis @ sequence.up, -1, 1)))), 4
            ),
            **axis_errors(fusion, reference, sequence.up),
            **quality(mesh, scan, angle, directory if preview else None),
        },
    }
    if independent:
        other = rv.Node.from_scan(independent).evidence["scan"]["fusion"]
        if (
            other["twin"]["pose_source"] != "independent_profile_fits"
            or other["twin"]["source_views_sha256"] != twin["source_views_sha256"]
        ):
            raise ValueError("Independent fits require identical source views and masks")
        result["independent"] = {
            "reference": other["twin"]["reference"],
            **axis_errors(other, reference, sequence.up),
        }
    if baseline:
        model, report, rotation = registered(sequence, baseline)
        result["full_clip_scan"] = quality(model, report, rotation)
    if preview:
        save_studio(directory, result, sequence.fps, node.evidence["scan_sha256"])
    return result


def comparison(directory, baseline, metrics, path):
    """Compare the reloadable models, native contact profile and held-out projections."""
    node = rv.Node.from_scan(directory)
    report = node.evidence["scan"]
    radial = node.place.asset.radial
    if not radial or not report.get("preview") or not baseline:
        raise ValueError("Comparison requires a preview, a radial asset and a baseline")
    ink, muted, teal = "#162c46", "#496078", "#006b63"
    board = Image.new("RGB", (1360, 980), "#f1f5f9")
    draw = ImageDraw.Draw(board)

    def text(x, y, string, size=22, color=ink, bold=False, anchor="lm"):
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        draw.text((x, y), string, fill=color, font=font, anchor=anchor)

    def place(image, x, y, width, height, bounds=None):
        image = image.convert("RGBA")
        image = image.crop(bounds or image.getbbox())
        image.thumbnail((width, height), Image.Resampling.LANCZOS)
        board.paste(image, (x - image.width // 2, y - image.height // 2), image.getchannel("A"))

    text(34, 46, "RoboVision    /    From video to a rigid product", 34, bold=True)
    text(
        34,
        94,
        f"uCO3D   {metrics['sequence']}     •     {metrics['reference']}     •     "
        f"{report['size_m'][2] * 1000:.0f} mm height from {metrics['scale_source']}",
        22,
        muted,
    )
    previous, current = metrics["full_clip_scan"], metrics["joint"]
    for i, (title, caption) in enumerate(
        [
            ("RGB frame", "Masked input"),
            ("Earlier scan", f"{previous['median_iou']:.1%} median IoU"),
            ("Fitted asset", f"{current['median_iou']:.1%} median IoU"),
            ("Contact profile", f"{len(radial.sections)} sections / {radial.sides} sides"),
        ]
    ):
        x = 33 + 326 * i
        draw.rounded_rectangle((x, 135, x + 313, 606), 14, fill="white")
        text(x + 157, 170, title, 24, bold=True, anchor="mm")
        text(x + 157, 568, caption, 21, teal if i == 2 else muted, bold=i == 2, anchor="mm")
    place(Image.open(directory / "source.webp"), 190, 370, 290, 318)
    place(render_scan(baseline, overview=True), 516, 370, 290, 318)
    place(render_scan(directory, overview=True), 842, 370, 290, 318)
    outer = [(0, radial.foot), *((top, radius) for top, radius, _ in radial.sections)]
    factor = min(318 / outer[-1][0], 135 / max(r for _, r in outer))
    for i, ((z0, r0), (z1, r1)) in enumerate(zip(outer, outer[1:], strict=False)):
        polygon = [
            (1168 + sign * r * factor, 529 - z * factor)
            for sign, z, r in ((1, z0, r0), (1, z1, r1), (-1, z1, r1), (-1, z0, r0))
        ]
        draw.polygon(polygon, fill=("#a0ded5", "#b4e6df")[i % 2], outline=teal, width=2)
    text(34, 660, "Later views", 26, bold=True)
    text(
        230,
        660,
        "Each pair shows the masked RGB and the projected asset. Scores use all 24 views.",
        21,
        muted,
    )
    folder = directory.parent / ".robovision" / directory.name
    tiles = Image.open(folder / "colors.webp")
    for i, j in enumerate((0, 5, 11, 17, 23)):
        x = 33 + i * 261
        draw.rounded_rectangle((x, 700, x + 247, 947), 12, fill="white")
        pair = [tiles.crop((j * 256, h * 256, (j + 1) * 256, (h + 1) * 256)) for h in range(2)]
        bounds = Image.alpha_composite(*pair).getbbox()
        for h, crop in enumerate(pair):
            place(crop, x + 65 + h * 115, 805, 109, 166, bounds)
        item = current["targets"][j]
        text(x + 123, 915, f"#{item['frame']}    {item['iou']:.1%}", 21, muted, anchor="mm")
    with path.open("xb") as f:
        board.save(f, format="WEBP", quality=95, method=6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted uCO3D preview directory")
    parser.add_argument("directory", type=Path, help="Reloadable video orbit scan")
    parser.add_argument("--sequence", default="70-1164-44120")
    parser.add_argument("--baseline", type=Path, help="Older sixteen-view uCO3D scan")
    parser.add_argument("--independent", type=Path, help="Same command without --orbit")
    parser.add_argument("--preview", action="store_true", help="Write paired views for Studio")
    parser.add_argument("--comparison", type=Path, help="Save a comparison with --baseline as WebP")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    seq = next(s for s in sequences(args.root) if s.name == args.sequence)
    metrics = evaluate(
        seq,
        args.directory,
        baseline=args.baseline,
        independent=args.independent,
        preview=args.preview or bool(args.comparison),
    )
    if args.comparison:
        comparison(args.directory, args.baseline, metrics, args.comparison)
    with args.output.open("x") as f:
        json.dump(metrics, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: v for k, v in metrics["joint"].items() if k != "targets"}, indent=2))


if __name__ == "__main__":
    main()

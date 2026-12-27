"""Estimate cameras, planes and sparse landmarks from reviewed multi-view measurements."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..recording import encode, publish
from ..registration import Registration
from . import _solver
from ._input import prepare


def _baseline(xyz, cameras):
    rays = np.asarray([xyz - c["pos"] for c in cameras])
    if len(rays) < 2:
        return 0.0
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return float(np.degrees(np.arccos(np.clip(np.abs(rays @ rays.T).min(), 0, 1))))


def _diagnose(cfg, frames, fit):
    cameras = fit["cameras"]
    rejected = {}
    for f in frames:
        c = cameras.get(f)
        if not c:
            rejected[f] = "unregistered"
        elif c["n_marks"] < (4 if "reference" in cfg else 5):
            rejected[f] = "too few marks"
        elif c["median_px"] > 4:
            rejected[f] = "high median residual"
        elif "reference" in cfg and c["pos"][2] <= 0:
            rejected[f] = "below reference plane"

    def observe(xyz, f, pixel):
        c = cameras[f]
        uv = _solver.project(fit["f"], fit["k1"], fit["image_size"], c["pos"], c["R"], xyz)[0]
        return {
            "frame": f,
            "pixel": pixel,
            "projected": uv.tolist(),
            "error_px": float(np.linalg.norm(uv - pixel)),
            "depth": float(np.array(c["R"][2]) @ (xyz - c["pos"])),
        }

    grids = []
    anchors = []
    for index, (grid, solved) in enumerate(zip(cfg.get("grids", []), fit["grids"], strict=True)):
        surf = fit["surfaces"][{"floor": "ground"}.get(solved["surface"], solved["surface"])]
        basis = np.array([surf["u"], surf["v"]])
        angle = solved["angle"]
        a, b = np.cos(angle), np.sin(angle)
        marks = []
        for obs in grid["obs"]:
            f = str(obs["frame"])
            if f not in cameras:
                continue
            ij = np.array([obs["i"], obs["j"]])
            coords = solved["origin"] + (ij * solved["pitch"]) @ [[a, b], [-b, a]]
            xyz = surf["origin"] + coords @ basis
            row = dict(ij=ij.tolist(), xyz=xyz.tolist(), **observe(xyz, f, obs["px"]))
            marks.append(row)
            if "reference" in cfg and (row["depth"] <= 0 or row["error_px"] > 6):
                rejected[f] = "check rectangle corners"
        grids.append(marks)
        usable = [
            m for m in marks if m["frame"] not in rejected and m["depth"] > 0 and m["error_px"] <= 6
        ]
        if len({tuple(m["ij"]) for m in usable}) >= 2 and len({m["frame"] for m in usable}) >= 2:
            anchors.append(f"grid {index}")

    landmarks = {}
    for name, point in cfg["points"].items():
        if name not in fit["points"]:
            landmarks[name] = {"issues": ["unplaced"], "marks": []}
            continue
        xyz = np.array(fit["points"][name])
        marks = [observe(xyz, f, px) for f, px in point.get("obs", {}).items() if f in cameras]
        good = [
            m for m in marks if m["frame"] not in rejected and m["depth"] > 0 and m["error_px"] <= 6
        ]
        angle = _baseline(xyz, [cameras[m["frame"]] for m in good])
        issues = []
        if len(good) < 2:
            issues.append("fewer than two reliable views")
        elif angle < 2:
            issues.append("low parallax")
        if any(m["depth"] <= 0 or m["error_px"] > 6 for m in marks):
            issues.append("check marks")
        if max(fit["stderr"][name]) > 0.05:
            issues.append("large standard error")
        landmarks[name] = {"issues": issues, "marks": marks, "parallax_deg": angle}

    for r in cfg.get("relations", []):
        if r["type"] != "distance" or any(landmarks[n]["issues"] for n in r["points"]):
            continue
        left, right = (np.array(fit["points"][n]) for n in r["points"])
        if abs(np.linalg.norm(left - right) - r["value"]) <= 3 * r.get(
            "sigma", 0.02 * cfg.get("scale_hint", 1)
        ):
            anchors.append("distance " + " / ".join(r["points"]))
    usable_frames = [f for f in frames if f not in rejected]
    blockers = []
    if not anchors:
        blockers.append("No supported grid or known distance")
    if len(usable_frames) < 2:
        blockers.append("Need two reliable cameras")
    if "reference" in cfg and len(usable_frames) >= 2:
        center = np.mean([m["xyz"] for m in grids[0]], axis=0)
        if _baseline(center, [cameras[f] for f in usable_frames]) < 2:
            blockers.append("Move sideways between photos for more parallax")
    return {
        "anchors": anchors,
        "blockers": blockers,
        "frames": usable_frames,
        "rejected_frames": rejected,
        "landmarks": landmarks,
        "grid_marks": grids,
    }


def registration(report):
    """Return first-camera to frame transforms for screened, undistorted views in review order."""
    review = report["review"]
    if review["blockers"]:
        raise ValueError(", ".join(review["blockers"]))
    cameras = report["solution"]["cameras"]
    poses = []
    diagnostics = []
    for f in review["frames"]:
        camera = cameras[f]
        pose = np.eye(4)
        pose[:3, :3] = camera["R"]
        pose[:3, 3] = -pose[:3, :3] @ camera["pos"]
        poses.append(pose)
        diagnostics.append(
            {"frame": f, "median_px": camera["median_px"], "marks": camera["n_marks"]}
        )
    world = np.linalg.inv(poses[0])
    return Registration(
        tuple(p @ world for p in poses), tuple(diagnostics), ", ".join(review["anchors"])
    )


def solve(data):
    """Fit a JSON survey. Raw estimates are retained for inspection, even when rejected."""
    try:
        source = encode(data)
        cfg, frames, omitted = prepare(data)
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            fit = _solver.solve(cfg, lambda _: None)
            if fit["f"] <= 0:
                raise ValueError("Invalid focal estimate")
            review = _diagnose(cfg, frames, fit)
            review["omitted_marks"] = omitted
        report = {
            "schema": "robovision/survey/1",
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "solution": fit,
            "review": review,
        }
        if not review["blockers"]:
            w, h = fit["image_size"]
            report["calibration"] = dict(
                **registration(report).report(),
                intrinsics=[fit["f"], fit["f"], w / 2, h / 2],
                k1=fit["k1"],
                image_size=[w, h],
            )
            report["landmarks_m"] = {
                n: fit["points"][n] for n, v in review["landmarks"].items() if not v["issues"]
            }
        encode(report)
        return report
    except (
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        ArithmeticError,
        np.linalg.LinAlgError,
    ) as exc:
        raise ValueError(
            f"Invalid or degenerate survey. Check dimensions, camera guesses and marks ({exc})"
        ) from exc


def export(source, output):
    """Publish input, estimate and optional calibrated scene together."""
    data = json.loads(Path(source).read_bytes())
    with publish(output) as folder:
        report = solve(data)
        (folder / "marks.json").write_bytes(encode(data))
        (folder / "survey.json").write_bytes(encode(report))
        if "calibration" in report:
            from ._gltf import scene

            (folder / "survey.gltf").write_bytes(encode(scene(report)))
    return {
        "output": str(output),
        "frames": report["review"]["frames"],
        "blockers": report["review"]["blockers"],
        "landmarks": len(report.get("landmarks_m", {})),
        "median_px": report["solution"]["median_px"],
    }


def render_cameras(report):
    """Build ideal pinhole RoboGraphics cameras in the Z-up survey frame."""
    import robographics as rg

    if "calibration" not in report:
        raise ValueError("Resolve survey blockers before rendering")
    cameras = {}
    for frame in report["review"]["frames"]:
        c = report["solution"]["cameras"][frame]
        eye = np.asarray(c["pos"])
        _, down, forward = np.asarray(c["R"])
        cameras[frame] = rg.Camera(
            tuple(eye),
            tuple(eye + forward),
            up=tuple(-down),
            intrinsics=tuple(report["calibration"]["intrinsics"]),
        )
    return cameras

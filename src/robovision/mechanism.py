"""Transfer an observed stroke to an articulated asset in the same axis convention."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import roboassets as ra
from PIL import Image

from .discovery import discover_control
from .proposals import describe_controls
from .recording import Writer, publish
from .stroke import track_stroke
from .video import decode


def _joint(asset, name):
    for joint in asset.joints:
        if joint.name == name:
            return joint
    raise ValueError(f"No joint named {name}")


def _inertia(parts, joint):
    """Effective mass or moment of the moving collision primitives."""
    total = 0.0
    for part in parts:
        if not part.collision or part.link != joint.name:
            continue
        if joint.pivot is None:
            total += part.mass
        else:
            axis = np.asarray(joint.axis)
            lever = np.cross(axis, np.subtract(part.center, joint.pivot))
            central = (
                0.4 * part.size[0] ** 2
                if len(part.size) == 1
                else (1 - axis**2) @ (part.half**2) / 3
            )
            total += part.mass * (central + lever @ lever)
    return float(total)


def calibrate_drive(asset, link, *, rows, reference, max_rmse):
    """Fit passive loss, and optionally inertia, against compensated SI effort."""
    joint = _joint(asset, link)
    if not 0 <= max_rmse < np.inf:
        raise ValueError("Set a finite nonnegative effort RMSE limit")
    if not any("acceleration" in row for row in rows):
        asset, report = ra.calibrate_joint(asset, link, rows, reference=reference)
    else:
        from scipy.optimize import nnls

        groups = {"fit": [], "check": []}
        seen = set()
        for row in rows:
            key = row["trial"].strip()
            if not key or key in seen or row["split"] not in groups:
                raise ValueError("Supply unique fit and check trial IDs")
            seen.add(key)
            a, v, f = [float(row[k]) for k in ("acceleration", "velocity", "effort")]
            if not v or not np.isfinite([a, v, f]).all():
                raise ValueError("Use finite data at nonzero speeds")
            groups[row["split"]].append([a, v, np.sign(v), f])
        if len(groups["fit"]) < 3 or not groups["check"]:
            raise ValueError("Supply at least three fit trials and independent check data")
        fit, check = map(np.asarray, groups.values())
        x = fit[:, :3]
        if np.linalg.matrix_rank(x) < 3:
            raise ValueError("Vary acceleration and speed magnitude independently")
        (inertia, damping, resistance), _ = nnls(x, fit[:, 3])
        if inertia <= 0:
            raise ValueError("Fit did not recover positive inertia")
        scale = inertia / _inertia(asset.parts, joint)

        def adjust(p):
            if p.link != link or not p.mass:
                return p
            reading = ra.Reading(float(p.mass * scale), source="calibrated", reference=reference)
            return replace(p, mass=reading.value, mass_source=reading)

        drive = replace(joint, damping=float(damping), resistance=float(resistance))
        asset = replace(
            asset,
            parts=tuple(map(adjust, asset.parts)),
            joints=tuple(drive if j is joint else j for j in asset.joints),
        )
        error = check[:, :3] @ [inertia, damping, resistance] - check[:, 3]
        report = {
            "reference": reference,
            "joint": link,
            "fit": len(fit),
            "check": len(check),
            "effort_rmse": float(np.sqrt(np.mean(error**2))),
            "effort_unit": "N" if joint.pivot is None else "N m",
            "inertia": float(inertia),
            "inertia_unit": "kg" if joint.pivot is None else "kg m²",
            "mass_distribution": "template proportions",
        }
    if not report["effort_rmse"] <= max_rmse:
        raise ValueError("Held-out effort error exceeds max_rmse")
    return asset, report


def transfer(motion, template, link, *, tolerance_m=0.005, colors=None):
    """Register by the closed handle, then compare the full path to the template."""
    joint = _joint(template, link)
    observed = motion.joint
    if (joint.pivot is None) != (observed.pivot is None) or np.dot(
        joint.axis, observed.axis
    ) < 0.98:
        raise ValueError("Joint type or opening direction disagrees with template")
    if observed.travel > joint.travel * 1.01:
        raise ValueError("Observed range exceeds template travel")
    if template.behavior and observed.travel < joint.travel * 0.99:
        raise ValueError("Functional control requires its full stroke")

    def displacement(j, q):
        return (j.transform(min(q, j.travel)) @ np.r_[j.handle, 1])[:3] - j.handle

    errors = [
        np.linalg.norm(displacement(joint, q) - displacement(observed, q)) for q in motion.positions
    ]
    if not 0 < tolerance_m < np.inf or max(errors) > tolerance_m:
        raise ValueError("Handle path disagrees with template")
    drive = replace(
        joint, travel=joint.travel if template.behavior else min(observed.travel, joint.travel)
    )
    parts = [p for p in template.parts if p.link == link and p.collision]

    def distance(part):
        return np.linalg.norm(
            np.maximum(0, abs(np.subtract(joint.handle, part.center)) - part.half)
        )

    host = min(parts, key=distance)
    if distance(host) > 0.005:
        raise ValueError("No physical handle at the control")
    sites = template.sites
    if not any(s.part == host.name for s in sites):
        actions = (
            ("grasp", "rotate")
            if joint.pivot is not None
            else ("press",)
            if joint.travel <= 0.012
            else ("grasp", "pull", "push")
        )
        offset = np.clip(np.subtract(joint.handle, host.center) / host.half, -1, 1)
        sites = (*sites, ra.Site(f"{link}_action", host.name, actions, tuple(offset)))

    def paint(part):
        if colors and part.finish == host.finish and part.link == link and "handle" in colors:
            return replace(part, finish=replace(part.finish, rgb=tuple(colors["handle"])))
        return part

    asset = replace(
        template,
        sites=sites,
        parts=tuple(map(paint, template.parts)),
        joints=tuple(drive if j is joint else j for j in template.joints),
    )
    return asset, {
        "origin_m": np.subtract(observed.handle, joint.handle).tolist(),
        "max_path_disagreement_m": float(max(errors)),
        "template_limit": joint.travel,
    }


def exercise(asset, link):
    """Check both stops in an unloaded simulation, with bounded effort."""
    joint = _joint(asset, link)
    world = ra.make_world([ra.Place("unit", asset)])
    action = world.key(f"unit.{link}", "effort")
    position = world.key(f"unit.{link}", "q")
    effort = joint.resistance + joint.travel * (
        2 * joint.damping + 4 * _inertia(asset.parts, joint)
    )
    reached = []
    for sign, target in ((1, joint.travel), (-1, 0)):
        q = world.step({action: sign * effort}, steps=240)[position]
        if not np.isclose(q, target, atol=1e-6):
            raise ValueError("Could not drive the unloaded mechanism to both stops")
        reached.append(float(q))
    return {
        "effort": effort,
        "opened": reached[0],
        "closed": reached[1],
        "dt": world.dt,
        "steps": 480,
    }


def _crop(images, rect):
    if np.shape(rect) != (4,) or np.asarray(rect).dtype.kind not in "iu":
        raise ValueError("Video crop requires four integers")
    x, y, w, h = map(int, rect)
    for image in images:
        if not (0 <= x < x + w <= image.shape[1] and 0 <= y < y + h <= image.shape[0]):
            raise ValueError("Video crop falls outside the frame")
        yield image[y : y + h, x : x + w]


def export_mechanism(manifest, directory, *, validate=False, record=False, fps=None):
    with publish(directory) as root:
        if fps is not None and not record:
            raise ValueError("Use --record with --fps")
        return _export(
            Path(manifest), root, validate, Writer(root, "mechanism") if record else None, fps
        )


def _keep_frames(images, writer):
    for index, rgb in enumerate(images):
        writer.frame(index, rgb)
        yield rgb


def _depths(root, names, writer):
    for i, name in enumerate(names):
        depth = np.load(root / name, allow_pickle=False)
        if writer and i < len(writer.frames):
            writer.depth(writer.frames[i], depth)
        yield depth


def _export(path, out, validate, writer, fps):
    doc = json.loads(path.read_text())
    options = {"tolerance_m": doc.get("tolerance_m", 0.003), "plane": doc.get("plane")}
    if "depth" in doc:
        options.update(
            intrinsics=doc["intrinsics"],
            world_from_camera=doc["world_from_camera"],
            depths=_depths(path.parent, doc["depth"], writer),
        )

    def frames(timing=None):
        images = decode(path.parent / doc["video"], timing=timing)
        return _crop(images, doc["crop_xywh"]) if "crop_xywh" in doc else images

    discovery = None
    if "roi_xywh" not in doc:
        discovery = discover_control(frames())
        doc["roi_xywh"] = discovery["roi_xywh"]
    images = frames(writer.timing if writer else None)
    if writer:
        images = _keep_frames(images, writer)
    stroke = track_stroke(images, doc["roi_xywh"], **options)
    motion = stroke.motion
    spec = doc["template"]
    if ("reference" in spec) == ("storage" in spec):
        raise ValueError("Select one reference or storage template")
    if "reference" in spec:
        template = ra.reference(spec["reference"])
    else:
        settings = spec["storage"].copy()
        settings.setdefault("drawers", int(motion.joint.pivot is None))
        if "panel" in stroke.colors:
            settings["finish"] = ra.Finish(tuple(stroke.colors["panel"]))
        template = ra.storage(**settings)
    link = spec.get("joint", template.joints[-1].name if template.joints else None)
    asset, alignment = transfer(
        motion, template, link, tolerance_m=options["tolerance_m"], colors=stroke.colors
    )
    calibration = None
    if "calibration" in doc:
        asset, calibration = calibrate_drive(asset, link, **doc["calibration"])
    data = ra.ggg.dumps(asset, inline=True)
    loaded = ra.ggg.loads(data)
    drive = _joint(loaded, link)
    report = {
        "source": doc.get("source"),
        "discovery": discovery,
        "roi_xywh": doc["roi_xywh"],
        "template": spec,
        "link": link,
        "alignment": alignment,
        "scale_source": "supplied plane" if options["plane"] is not None else "aligned depth",
        "geometry_source": "template",
        "calibration": calibration,
        "damping": drive.damping,
        "resistance": drive.resistance,
        "dynamics_source": "effort trials" if calibration else "template",
        "observed": {
            k: v
            for k, v in asdict(motion.joint).items()
            if k in {"handle", "pivot", "axis", "travel"}
        },
        "tolerance_m": options["tolerance_m"],
        "rms_m": motion.rms_m,
        "positions": motion.positions,
        "trace_m": stroke.points.tolist(),
        "pixels": stroke.pixels.tolist(),
        "surviving_tracks": stroke.tracks,
        "distinct_poses": stroke.distinct,
        "mask_frame": stroke.mask_frame,
        "median_rgb": stroke.colors,
        "validation": exercise(loaded, link) if validate else None,
        **describe_controls(loaded),
    }
    (out / "mechanism.ggg").write_bytes(data)
    (out / "motion.json").write_text(json.dumps(report, indent=2) + "\n")
    Image.fromarray(stroke.mask).save(out / "moving.png")
    if writer:
        label = "hinge" if drive.pivot is not None else "slide"
        for row, pixel, point, q in zip(
            writer.frames, stroke.pixels, stroke.points, motion.positions, strict=True
        ):
            row["objects"]["fixture"] = {
                "label": label,
                "control_px": pixel.tolist(),
                "control_m": point.tolist(),
                "joint": link,
                "q": q,
                "unit": "rad" if label == "hinge" else "m",
            }
        writer.frames[0]["objects"]["fixture"]["mask"] = writer.store("moving.png")
        writer.finish(
            entities={
                "fixture": {"label": loaded.name, "asset_sha256": writer.store("mechanism.ggg")}
            },
            calibration={
                k: doc[k]
                for k in ("plane", "intrinsics", "world_from_camera", "crop_xywh")
                if k in doc
            },
            fps=fps,
        )
    return report

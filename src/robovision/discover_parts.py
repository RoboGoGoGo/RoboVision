"""Discover independently moving parts on a fixed-camera scan and export a review bundle."""

import json
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .face_capture import FaceCapture, rest_texture
from .indicators import indicators, response_plan, signal_driver
from .mechanism import exercise
from .part_geometry import footprint
from .part_hinge import hinge_details
from .part_motion import face_motions
from .part_preview import preview_glb
from .parts import _unique, bind_parts
from .recording import Recording, _digest, encode, publish
from .scene import Node
from .video import decode


@dataclass(frozen=True)
class PartDiscovery:
    """A proposal and its evidence. Abstentions carry a report alone."""

    node: Node | None
    plan: dict | None
    report: dict
    texture: np.ndarray | None = field(default=None, repr=False, compare=False)

    def save(self, output, *, validate=False, preview=False, fps=30):
        report = self.report.copy()
        with publish(output) as root:
            if self.node is not None:
                payload = encode(self.plan) + b"\n"
                (root / "parts.json").write_bytes(payload)
                (root / "model.ggg").write_bytes(self.node.record)
                report["sha256"] = {
                    "parts.json": _digest(payload),
                    "model.ggg": _digest(self.node.record),
                }
                if preview or self.texture is not None:
                    mesh = preview_glb(self, fps=fps)
                    (root / "preview.glb").write_bytes(mesh)
                    report["sha256"]["preview.glb"] = _digest(mesh)
                    report["preview"] = {
                        "appearance": self.texture is not None,
                        "timing": "recorded" if "time_s" in report else "playback_rate",
                        "static_joints": [
                            k
                            for k, row in self.plan["objects"][self.node.name]["controls"].items()
                            if None in row["positions"]
                        ],
                    }
                    if "time_s" not in report:
                        report["preview"]["fps"] = fps
                if validate:
                    model = self.node.place.asset
                    report["validation"] = {j.name: exercise(model, j.name) for j in model.joints}
            (root / "discovery.json").write_bytes(encode(report) + b"\n")
        return report


def _entry(sequence, motion, *, tray, hollow):
    face = sequence.face
    kind = motion.kind
    if tray and kind == "slide" and motion.travel >= 0.15 * face.span[face.normal]:
        kind = "tray"
    if kind == "dial":
        origin = np.array(motion.dial["center_m"])[face.side]
        r = motion.dial["radius_m"]
        rectangles = [[(origin - r).tolist(), (origin + r).tolist()]]
        iou = motion.outline_iou
    else:
        rectangles, iou = footprint(face, motion.mask)
    if kind == "tray" and iou < 0.9:
        raise ValueError("Tray prior requires a rectangular moving front")
    row = {
        "kind": kind,
        "positions": [round(float(q), 8) if np.isfinite(q) else None for q in motion.positions],
        "footprint_m": rectangles,
        "fit": {
            "residual_m": motion.residual_m,
            "coverage": motion.coverage,
            "outline_iou": iou,
            "cells": int(motion.mask.sum()),
        },
    }
    if kind == "dial":
        row["dial"] = motion.dial
    if kind == "hinge":
        row["hinge"] = hinge_details(sequence, motion, hollow=hollow)
    if sequence.colors is not None:
        row["rgb"] = np.median(sequence.colors[0, motion.mask], axis=0).astype(int).tolist()
    return row


def _indices(mask):
    y, x = np.nonzero(mask)
    return [float(x.mean()), float(y.mean())]


def _panel(capture, accepted, tolerance):
    """Estimate the common bezel plane and exposed cap heights from a rest frame."""
    if not accepted or any(m.kind not in ("push", "dial") for m in accepted.values()):
        return None
    face = capture.face
    rest = capture.heights[0]
    stationary = np.isfinite(rest) & ~np.logical_or.reduce([m.mask for m in accepted.values()])
    if stationary.mean() < 0.30:
        return None
    reference = rest[stationary]
    level = float(np.median(reference))
    if not -0.36 * face.span[face.normal] < level < -2 * tolerance:
        return None
    support = float(np.mean(abs(reference - level) < 2 * tolerance))
    if support < 0.55:
        return None
    offsets = {}
    for key, m in accepted.items():
        surface = float(np.nanmedian(rest[m.mask]))
        if not level - tolerance <= surface <= 2 * tolerance:
            return None
        if m.kind == "push":
            offsets[key] = float(face.front + face.sign * np.clip(surface, level, 0.0))
        elif (surface - level) > m.dial["thickness_m"] + 2 * tolerance:
            return None
    return float(face.front + face.sign * level), offsets, support


def discover_parts(
    node,
    frames,
    *,
    intrinsics,
    world_from_camera,
    face=None,
    resolution=192,
    tolerance_m=0.001,
    tray=False,
    hollow=False,
    trials=None,
    signal=False,
    appearance=False,
):
    """Recover independent controls from (RGB or None, metric depth) pairs starting at rest.

    The camera pose maps camera coordinates into the selected scan's local frame.
    All observations share a single, stationary calibration. No pixels are saved.
    """
    source = node.place.asset
    if source.joints or source.behavior or node.role not in ("object", "container"):
        raise ValueError("Choose a rigid scan before fitting mechanisms")
    if appearance:
        from itertools import chain

        source_frames = iter(frames)
        first = next(source_frames, None)
        if first is None or first[0] is None:
            raise ValueError("Appearance export requires aligned RGB frames")
        # A streaming camera can reuse buffers for subsequent frames.
        rest = tuple(np.array(x, copy=True) for x in first)
        frames = chain((rest,), source_frames)
    sequence = FaceCapture.sample(
        source,
        frames,
        intrinsics=intrinsics,
        world_from_camera=world_from_camera,
        face=face,
        resolution=resolution,
    )
    candidates, rejected = face_motions(sequence, tolerance=tolerance_m)
    result = _assemble(
        node,
        sequence,
        candidates,
        rejected,
        tolerance_m=tolerance_m,
        tray=tray,
        hollow=hollow,
        trials=trials,
        signal=signal,
    )
    if result.node is not None and appearance:
        texture = rest_texture(
            source,
            rest,
            intrinsics=intrinsics,
            world_from_camera=world_from_camera,
            face=sequence.face.name,
            tolerance_m=tolerance_m,
        )
        return PartDiscovery(result.node, result.plan, result.report, texture)
    return result


def _assemble(
    node,
    sequence,
    candidates,
    rejected,
    *,
    tolerance_m,
    tray=False,
    hollow=False,
    trials=None,
    signal=False,
    panel_m=None,
):
    """Compile either sensor path through the same geometry and response checks."""
    source = node.place.asset
    controls = {}
    spec = {"asset_sha256": _digest(node.record), "face": sequence.face.name, "controls": controls}
    plan = {"schema": "robovision/parts/2", "objects": {node.name: spec}}
    report = {
        "schema": "robovision/discovery/1",
        "object": node.name,
        "asset_sha256": spec["asset_sha256"],
        "face": sequence.face.name,
        "face_grid_hw": list(sequence.face.shape),
        "bounds_m": source.bounds.tolist(),
        "frames": len(sequence.colors if sequence.heights is None else sequence.heights),
        "tolerance_m": tolerance_m,
        "tray_prior": tray,
        "hollow_prior": hollow,
        "rejected": rejected,
        "controls": {},
        "events": [],
    }
    if panel_m is not None:
        spec["panel_m"] = panel_m
        report["panel_m"] = panel_m
    excluded = np.zeros(sequence.face.shape, bool)
    accepted = {}
    ordered = sorted(candidates, key=lambda c: tuple(reversed(_indices(c.mask))))
    for motion in ordered:
        center = _indices(motion.mask)
        try:
            if len(controls) >= 16:
                raise ValueError("At most 16 controls per fixture")
            row = _entry(sequence, motion, tray=tray, hollow=hollow)
            name = f"{row['kind']}_{len(controls):02d}"
            # Check conflicts against the whole accepted set. Reject impossible fits
            # without discarding unrelated controls from the same capture.
            candidate = {**spec, "controls": {**controls, name: row}}
            (placed,) = bind_parts([node], {**plan, "objects": {node.name: candidate}})
        except ValueError as error:
            rejected.append(
                {"reason": str(error), "cells": int(motion.mask.sum()), "center_uv": center}
            )
            continue
        excluded |= motion.mask
        accepted[name] = motion
        controls[name] = row
        report["controls"][name] = {
            "kind": row["kind"],
            "travel": motion.travel,
            "estimator": motion.estimator,
            "unit": "m" if motion.pivot is None else "rad",
            "center_uv": center,
            **row["fit"],
        }
        for event in motion.events():
            report["events"].append({**event, "joint": name})
        bound = placed
    panel = _panel(sequence, accepted, tolerance_m) if sequence.heights is not None else None
    if panel is not None and sum(p.visible for p in source.parts) == 1:
        level, offsets, support = panel
        fitted = {
            k: ({**data, "surface_m": offsets[k]} if k in offsets else data)
            for k, data in controls.items()
        }
        detailed = {**spec, "controls": fitted, "panel_m": level}
        try:
            (bound,) = bind_parts([node], {**plan, "objects": {node.name: detailed}})
        except ValueError as exc:
            report["panel_rejection"] = str(exc)
        else:
            spec["panel_m"] = level
            controls.update(fitted)
            report.update(panel_m=level, panel_support=support)
    responses = indicators(sequence, controls, excluded, tolerance=tolerance_m, protocol=trials)
    if signal:
        driver = signal_driver(controls, responses)
        # RoboAssets binds the standard spring and circuit by the joint name.
        controls["control"] = controls.pop(driver)
        observed = report["controls"]
        observed["control"] = observed.pop(driver)
        for event in report["events"]:
            if event["joint"] == driver:
                event["joint"] = "control"
        actions = responses["trials"]["actions"]
        actions["control"] = actions.pop(driver)
        for row in responses["outputs"].values():
            rule = row["rule"]
            rule["inputs"] = ["control" if k == driver else k for k in rule["inputs"]]
        spec["behavior"] = "signal"
        report["behavior_prior"] = "signal"
    report["responses"] = responses
    if responses["outputs"]:
        spec["responses"] = response_plan(responses, trials)
        (bound,) = bind_parts([node], plan)
    report["events"].sort(key=lambda e: (e["start_frame"], e["joint"]))
    report["status"] = "review" if controls else "no_controls"
    return PartDiscovery(bound if controls else None, plan if controls else None, report)


def _manifest_frames(path, doc):
    depths = doc.get("depth")
    if not isinstance(depths, list) or not all(isinstance(x, str) and x for x in depths):
        raise ValueError("Supply one path per depth frame")
    frames = None
    if "video" in doc:
        video = path.parent / doc["video"]
        if not video.is_file():
            raise ValueError("Supply a local RGB video")
        frames = decode(video)
    try:
        for name in depths:
            rgb = None if frames is None else next(frames, None)
            if frames is not None and rgb is None:
                raise ValueError("More depth maps than video frames")
            depth = np.load(path.parent / name, allow_pickle=False)
            yield rgb, depth
        if frames is not None and next(frames, None) is not None:
            raise ValueError("More video frames than depth maps")
    finally:
        if frames is not None:
            frames.close()


def _recorded_frames(take, *, rgb_only=False):
    for row in take.data["frames"]:
        if not rgb_only and "depth_m" not in row:
            raise ValueError("Use aligned depth throughout the capture")
        rgb = np.asarray(Image.open(BytesIO(take.read(row["rgb"]))).convert("RGB"))
        if rgb_only:
            yield rgb
            continue
        depth = np.load(BytesIO(take.read(row["depth_m"])), allow_pickle=False)
        yield rgb, depth


def _read_capture(node, path, options, dials):
    doc = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if not isinstance(doc, dict):
        raise ValueError("Use an object capture manifest")
    if dials:
        from .mechanism import _crop
        from .rgb_dial import discover_dials
        from .rgb_panel import _clock

        if not isinstance(doc.get("video"), str) or "plane" in doc:
            raise ValueError("Use RGB video with a face calibration for dials")
        if doc.get("face") is not None:
            if options.get("face") not in (None, doc["face"]):
                raise ValueError("Selected face disagrees with capture")
            options["face"] = doc["face"]
        timing = []
        images = decode(path.parent / doc["video"], timing=timing)
        try:
            frames = _crop(images, doc["crop_xywh"]) if "crop_xywh" in doc else images
            result = discover_dials(
                node,
                frames,
                intrinsics=doc.get("intrinsics"),
                world_from_camera=doc.get("world_from_camera"),
                face_pixels=doc.get("face_pixels"),
                **options,
            )
        finally:
            images.close()
        _clock(result.report, timing)
        return result
    if "plane" in doc:
        from .rgb_panel import rgb_opening

        return rgb_opening(node, path, doc, **options)
    if not {"intrinsics", "world_from_camera"} <= doc.keys():
        raise ValueError(
            "Provide intrinsics and world_from_camera in the scan frame, or plane and face_pixels for RGB"
        )
    frames = _manifest_frames(path, doc)
    try:
        return discover_parts(
            node,
            frames,
            intrinsics=doc["intrinsics"],
            world_from_camera=doc["world_from_camera"],
            **options,
        )
    finally:
        frames.close()


def discover_source(
    source,
    output,
    *,
    select=None,
    capture=None,
    validate=False,
    trials=None,
    preview=False,
    fps=30,
    rgb_dials=False,
    cap_depth_m=None,
    **options,
):
    root = Path(source)
    if trials is not None:
        options["trials"] = json.loads(Path(trials).read_bytes(), object_pairs_hook=_unique)
    take = None
    if (root / "recording.json").is_file():
        take = Recording.load(root)
        nodes = take.nodes()
    else:
        nodes = [Node.from_scan(root)]
    selected = [n for n in nodes if select is None or n.name == select]
    if len(selected) != 1:
        raise ValueError("Choose one scan with --select")
    node = selected[0]
    if options.get("tolerance_m") is None:
        options.pop("tolerance_m", None)
    if options.get("resolution") is None:
        options.pop("resolution", None)
    if rgb_dials:
        if "tolerance_m" in options or any(
            options.pop(k, False) for k in ("signal", "tray", "hollow")
        ):
            raise ValueError("The RGB dial mode accepts no stroke or signal priors")
        options["cap_depth_m"] = cap_depth_m
    elif cap_depth_m is not None:
        raise ValueError("Use --cap-depth-m with --rgb-dials")
    if capture is not None:
        result = _read_capture(node, Path(capture), options, rgb_dials)
    else:
        if take is None:
            raise ValueError("Supply --capture for a standalone scan")
        rows = take.data["frames"]
        calibration = take.data.get("calibration") or {}
        if not calibration.get("fixed_camera") or "world_from_camera" not in rows[0]:
            raise ValueError("Provide a calibrated fixed camera recording")
        fx, fy, cx, cy = calibration["intrinsics"]
        k = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
        if any(row.get("world_from_camera") != rows[0]["world_from_camera"] for row in rows):
            raise ValueError("Camera moved during discovery")
        pose = np.linalg.inv(node.place.root) @ np.asarray(rows[0]["world_from_camera"])
        from .rgb_dial import discover_dials

        recover = discover_dials if rgb_dials else discover_parts
        frames = _recorded_frames(take, rgb_only=rgb_dials)
        try:
            result = recover(node, frames, intrinsics=k, world_from_camera=pose, **options)
        finally:
            frames.close()
        result.report.update(
            recording=take.id,
            frame_indices=[r["frame"] for r in rows],
            time_s=[r["time_s"] for r in rows],
        )
    report = result.save(output, validate=validate, preview=preview, fps=fps)
    return {
        k: report[k]
        for k in (
            "status",
            "object",
            "face",
            "frames",
            "controls",
            "events",
            "rejected",
            "responses",
            "rgb_prior",
            "opening",
        )
        if k in report
    }


def register_cli(commands):
    command = commands.add_parser(
        "discover", help="Discover controls from calibrated RGB-D or RGB video"
    )
    command.add_argument("source", type=Path, help="Scan directory or a fixed-camera recording")
    command.add_argument("--capture", type=Path, help="Calibrated RGB-D or RGB sequence manifest")
    command.add_argument(
        "--trials",
        type=Path,
        help="Optional log of isolated actions and idle trials for output checks",
    )
    command.add_argument(
        "--signal",
        action="store_true",
        help="Add a standard spring and switch circuit to one verified momentary push",
    )
    command.add_argument(
        "--preview", action="store_true", help="Save a self-contained animated preview.glb"
    )
    command.add_argument(
        "--fps", type=float, default=30, help="Preview rate for untimed captures (default 30)"
    )
    command.add_argument(
        "--appearance",
        action="store_true",
        help="Embed the visible face from the initial RGB frame in preview.glb",
    )
    command.add_argument(
        "--rgb-dials", action="store_true", help="Fit marked rotary caps using RGB only"
    )
    command.add_argument(
        "--cap-depth-m", type=float, help="Supply the simulation cap thickness for RGB dials"
    )
    command.add_argument("--select", help="Rigid track name")
    command.add_argument(
        "--face", help="Face normal, e.g. --face=-y. Default is the largest visible face"
    )
    command.add_argument(
        "--tolerance-m", type=float, help="Override the metric fit tolerance (depth default 0.001)"
    )
    command.add_argument(
        "--resolution", type=int, help="Maximum grid edge in cells (192, or 256 for RGB dials)"
    )
    command.add_argument(
        "--tray", action="store_true", help="Assume long sliding fronts carry an open tray"
    )
    command.add_argument(
        "--validate", action="store_true", help="Exercise each joint in RoboPhysics"
    )
    command.add_argument(
        "--hollow",
        action="store_true",
        help="Assume an empty storage compartment behind each hinged panel",
    )
    command.add_argument("-o", "--output", type=Path, required=True)

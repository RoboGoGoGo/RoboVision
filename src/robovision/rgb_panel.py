"""Calibrated single-stroke RGB recordings for a motion discovery bundle."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from .face_capture import Face
from .mechanism import _crop, _measure_stroke
from .panel_discovery import infer_panel
from .part_motion import transitions
from .parts import bind_parts
from .recording import _digest
from .registration import _cv
from .video import decode


def _rectify(frame, quad, shape):
    cv = _cv()
    h, w = shape
    xy = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - 0.5
    transform = cv.getPerspectiveTransform(np.float32(quad), xy)
    return cv.warpPerspective(frame, transform, (w, h), flags=cv.INTER_LINEAR)


def _axis(joint):
    motion = (
        joint.axis
        if joint.pivot is None
        else np.cross(joint.axis, np.subtract(joint.handle, joint.pivot))
    )
    normal = int(np.argmax(np.abs(motion)))
    return ("+" if motion[normal] > 0 else "-") + "xyz"[normal]


def _snap(stroke, face, tolerance):
    """Restrict the inferred path to the scan's face. Reject a poor alignment."""
    joint = stroke.motion.joint
    anchor = stroke.points[0]
    if joint.pivot is None:
        axis = face.outward
        q = (stroke.points - anchor) @ axis
    else:
        k = int(np.argmax(abs(np.asarray(joint.axis))))
        axis = np.eye(3)[k] * np.sign(joint.axis[k])
        if abs(joint.axis[k]) < 0.97 or k == face.normal:
            raise ValueError("Opening hinge must align with a scan edge")
        q = np.asarray(stroke.motion.positions)
    snapped = replace(joint, axis=tuple(axis))
    q = np.maximum(q, 0)
    path = np.asarray([(snapped.transform(float(v)) @ np.r_[anchor, 1])[:3] for v in q])
    errors = np.linalg.norm(path - stroke.points, axis=1)
    if np.max(errors) > tolerance:
        raise ValueError("Calibrated motion does not follow the scan axis within tolerance")
    return q.tolist(), float(np.sqrt(np.mean(errors**2))), snapped


def panel_from_stroke(
    node,
    stroke,
    *,
    face_pixels,
    tolerance_m,
    face=None,
    tray=False,
    hollow=False,
    resolution=192,
    rest_rgb=None,
):
    """Turn a calibrated, tracked opening into an editable, replayable parts/2 plan."""
    from .discover_parts import PartDiscovery

    source = node.place.asset
    if source.joints or source.behavior or node.role not in ("object", "container"):
        raise ValueError("Choose a rigid scan before fitting mechanisms")
    if type(resolution) is not int or not 32 <= resolution <= 512 or not 0 < tolerance_m < np.inf:
        raise ValueError("Use a resolution of 32 to 512 and a positive metric tolerance")
    if face is not None and face != _axis(stroke.motion.joint):
        raise ValueError("Selected face disagrees with the measured opening")
    face = Face(source.bounds, _axis(stroke.motion.joint), ())
    cut, _, support = infer_panel(source, stroke, {"face_pixels": face_pixels}, tray=tray)
    size = face.span[face.side][::-1]
    shape = tuple(np.maximum(2, np.rint(size * resolution / max(size))).astype(int).tolist())
    positions, residual, joint = _snap(stroke, face, tolerance_m)
    kind = "hinge" if joint.pivot is not None else ("tray" if tray else "slide")
    if hollow and kind != "hinge":
        raise ValueError("A hollow compartment requires a hinged front")
    name = kind + "_00"
    fit = {
        "residual_m": residual,
        "coverage": 1.0,
        "outline_iou": support["mask_iou"],
        "cells": support["moving_pixels"],
    }
    row = {
        "kind": kind,
        "positions": positions,
        "footprint_m": [np.array(cut)[:, face.side].tolist()],
        "fit": fit,
    }
    if tray:
        row["grip_m"] = list(joint.handle)
    if kind == "hinge":
        row["hinge"] = {
            "axis": list(joint.axis),
            "pivot_m": list(joint.pivot),
            "surface_m": float(face.front),
            "hollow": hollow,
        }
    if "panel" in stroke.colors:
        row["rgb"] = stroke.colors["panel"]
    spec = {"face": face.name, "asset_sha256": _digest(node.record), "controls": {name: row}}
    plan = {"schema": "robovision/parts/2", "objects": {node.name: spec}}
    (placed,) = bind_parts([node], plan)
    travel = max(positions)
    report = {
        "schema": "robovision/discovery/1",
        "status": "review",
        "object": node.name,
        "asset_sha256": spec["asset_sha256"],
        "face": face.name,
        "face_grid_hw": list(shape),
        "bounds_m": face.bounds.tolist(),
        "frames": len(positions),
        "tolerance_m": tolerance_m,
        "tray_prior": tray,
        "hollow_prior": hollow,
        "controls": {
            name: {
                "kind": kind,
                "travel": travel,
                "unit": "rad" if kind == "hinge" else "m",
                "estimator": "rgb_plane",
                **fit,
            }
        },
        "events": [{**event, "joint": name} for event in transitions(positions, travel)],
        "opening": {
            "projection": "metric_plane",
            "tracks": stroke.tracks,
            "distinct_poses": stroke.distinct,
            "grip_m": list(joint.handle),
        },
        "responses": {
            "outputs": {},
            "evidence": "observation",
            "status": "single_stroke",
            "rejected": [],
        },
        "rejected": [],
    }
    texture = None
    if rest_rgb is not None:
        if rest_rgb.shape != (*stroke.mask.shape, 3) or rest_rgb.dtype != np.uint8:
            raise ValueError("Use the initial RGB frame in the tracked crop")
        texture = _rectify(rest_rgb, face_pixels, shape)
    return PartDiscovery(placed, plan, report, texture)


def _clock(report, timing):
    values = np.array([entry[0] for entry in timing])
    if np.isfinite(values).all() and values[0] >= 0 and (np.diff(values) > 0).all():
        report.update(time_s=values.tolist(), clock="decoder")
    elif 0 < timing[0][1] < np.inf:
        report.update(
            time_s=(np.arange(len(values)) / timing[0][1]).tolist(), clock="container_fps"
        )


def rgb_opening(
    node,
    path,
    manifest,
    *,
    face=None,
    tray=False,
    hollow=False,
    resolution=192,
    appearance=False,
    tolerance_m=None,
    trials=None,
    signal=False,
):
    """Use the same crop and plane coordinates as the calibrated stroke reader."""
    path = Path(path)
    doc = dict(manifest)
    if signal or trials is not None:
        raise ValueError("A single opening cannot establish response rules")
    if (
        not isinstance(doc.get("plane"), dict)
        or "face_pixels" not in doc
        or "depth" in doc
        or "chord_m" in doc
        or not isinstance(doc.get("video"), str)
    ):
        raise ValueError("Supply video, plane and face_pixels for an RGB opening")
    if tolerance_m is not None:
        doc["tolerance_m"] = tolerance_m
    timing = []
    stroke, options, auto = _measure_stroke(path, doc, timing=timing)
    rest = None
    if appearance:
        images = decode(path.parent / doc["video"])
        try:
            rest = next(_crop(images, doc["crop_xywh"]) if "crop_xywh" in doc else images)
        finally:
            images.close()
    discovery = panel_from_stroke(
        node,
        stroke,
        face_pixels=doc["face_pixels"],
        tolerance_m=options["tolerance_m"],
        face=face,
        tray=tray,
        hollow=hollow,
        resolution=resolution,
        rest_rgb=rest,
    )
    discovery.report["opening"].update(roi_xywh=doc["roi_xywh"], automatic=auto is not None)
    _clock(discovery.report, timing)
    return discovery

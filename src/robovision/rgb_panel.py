"""Calibrated single-stroke RGB recordings for a motion discovery bundle."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from .face_capture import Face
from .mechanism import _crop, _measure_stroke
from .panel_discovery import infer_panel, tray_front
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


def _grip_material(image, stroke, roi):
    """Separate a contrasting moving handle near the tracked control."""
    if "panel" not in stroke.colors:
        return None
    cv = _cv()
    x, y, w, h = roi
    patch = image[y : y + h, x : x + w]
    valid = stroke.mask[y : y + h, x : x + w]
    if valid.sum() < 24:
        return None
    delta = np.linalg.norm(patch.astype(float) - stroke.colors["panel"], axis=2)
    contrast = valid & (delta > max(46.0, 0.55 * np.percentile(delta[valid], 90)))
    count, labels, stats, centroids = cv.connectedComponentsWithStats(contrast.astype(np.uint8))
    size = stats[1:, cv.CC_STAT_AREA]
    distance = np.linalg.norm((centroids[1:] - [w / 2, h / 2]) / [w, h], axis=1)
    choices = [
        (size[i] / (1 + distance[i]), i + 1)
        for i in range(count - 1)
        if max(9, 0.04 * valid.sum()) <= size[i] < 0.8 * valid.sum() and distance[i] < 0.35
    ]
    if not choices:
        return None
    samples = patch[labels == max(choices)[1]]
    color = np.median(samples, axis=0)
    if np.median(np.linalg.norm(samples - color, axis=1)) > 24:
        return None
    return color.astype(int).tolist()


def _tray_texture(texture, stroke, quad, row, face):
    """Project only supported front material. Do not bake the grip twice."""
    h, w = texture.shape[:2]
    valid = _rectify(stroke.mask.astype(np.uint8) * 255, quad, (h, w)) >= 192
    region = np.asarray(row["footprint_m"][0])
    a, b = face.side
    u = face.bounds[0, a] + (np.arange(w) + 0.5) * face.span[a] / w
    v = face.bounds[1, b] - (np.arange(h) + 0.5) * face.span[b] / h
    front = (
        (u >= region[0, 0])
        & (u <= region[1, 0])
        & ((v >= region[0, 1]) & (v <= region[1, 1]))[:, None]
    )
    base = np.asarray(row["rgb"], float)
    gap = np.linalg.norm(texture.astype(float) - base, axis=2)
    # The first frame can contain a thread, fingers or another object in
    # front of the case. Restrict observed detail to the dominant finish.
    samples = gap[valid & front]
    limit = np.clip(3 * np.median(samples), 26, 60) if samples.size else 26
    valid &= front & (gap <= limit)
    if "grip_rgb" in row:
        valid &= np.linalg.norm(texture.astype(float) - row["grip_rgb"], axis=2) > gap
    # Fade toward the measured finish at unreliable boundaries instead of
    # printing hard mask contours and compression fringes on the fascia.
    distance = _cv().distanceTransform(valid.astype(np.uint8), _cv().DIST_L2, 5)
    feather = max(2.0, 0.026 * min(h, w))
    alpha = np.clip((distance - 1.0) / feather, 0, 1) * np.clip((limit - gap) / (0.6 * limit), 0, 1)
    image = np.rint(base + alpha[:, :, None] * (texture - base)).astype(np.uint8)
    return image, float(np.count_nonzero(alpha) / max(1, front.sum()))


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
    grip_rgb=None,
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
    if grip_rgb is not None:
        row["grip_rgb"] = grip_rgb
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
    if tray and sum(p.visible for p in source.parts) == 1:
        spec["panel_m"] = tray_front(face, row)[1]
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
    if "panel_m" in spec:
        report["panel_m"] = spec["panel_m"]
    texture = None
    if rest_rgb is not None:
        if rest_rgb.shape != (*stroke.mask.shape, 3) or rest_rgb.dtype != np.uint8:
            raise ValueError("Use the initial RGB frame in the tracked crop")
        texture = _rectify(rest_rgb, face_pixels, shape)
        if tray and "rgb" in row:
            texture, fraction = _tray_texture(texture, stroke, face_pixels, row, face)
            report["opening"].update(
                appearance="observed_front_material", texture_fraction=fraction
            )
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
    if appearance or tray:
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
        rest_rgb=rest if appearance else None,
        grip_rgb=_grip_material(rest, stroke, doc["roi_xywh"]) if tray else None,
    )
    discovery.report["opening"].update(roi_xywh=doc["roi_xywh"], automatic=auto is not None)
    _clock(discovery.report, timing)
    return discovery

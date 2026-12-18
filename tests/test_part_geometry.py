"""Compile observed face regions to disjoint collision shapes and usable joints."""

import json
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
import roboassets as ra

import robovision as rv
from robovision.face_capture import Face
from robovision.part_geometry import footprint
from robovision.parts import bind_parts


def control(kind, boxes, travel):
    return {
        "kind": kind,
        "footprint_m": boxes,
        "positions": np.linspace(0, travel, 9).tolist(),
        "fit": {"outline_iou": 1.0, "cells": 120, "coverage": 0.97, "residual_m": 0.0002},
    }


def fixture():
    part = ra.Part(
        "case", (0, 0, 0.2), (0.6, 0.32, 0.4), ra.Finish((160, 162, 172)), "body", mass=12
    )
    record = ra.ggg.dumps(ra.Asset("box", (part,)), inline=True)
    node = rv.Node("case", "cabinet", record, (0.8, 0.2, 0.05), yaw=0.28)
    controls = {
        "top": control("tray", [[[-0.28, 0.23], [0.28, 0.38]]], 0.22),
        "bottom": control("tray", [[[-0.28, 0.02], [0.11, 0.21]]], 0.2),
        "key": control("push", [[[0.16, 0.11], [0.2, 0.16]], [[0.2, 0.11], [0.23, 0.13]]], 0.004),
    }
    spec = {"asset_sha256": sha256(record).hexdigest(), "face": "-y", "controls": controls}
    plan = {"schema": "robovision/parts/2", "objects": {"case": spec}}
    return node, plan


def test_mixed_controls_roundtrip():
    node, plan = fixture()
    plan["objects"]["case"]["controls"]["key"].update(rgb=[5, 150, 240], mass_kg=0.008)
    (bound,) = bind_parts([node], json.loads(json.dumps(plan)))
    assert bound.yaw == node.yaw
    asset = bound.place.asset
    assert len(asset.joints) == len(asset.sites) == 3
    assert next(j.axis for j in asset.joints if j.name == "key") == (0, 1, 0)
    assert next(s.actions for s in asset.sites if s.name == "key") == ("press",)
    key = [p for p in asset.parts if p.link == "key"]
    assert all(p.finish.rgb == (5, 150, 240) for p in key)
    assert sum(p.mass for p in key) == pytest.approx(0.008)
    assert bound.evidence["functional"]["mass_source"] == "mixed"
    pytest.importorskip("robophysics")
    for j in asset.joints:
        stats = rv.exercise(asset, j.name)
        assert stats["opened"] == pytest.approx(j.travel)
        assert stats["closed"] == pytest.approx(0)
    world = ra.make_world([bound.place])
    state = world.step({world.key("case.key", "effort"): 1}, steps=30)
    assert state[world.key("case.key", "q")] == pytest.approx(0.004)
    assert state[world.key("case.top", "q")] == state[world.key("case.bottom", "q")] == 0


def test_irregular_outline():
    node, plan = fixture()
    face = Face(node.place.asset.bounds, "-y", (80, 120))
    mask = np.zeros(face.shape, bool)
    mask[10:70, 20:45] = True
    mask[50:70, 20:80] = True
    regions, iou = footprint(face, mask)
    assert len(regions) == 2
    assert iou > 0.9
    plan["objects"]["case"]["controls"] = {"key": control("push", regions, 0.006)}
    (fixture_node,) = bind_parts([node], plan)
    parts = fixture_node.place.asset.parts

    def link(u, v):
        point = face.point(u, v, -0.001)
        return [p.link for p in parts if np.all(abs(point - p.center) < p.half)]

    assert link(30, 20) == ["key"]
    assert link(65, 60) == ["key"]
    assert link(65, 20) == ["fixed"]


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("positions", [0, 0.1, 0.2], "five observations"),
        ("positions", [0, 0.1, 0.2, None, np.nan, 0], "nonnegative"),
        ("positions", [0, 0.1, 0.2, 0.21, 0.2], "shared timeline"),
        ("kind", "motor", "geometry"),
        ("footprint_m", [[[-1, 0.1], [0, 0.2]]], "fit"),
        ("mass_kg", -1, "mass_kg"),
        ("rgb", [300, 1, 1], "color"),
    ],
)
def test_bad_control(field, value, error):
    node, plan = fixture()
    plan["objects"]["case"]["controls"]["top"][field] = value
    with pytest.raises(ValueError, match=error):
        bind_parts([node], plan)


def test_no_duplicate_regions():
    node, plan = fixture()
    controls = plan["objects"]["case"]["controls"]
    controls["other"] = deepcopy(controls["key"])
    with pytest.raises(ValueError, match="Overlapping"):
        bind_parts([node], plan)


@pytest.mark.parametrize("name", ["-x", "+x", "-y", "+y", "-z", "+z"])
def test_raised_cap_and_housing(name):
    from robovision.discover_parts import _panel
    from robovision.face_capture import FaceCapture
    from robovision.part_geometry import compile_controls
    from robovision.part_motion import depth_motions

    node, _ = fixture()
    source = node.place.asset
    face = Face(source.bounds, name, (100, 140))
    h = np.full((15, *face.shape), -0.022, dtype=np.float32)
    stroke = np.sin(np.linspace(0, np.pi, 15)) ** 2 * 0.007
    h[:, 31:56, 40:69] = -0.005 - stroke[:, None, None]
    capture = FaceCapture(face, h, None)
    (button,), _ = depth_motions(capture, tolerance=0.001)
    panel, caps, support = _panel(capture, {"pad": button}, 0.001)
    assert support == 1.0
    row = control("push", footprint(face, button.mask)[0], 0.007)
    row["surface_m"] = caps["pad"]
    doc = {"asset_sha256": "a" * 64, "controls": {"pad": row}, "face": name, "panel_m": panel}
    model, _ = compile_controls(source, doc)
    exposed = max(
        face.outward @ p.center + p.half[face.normal] for p in model.parts if p.link == "fixed"
    )
    assert exposed == pytest.approx(face.sign * panel)
    assert face.outward @ model.joints[0].handle - exposed == pytest.approx(0.017)
    row["surface_m"] = panel - face.sign * 0.001
    with pytest.raises(ValueError, match="above"):
        compile_controls(source, doc)

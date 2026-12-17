"""Automatic moving panels on calibrated scan faces, without part boxes."""

from hashlib import sha256

import numpy as np
import pytest
import roboassets as ra

import robovision as rv
from robovision.panel_discovery import infer_panel
from robovision.parts import bind_parts

pytest.importorskip("cv2")


def fixture():
    box = ra.Part("block", (0, 0, 0.2), (0.4, 0.3, 0.4), ra.Finish((90, 90, 90)), "body", mass=4)
    asset = ra.Asset("block", (box,))
    return rv.Node("unit", "unit", ra.ggg.dumps(asset, inline=True), (0, 0, 0))


FACE = [[20, 20], [220, 20], [220, 220], [20, 220]]


def stroke(hinge=False):
    mask = np.zeros((240, 240), bool)
    mask[40:121, 40:201] = True
    t = np.linspace(0, 1, 21)
    if hinge:
        xyz = np.column_stack([-0.16 + 0.28 * np.cos(t), -0.15 - 0.28 * np.sin(t), t * 0 + 0.28])
    else:
        xyz = np.column_stack([t * 0 + 0.12, -0.15 - 0.21 * t, t * 0 + 0.28])
    return rv.Stroke(rv.fit_joint(xyz), np.array([[180, 80]]), xyz, mask, {}, 8, 3, len(t))


def apply(s, doc, tray=False):
    node = fixture()
    bounds, voids, info = infer_panel(node.place.asset, s, doc, tray=tray)
    link = {"bounds_m": bounds, "trace_m": s.points.tolist(), "inference": info}
    spec = {
        "asset_sha256": sha256(node.record).hexdigest(),
        "joints": {"test": link},
        "voids_m": voids,
    }
    plan = {"schema": "robovision/parts/1", "objects": {"unit": spec}}
    return bind_parts([node], plan)[0]


@pytest.mark.parametrize(("hinge", "tray"), [(False, False), (False, True), (True, False)])
def test_unmarked_panel(hinge, tray):
    n = apply(stroke(hinge), {"face_pixels": FACE}, tray)
    report = n.evidence["functional"]
    assert report["mass_source"] == "proxy_density"
    motion = report["motion"]["test"]
    low, high = motion["bounds_m"]
    assert low[0] == pytest.approx(-0.16, abs=0.005)
    assert high[0] == pytest.approx(0.16, abs=0.005)
    assert low[2] == pytest.approx(0.2, abs=0.005)
    assert high[2] == pytest.approx(0.36, abs=0.005)
    assert motion["inference"]["mask_iou"] > 0.9
    a = n.place.asset
    assert (a.joints[0].pivot is not None) == hinge
    assert a.joints[0].travel == pytest.approx(1 if hinge else 0.21)
    if tray:
        assert len([p for p in a.parts if p.link == "test"]) >= 5
    pytest.importorskip("robophysics")
    assert rv.exercise(a, "test")["closed"] == pytest.approx(0)


def test_depth_projection_without_face_corners():
    doc = {
        "depth": ["frame.npy"],
        "intrinsics": [[500, 0, 120], [0, 500, 120], [0, 0, 1]],
        "world_from_camera": [[1, 0, 0, 0], [0, 0, 1, -1.15], [0, -1, 0, 0.2], [0, 0, 0, 1]],
    }
    n = apply(stroke(), doc)
    assert n.record == apply(stroke(), {"face_pixels": FACE}).record
    doc["world_from_camera"][1][3] = 1.15
    with pytest.raises(ValueError, match="cannot see"):
        apply(stroke(), doc)


def test_reject_unsupported():
    with pytest.raises(ValueError, match="face_pixels"):
        apply(stroke(), {})
    with pytest.raises(ValueError, match="convex"):
        apply(stroke(), {"face_pixels": [[90, 90]] * 4})
    with pytest.raises(ValueError, match="outside"):
        apply(stroke(), {"face_pixels": [[5, 5], [100, 5], [100, 120], [5, 120]]})
    with pytest.raises(ValueError, match="slide"):
        apply(stroke(True), {"face_pixels": FACE}, True)
    s = stroke()
    s.mask[:] = False
    s.mask[40:121, 40:60] = True
    s.mask[40:55, 40:200] = True
    with pytest.raises(ValueError, match="rectangular"):
        apply(s, {"face_pixels": FACE})
    s.mask[:] = False
    s.mask[30:70, 30:70] = True
    with pytest.raises(ValueError, match="handle"):
        apply(s, {"face_pixels": FACE})

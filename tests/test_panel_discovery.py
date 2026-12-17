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
        grip = next(p for p in a.parts if p.name == a.sites[0].part)
        assert grip.link == "test"
        # A finger fits behind the pull, the case remains closed on both sides.
        gap = np.array(grip.center) + [0, grip.half[1] + 0.006, 0]
        assert all(np.any(abs(gap - p.center) > p.half + 0.004) for p in a.parts)
        for x in (-0.199, 0.199):
            assert any(
                p.link == "fixed" and np.all(abs(np.array([x, -0.11, 0.28]) - p.center) < p.half)
                for p in a.parts
            )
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
    with pytest.raises(ValueError, match="disagree with depth"):
        infer_panel(fixture().place.asset, stroke(), doc, depth=np.full((240, 240), 1.4))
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


def test_calibrated_depth_video_without_marks(tmp_path):
    """Pinhole projection of an approaching textured panel seen from off axis."""
    import json

    import cv2

    from robovision.__main__ import main
    from robovision.recording import Writer, entities_for

    take = tmp_path / "take"
    scene = rv.Scene(rv.Camera((400, 400, 490, 150), (0, -1, 0), 1), (fixture(),))
    scene.save(take)
    writer = Writer(take, "photo")
    writer.frame(0, np.zeros((300, 420, 3), np.uint8))
    writer.finish(entities=entities_for(scene, []))
    rng = np.random.default_rng(21)
    background = rng.integers(20, 90, (300, 420), np.uint8)
    panel = rng.integers(100, 240, (72, 112), np.uint8)
    video = tmp_path / "slide.avi"
    stream = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 15, (420, 300))
    if not stream.isOpened():
        pytest.skip("Need MJPEG support")
    names = []
    for i, z in enumerate(np.linspace(1, 0.82, 21)):
        image = background.copy()
        depth = np.full(image.shape, 1.2, dtype=np.float32)
        # Panel spans x=[-.14,.14] and z=[.18,.36] in object coordinates.
        x, y = round(490 - 400 * 0.84 / z), round(150 - 400 * 0.16 / z)
        w, h = round(112 / z), round(72 / z)
        image[y : y + h, x : x + w] = cv2.resize(panel, (w, h))
        depth[y : y + h, x : x + w] = z
        names.append(f"{i}.npy")
        np.save(tmp_path / names[-1], depth)
        stream.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    stream.release()
    calibration = {
        "video": video.name,
        "depth": names,
        "intrinsics": [[400, 0, 490], [0, 400, 150], [0, 0, 1]],
        "world_from_camera": [[1, 0, 0, 0.7], [0, 0, 1, -1.15], [0, -1, 0, 0.2], [0, 0, 0, 1]],
        "tolerance_m": 0.006,
    }
    path = tmp_path / "opening.json"
    path.write_text(json.dumps(calibration))
    plan = tmp_path / "parts.json"
    main(["parts", str(take), "--stroke", str(path), "--infer-panel", "--tray", "-o", str(plan)])
    n = rv.functionalize(scene, plan).nodes[0]
    report = n.evidence["functional"]["motion"]["panel"]
    assert report["inference"]["projection"] == "depth"
    assert n.place.asset.joints[0].travel == pytest.approx(0.18, abs=0.005)
    actual = np.asarray(report["bounds_m"])[:, [0, 2]]
    np.testing.assert_allclose(actual, [[-0.14, 0.18], [0.14, 0.36]], atol=0.012)

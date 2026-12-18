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

    # Same movie without the depth maps. A calibrated section through the
    # tracked patch provides metric motion. The front corners supply its extent.
    doc = {
        "video": video.name,
        "roi_xywh": [156, 85, 28, 24],
        "plane": {
            "pixels": [[170, 70], [170, 150], [90, 150], [90, 50]],
            "xyz_m": [
                [-0.1, -0.15, 0.4],
                [-0.1, -0.15, 0.2],
                [-0.1, -0.35, 0.2],
                [-0.1, -0.35, 0.4],
            ],
        },
        "face_pixels": [[130, 70], [290, 70], [290, 230], [130, 230]],
        "tolerance_m": 0.006,
    }
    path.write_text(json.dumps(doc))
    root = tmp_path / "rgb-only"
    main(
        [
            "discover",
            str(take),
            "--capture",
            str(path),
            "--tray",
            "--validate",
            "--preview",
            "-o",
            str(root),
        ]
    )
    rgb = json.loads((root / "discovery.json").read_bytes())
    assert rgb["controls"]["tray_00"]["travel"] == pytest.approx(0.18, abs=0.005)
    assert rgb["opening"]["automatic"] is False
    assert rgb["time_s"][-1] == pytest.approx(20 / 15, abs=0.0001)
    assert not rgb["preview"]["appearance"]
    assert (
        rv.functionalize(scene, root / "parts.json").nodes[0].record
        == (root / "model.ggg").read_bytes()
    )


@pytest.mark.parametrize("kind", ["slide", "tray", "hinge"])
def test_rgb_stroke_as_discovery(kind, tmp_path):
    import json

    from robovision.face_capture import Face
    from robovision.part_preview import on_front

    node = fixture()
    s = stroke(kind == "hinge")
    image = np.full((240, 240, 3), [90, 60, 40], np.uint8)
    result = rv.panel_from_stroke(
        node,
        s,
        face_pixels=FACE,
        tolerance_m=0.002,
        tray=kind == "tray",
        hollow=kind == "hinge",
        rest_rgb=image,
    )
    report = result.save(tmp_path / "bundle", validate=True)
    assert report["face"] == "-y"
    assert report["frames"] == 21
    assert report["controls"][kind + "_00"]["estimator"] == "rgb_plane"
    assert report["events"][0]["direction"] == "out"
    assert report["responses"]["status"] == "single_stroke"
    assert report["validation"][kind + "_00"]["closed"] == 0
    plan = json.loads((tmp_path / "bundle/parts.json").read_bytes())
    (reloaded,) = bind_parts([node], plan)
    assert reloaded.record == (tmp_path / "bundle/model.ggg").read_bytes()
    assert rv.PartSkin.load(tmp_path / "bundle").image.shape == (192, 192, 3)
    if kind == "tray":
        asset = reloaded.place.asset
        np.testing.assert_allclose(asset.joints[0].handle, s.points[0], atol=1e-8)
        spec = plan["objects"][node.name]
        face = Face(node.place.asset.bounds, "-y", ())
        levels = {
            round(p.center[1] - p.half[1], 7)
            for p in asset.parts
            if p.link == "tray_00" and on_front(p, face, spec)
        }
        assert len(levels) == 2
        spec["controls"]["tray_00"]["grip_m"] = [0.2, 0.1, 0.5]
        with pytest.raises(ValueError, match="grip"):
            bind_parts([node], plan)


def test_rgb_stroke_checks_support():
    with pytest.raises(ValueError, match="face disagrees"):
        rv.panel_from_stroke(fixture(), stroke(), face_pixels=FACE, tolerance_m=0.002, face="+y")
    with pytest.raises(ValueError, match="hinged"):
        rv.panel_from_stroke(fixture(), stroke(), face_pixels=FACE, tolerance_m=0.002, hollow=True)
    with pytest.raises(ValueError, match="initial RGB"):
        rv.panel_from_stroke(
            fixture(),
            stroke(),
            face_pixels=FACE,
            tolerance_m=0.002,
            rest_rgb=np.ones((120, 240, 3), np.uint8),
        )


def test_rgb_tray_finishes_keep_grip_off_the_fascia():
    from dataclasses import replace

    from robovision.rgb_panel import _grip_material

    s = replace(stroke(), colors={"panel": [155, 150, 140]})
    rgb = np.full((*s.mask.shape, 3), [155, 150, 140], np.uint8)
    rgb[75:85, 153:185] = [20, 19, 17]
    rgb[160:210, 100:180] = [8, 12, 229]
    rgb[52:64, 73:86] = [160, 155, 145]
    grip = _grip_material(rgb, s, [150, 65, 40, 30])
    assert grip == [20, 19, 17]
    assert _grip_material(rgb, s, [60, 50, 30, 24]) is None
    result = rv.panel_from_stroke(
        fixture(), s, face_pixels=FACE, tolerance_m=0.002, tray=True, rest_rgb=rgb, grip_rgb=grip
    )
    asset = result.node.place.asset
    site = asset.sites[0]
    pull = next(p for p in asset.parts if p.name == site.part)
    assert list(pull.finish.rgb) == grip
    front = result.report["panel_m"]
    assert min(p.center[1] - p.half[1] for p in asset.parts if p.link == "fixed") == pytest.approx(
        front
    )
    assert pull.center[1] < front
    assert result.texture.min() >= 140
    assert result.texture.max() == 160
    assert 0 < result.report["opening"]["texture_fraction"] < 1
    with pytest.raises(ValueError, match="color"):
        rv.panel_from_stroke(
            fixture(), s, face_pixels=FACE, tolerance_m=0.002, tray=True, grip_rgb=[256, 32, 14]
        )

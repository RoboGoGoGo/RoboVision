import numpy as np
import pytest

import robovision as rv
from robovision.camera import _focal


def test_vanishing_focal():
    # Orthogonal directions, centered vanishing points at +/-500 px.
    rng = np.random.default_rng(42)
    lines = []
    for end in ([819.5, 239.5], [-180.5, 239.5]):
        for start in rng.uniform([100, 90], [490, 351], size=(16, 2)):
            lines.append([start, start + 0.3 * (end - start)])
    assert _focal(lines, 640, 480) == pytest.approx(500, rel=0.02)
    assert _focal(lines[:3], 640, 480) is None


def test_pose_and_projection():
    frame = np.zeros((120, 160, 3), np.uint8)
    k = (160, 160, 79.5, 59.5)
    up = (0, -0.8, -0.6)
    v, u = np.indices(frame.shape[:2])
    depth = 0.9 / (0.6 + (v - k[3]) * 0.8 / k[1])
    depth[22:62, 34:76] *= 0.7
    cam, aligned, evidence = rv.calibrate(frame, depth, intrinsics=k)
    assert evidence["plane_inlier_fraction"] > 0.8
    assert cam.height_m == pytest.approx(0.9, abs=0.002)
    np.testing.assert_allclose(cam.up, up, atol=0.002)
    points = cam.unproject([0, 115], [0, 100], 2.0)
    np.testing.assert_allclose(cam.project(points), [[0, 0], [115, 100]], atol=1e-7)
    assert abs(cam.unproject(0, 0, aligned[0, 0])[2]) < 0.01
    cam, aligned, evidence = rv.calibrate(
        frame, depth * 3, intrinsics=k, height=0.9, monocular=True
    )
    assert evidence["depth_multiplier"] == pytest.approx(1 / 3, rel=0.005)
    np.testing.assert_allclose(aligned, depth, rtol=0.005)


def test_weak_cues_and_invalid_input():
    image = np.zeros((80, 120, 3), np.uint8)
    assert rv.estimate_intrinsics(image)[1].startswith("assumed")
    with pytest.raises(ValueError):
        rv.calibrate(image, np.zeros((80, 120)))
    with pytest.raises(ValueError):
        rv.calibrate(image, np.ones((80, 120)))
    with pytest.raises(ValueError):
        rv.Camera((10, 10, 1, 1), (0, 0, 0), 1)
    cam = rv.Camera((10, 10, 1, 1), (0, 0, -1), 0.5)
    np.testing.assert_allclose(cam.unproject(1, 1, 0.5), [0, 0, 0])
    with pytest.raises(ValueError):
        cam.project([0, 0, 2])


def test_sparse_anchor_scale():
    frame = np.zeros((80, 120, 3), np.uint8)
    d = np.full(frame.shape[:2], 2.0)
    d[5, 5] = 4
    anchors = [(5, 5, 1.0), (60, 40, 1.0), (119, 79, 3.0)]
    cam, depth, evidence = rv.calibrate(frame, d, up=(0, 0, -1), anchors=anchors, monocular=True)
    assert cam.height_m == pytest.approx(1.0)
    assert evidence["depth_multiplier"] == pytest.approx(0.5)
    assert evidence["depth_anchors"]["disagreement"]
    assert depth[0, 0] == 1.0 and d[0, 0] == 2.0
    for bad in [[], [(0.1, 1, 1)], [(120, 0, 1)], [(10, 1, 0)], [(0, 0, np.nan)], [(1, 1, 1)] * 2]:
        with pytest.raises(ValueError):
            rv.calibrate(frame, d, monocular=True, anchors=bad)
    for options in ({"height": 1.0, "monocular": True}, {"monocular": False}):
        with pytest.raises(ValueError, match="anchors"):
            rv.calibrate(frame, d, anchors=anchors, **options)


def test_known_distances_include_perspective_and_depth():
    rgb = np.zeros((80, 120, 3), np.uint8)
    depth = np.full((80, 120), 2.0)
    depth[:, 80:] = 4
    depth[40, 20] = 0
    options = {"monocular": True, "intrinsics": (100, 150, 20, 40), "up": (0, 0, -1)}
    length = np.hypot(1.6, 1.0)
    spans = [(20, 40, 100, 40, length), (20, 20, 70, 20, 0.50), (20, 30, 70, 30, 5.0)]
    camera, aligned, detail = rv.calibrate(rgb, depth, distances=spans, **options)
    assert camera.height_m == pytest.approx(1)
    assert detail["depth_multiplier"] == pytest.approx(0.5)
    assert detail["measured_distances"]["disagreement"]
    np.testing.assert_allclose(aligned, depth / 2)
    for invalid in [
        [],
        [(5, 6, 5, 6, 1)],
        [(20, 30, 80, 40, -1)],
        [(20, 30, 120, 10, 1)],
        [spans[0], (100, 40, 20, 40, length)],
        [(0, 0, 1, 1, np.inf)],
        [(0, 0, 1)],
    ]:
        with pytest.raises(ValueError):
            rv.calibrate(rgb, depth, distances=invalid, **options)
    for conflict in [{"anchors": [(20, 20, 1)]}, {"height": 2}, {"monocular": False}]:
        with pytest.raises(ValueError):
            rv.calibrate(rgb, depth, distances=spans, **{**options, **conflict})

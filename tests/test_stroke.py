import numpy as np
import pytest

from robovision import track_stroke

pytest.importorskip("cv2")

PLANE = {"pixels": [[0, 0], [100, 0], [0, 100]], "xyz_m": [[0, 0, 0], [0.1, 0, 0], [0, -0.1, 0]]}
ROI = [100, 60, 20, 20]


def frames(centers):
    rng = np.random.default_rng(8)
    base = rng.integers(0, 75, (180, 220, 3), dtype=np.uint8)
    tile = rng.integers(95, 255, (50, 50, 3), dtype=np.uint8)
    tile[15:35, 15:35] //= 3
    for x, y in centers:
        image = base.copy()
        image[y - 25 : y + 25, x - 25 : x + 25] = tile
        yield image


def test_slide_and_moving_region():
    points = [(x, 70) for x in range(110, 161, 4)]
    result = track_stroke(frames(points), ROI, plane=PLANE)
    assert result.motion.joint.pivot is None
    assert result.motion.joint.travel == pytest.approx(0.048, abs=0.001)
    assert result.mask[70, 110] and not result.mask[8, 8]
    assert result.colors["panel"][0] > result.colors["handle"][0]
    assert result.distinct > 8


def test_rgbd_hinge():
    angle = np.linspace(0, 1.4, 22)
    centers = np.rint(np.stack([55 + 55 * np.cos(angle), 70 + 55 * np.sin(angle)], 1)).astype(int)
    opts = {"intrinsics": [[1000, 0, 0], [0, 1000, 0], [0, 0, 1]], "world_from_camera": np.eye(4)}
    result = track_stroke(
        frames(centers), ROI, depths=(np.ones((180, 220)) for _ in centers), **opts
    )
    np.testing.assert_allclose(result.motion.joint.pivot, [0.055, 0.07, 1], atol=0.003)
    assert result.motion.joint.travel == pytest.approx(1.4, abs=0.05)
    with pytest.raises(ValueError, match="depth"):
        track_stroke(frames(centers), ROI, depths=[], **opts)


def test_reject_static_repeated_or_moving_camera():
    for points in [[(110, 70)] * 8, [(110, 70)] * 8 + [(126, 70)] * 8]:
        with pytest.raises(ValueError, match="visible|distinct"):
            track_stroke(frames(points), ROI, plane=PLANE)
    with pytest.raises(ValueError, match="Camera"):
        track_stroke(
            (np.roll(x, i * 4, axis=1) for i, x in enumerate(frames([(110, 70)] * 10))),
            ROI,
            plane=PLANE,
        )
    with pytest.raises(ValueError, match="Collinear"):
        track_stroke([], ROI, plane={**PLANE, "pixels": [[0, 0], [1, 1], [2, 2]]})


def test_bad_calibration_and_region():
    with pytest.raises(ValueError, match="four integers"):
        track_stroke(frames([(110, 70)]), [10.0, 20, 30, 40], plane=PLANE)
    with pytest.raises(ValueError, match="residual"):
        track_stroke(
            [],
            ROI,
            plane={
                "pixels": [[0, 0], [100, 0], [0, 100], [100, 100], [50, 50]],
                "xyz_m": [[0, 0, 0], [0.1, 0, 0], [0, -0.1, 0], [0.1, -0.1, 0], [0.07, -0.04, 0]],
            },
        )


def test_discover_without_box():
    from robovision import discover_control

    points = [(x, 70) for x in range(110, 161, 4)]
    result = discover_control(frames(points))
    x, y, w, h = result["roi_xywh"]
    assert abs(x + w / 2 - 110) < 27 and abs(y + h / 2 - 70) < 27
    assert result["coherent_tracks"] >= 3
    assert result["displacement_px"][0] == pytest.approx(48, abs=1)
    with pytest.raises(ValueError, match="opening"):
        discover_control(frames([(110, 70)] * 10))
    with pytest.raises(ValueError, match="fixed camera"):
        discover_control(np.roll(f, 4 * i, axis=1) for i, f in enumerate(frames(points)))

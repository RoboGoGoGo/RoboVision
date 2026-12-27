"""Geometric coverage, occlusion and camera conventions without ML dependencies."""

import numpy as np
import pytest

from robovision.scan_views import Camera, Gaps


def scene(*, block=False, landing=False):
    axis = np.linspace(-0.08, 0.08, 5)
    x, y = np.meshgrid(axis, axis)
    front = np.column_stack([x.ravel(), y.ravel(), np.full(25, -0.9)])
    centers = front
    if block:
        y, z = np.meshgrid(np.linspace(-0.3, 0.3, 150), np.linspace(-1.3, -0.7, 150))
        centers = np.vstack([front, np.column_stack([np.full(y.size, 0.4), y.ravel(), z.ravel()])])
    item = {
        "id": 1,
        "box": {"center": [0, 0, -1], "half": [0.1] * 3, "rotation": np.eye(3)},
        "contact": {"support": 0, "transfer_angles": [] if landing else [15]},
    }
    return Gaps(item, centers, np.arange(len(centers)) < 25, 0.006)


def camera(x=0.0):
    return Camera.recorded(
        {"pos": [x, 0, 0], "R": np.eye(3), "k": [400, 400, 320, 240]}, [640, 480]
    )


def side():
    return Camera(
        np.array([1.0, 0.0, -1]),
        np.array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]]),
        camera().k,
        camera().size,
    )


def test_unseen_side_beats_repeat_and_blocked_camera():
    gaps = scene()
    sources = [camera(x) for x in (-0.12, -0.05, 0)]
    assert gaps.missing.sum() == 100
    assert gaps.score(camera(), sources) == 0
    assert gaps.score(side(), sources) > 20
    assert scene(block=True).score(side(), sources) == 0
    hint = gaps.suggest(sources)
    assert hint["reference"] == 2 and hint["visible"] > 0
    assert len(hint["markers"]) == 12
    assert np.sign(hint["position"][0]) == np.sign(hint["turn"])
    assert hint == gaps.suggest(sources)


def test_support_probes_do_not_see_through_target():
    gaps = scene(landing=True)
    assert len(gaps.points) == 197
    cam = side()
    cam.position[1] = 0.15
    visible = gaps.visible(cam)[gaps.body :]
    assert visible[0] and not visible[12]
    gaps.missing[:] = False
    assert gaps.suggest([camera()]) == {"samples": 197, "missing": 0}


def test_recorded_camera_coordinates_and_invalid_inputs():
    uv, z = camera(0.1).project(np.array([[0.1, 0.15, -1]]))
    np.testing.assert_allclose(uv, [[0.5, 0.375]])
    np.testing.assert_allclose(z, [1])
    with pytest.raises(ValueError, match="camera"):
        camera(np.nan)
    assert "position" not in scene().suggest([camera(3.0)])


def test_missing_support_probes_surround_the_footprint():
    gaps = scene()
    item = {
        "id": 1,
        "box": {"center": gaps.center, "half": [0.08, 0.12, 0.15], "rotation": np.eye(3)},
        "contact": {"support": None},
    }
    base = Gaps(item, gaps.points, np.ones(gaps.body), 0.005)
    assert base.priority == "base"
    offsets = abs(base.points[base.body :] - base.center)
    assert (offsets[:, ::2] > base.half[::2]).any(axis=1).all()


def test_reference_favors_centered_subject_over_last_frame():
    gaps = scene()
    hint = gaps.suggest([camera(), camera(0.5), camera(0.68)])
    assert hint["reference"] == 0


def test_held_depth_outside_image_and_behind_surface(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from evaluate_scan_views import observed

    gaps = scene()
    depth = np.ones((480, 640))
    assert not observed(camera(4.0), depth, gaps).any()
    depth[:] = 0.9
    measured = observed(camera(), depth, gaps)
    assert measured.sum() == 25
    assert not (measured & gaps.missing).any()

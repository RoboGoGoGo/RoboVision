import json

import numpy as np
import pytest

from robovision.gaussian_video import _interpolate, _split
from robovision.hybrid import rescale
from robovision.registration import Frame
from robovision.rgbmap import Sweep
from robovision.survey.video import cameras, review_files, triangulate


def test_studio_refits_partial_and_complete_tracks():
    from robovision.survey.worker import fit

    views = cameras(desk())
    obs = {"0": [120, 80]}
    assert fit({"views": views, "obs": obs})["issues"]
    obs.update({"1": [104, 80], "2": [88, 80]})
    assert "High uncertainty" in fit({"views": views, "obs": obs})["issues"]
    obs["4"] = [56, 80]
    result = fit({"views": views, "obs": obs})
    assert not result["issues"]
    np.testing.assert_allclose(result["xyz"], [0, 0, 2], atol=1e-6)
    with pytest.raises(ValueError, match="video cameras"):
        fit({"views": views[:2], "obs": obs})


def desk():
    rgb = np.random.default_rng(2).integers(0, 256, (160, 240, 3), dtype=np.uint8)
    poses = np.stack([np.eye(4)] * 5)
    poses[:, 0, 3] = np.arange(5) * 0.16
    frames = tuple(
        Frame(np.roll(rgb, -16 * i, axis=1), (200, 200, 120, 80), depth=np.full((160, 240), 2.0))
        for i in range(5)
    )
    return Sweep(frames, poses)


def test_fit_screen_and_refit():
    v = cameras(desk())
    marks = {str(i): [120 - 16 * i, 80] for i in range(5)}
    fit = triangulate(v, marks)
    assert not fit["issues"]
    np.testing.assert_allclose(fit["xyz"], [0, 0, 2], atol=1e-6)
    assert max(fit["errors"].values()) < 1e-6
    assert "Check marks" in triangulate(v, {**marks, "1": [160, 100]})["issues"]
    assert triangulate(v, {"1": [104, 80]})["issues"]
    assert triangulate(v, {"1": [104, 80], "2": [88, 80]})["issues"]
    assert triangulate(v, {str(i): [120, 80] for i in range(5)})["issues"]
    with pytest.raises(ValueError):
        triangulate(v, {"-1": [0, 0], "0": [0, 0]})


def test_tracks_recover_plane_depth_and_save_views():
    pytest.importorskip("cv2")
    files, summary = review_files(desk(), [1, 7, 13, 19, 25], None)
    report = json.loads(files["review.json"])
    assert summary["screened"] >= 8
    assert len(files) == 6 and report["holdout"] is None
    good = [p for p in report["landmarks"] if not p["issues"]]
    assert np.median([p["xyz"][2] for p in good]) == pytest.approx(2, abs=0.02)
    assert all(len(p["obs"]) >= 3 for p in good)


def test_distance_calibration_scales_all_layers():
    vertices = np.zeros((10, 14))
    vertices[:, 2] = 2
    scan, v, factor = rescale(desk(), vertices, None, [120, 80, 180, 80, 1.2])
    assert factor == pytest.approx(2.0)
    np.testing.assert_allclose(scan.poses[:, 0, 3], np.arange(5) * 0.32)
    np.testing.assert_allclose(scan.frames[0].depth, 4)
    np.testing.assert_allclose(v[:, 2], 4)
    np.testing.assert_allclose(v[:, 7:10], np.log(2))
    with pytest.raises(ValueError):
        rescale(desk(), vertices, [3, 3, 2], [120, 80, 180, 80, 1.2])
    with pytest.raises(ValueError):
        rescale(desk(), vertices, None, [120, 80, 120, 80, 1.2])


def test_holdout_never_used_in_fit():
    ids, photos, held = _split([0, 2, 5, 6, 8, 10], list("abcdef"))
    assert held == (6, "d")
    assert 6 not in ids and "d" not in photos
    assert _split(ids[:3], photos[:3])[2] is None
    pose, k, nearest = _interpolate(desk(), ids, 6)
    assert nearest == 2
    assert pose[0, 3] == pytest.approx(0.16 * 7 / 3)
    np.testing.assert_allclose(k, [200, 200, 120, 80])
    with pytest.raises(ValueError):
        _interpolate(desk(), ids, 5)


def test_short_baseline_is_flagged_despite_exact_pixels():
    views = cameras(desk())
    for i, v in enumerate(views):
        v["pos"][0] = i * 0.06
    fit = triangulate(views, {str(i): [120 - 6 * i, 80] for i in range(5)})
    assert "High uncertainty" in fit["issues"]


def test_reconstruction_holds_out_before_depth_and_optimization(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from robovision import gaussian_video as video
    from robovision import hybrid

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)),
    )
    sweep = desk()
    monkeypatch.setattr(video, "keyframes", lambda source, views: (list(range(6)), list("abcdef")))

    def infer(images):
        assert images == list("abcef")
        return sweep

    monkeypatch.setattr(video, "MultiView", lambda model: infer)
    monkeypatch.setattr(video, "optimize", lambda *args: (np.zeros((8, 14)), sweep, 0.4, 0.2))
    monkeypatch.setattr(video, "_evaluate", lambda v, s, ids, held: held)

    def build(out, v, s, ids, **kwargs):
        assert ids == [0, 1, 2, 4, 5]
        assert kwargs["review"] and kwargs["holdout"] == (3, "d")
        return {}

    monkeypatch.setattr(hybrid, "build", build)
    video.reconstruct("desk.mp4", tmp_path / "scan.zip", model_dir="model", views=5)

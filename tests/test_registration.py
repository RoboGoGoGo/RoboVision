import json

import numpy as np
import pytest

import robovision as rv
from robovision.registration import _bootstrap

cv = pytest.importorskip("cv2")
K = (300, 300, 159.5, 119.5)


def test_metric_registration():
    rng = np.random.default_rng(4)
    image = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    frames = [
        rv.Frame.capture(np.roll(image, x, axis=1), intrinsics=K, depth=np.ones((240, 320)))
        for x in (0, 12, 21)
    ]
    registered = rv.register(frames)
    assert len(registered.poses) == 3
    for transform, shift in zip(registered.poses, [0, 0.04, 0.07], strict=True):
        np.testing.assert_allclose(transform[:3, 3], [shift, 0, 0], atol=0.002)
        np.testing.assert_allclose(transform[:3, :3], np.eye(3), atol=0.002)
    assert registered.diagnostics[1]["inliers"] > 30
    json.dumps(registered.report(), allow_nan=False)
    with pytest.raises(ValueError, match="baseline"):
        rv.register(frames, baseline=0.1)
    with pytest.raises(ValueError, match="masks"):
        rv.register(frames, foreground=True)


def test_rgb_scale_and_outliers():
    p = np.random.default_rng(30).uniform([-0.3, -0.2, 0.7], [0.3, 0.2, 1.6], (120, 3))
    k = np.array([[520.0, 0, 320], [0, 520, 240], [0, 0, 1]])
    r = cv.Rodrigues(np.array([0.02, 0.1, -0.05]))[0]
    t = np.array([-0.15, 0.01, 0.01])

    def project(x):
        q = x @ k.T
        return q[:, :2] / q[:, 2:]

    a = project(p)
    b = project(p @ r.T + t)
    b[:15] = np.roll(b[:15], 4, axis=0)
    transform, xyz, valid, report = _bootstrap(a, b, k, k, np.linalg.norm(t))
    assert report["inliers"] >= 100
    np.testing.assert_allclose(transform[:3, :3], r, atol=1e-5)
    np.testing.assert_allclose(transform[:3, 3], t, atol=1e-5)
    np.testing.assert_allclose(xyz[valid], p[valid], atol=1e-4)
    with pytest.raises(ValueError):
        _bootstrap(a, a, k, k, 0.3)


def test_invalid_frames():
    frame = rv.Frame.capture(np.zeros((64, 64, 3), np.uint8), intrinsics=K)
    with pytest.raises(ValueError, match="baseline"):
        rv.register([frame, frame])
    with pytest.raises(ValueError, match="texture"):
        rv.register([frame, frame], baseline=0.1)
    with pytest.raises(ValueError, match="Depth"):
        rv.Frame(frame.rgb, K, depth=np.ones((3, 2)))
    with pytest.raises(ValueError, match="mask"):
        rv.Frame(frame.rgb, K, mask=np.zeros((64, 64)))


def test_refine_shared_landmarks():
    from robovision.adjustment import refine_cameras

    rng = np.random.default_rng(7)
    xyz = rng.uniform([-0.1, -0.1, 0.6], [0.2, 0.2, 1.5], size=(80, 3))
    frames = [rv.Frame(np.zeros((240, 320, 3), np.uint8), K) for _ in range(3)]
    features = []
    poses = []
    for i, frame in enumerate(frames):
        p = np.eye(4)
        p[0, 3] = -0.10 * i
        q = (xyz + p[:3, 3]) @ frame.k.T
        features.append((q[:, :2] / q[:, 2:], None))
        p[1, 3] = 0.002 * i
        poses.append(p)
    idx = np.arange(len(xyz))
    updated, report = refine_cameras(
        poses, frames, features, [(0, 1, idx, idx), (1, 2, idx, idx)], 0.1
    )
    assert report["loss"] == "cauchy"
    assert report["final_median_px"] < report["initial_median_px"] * 0.1
    np.testing.assert_allclose(updated[:, 1, 3], 0.0, atol=0.0001)
    assert np.linalg.norm(updated[1, :3, 3]) == pytest.approx(0.1)
    np.testing.assert_allclose(updated[0], np.eye(4))


def test_first_frame_scale_estimate():
    from robovision.registration import _estimate_scale

    uv = np.column_stack([np.arange(12), np.arange(12)])
    depth = np.full((12, 12), 0.8)
    depth[:3, :3] = 3.0
    xyz = np.zeros((12, 3))
    xyz[:, 2] = 4.0
    scale, details = _estimate_scale(uv, xyz, depth)
    assert scale == pytest.approx(0.2) and details["scale_samples"] == 12
    frame = rv.Frame.capture(np.zeros((12, 12, 3), np.uint8), intrinsics=K)
    with pytest.raises(ValueError, match="unscaled"):
        rv.register([frame, frame], baseline=0.1, scale_depth=depth)


def test_loop_and_adjustment_beyond_sixteen_views():
    rgb = np.random.default_rng(8).integers(0, 256, (180, 240, 3), dtype=np.uint8)
    frames = [
        rv.Frame(np.roll(rgb, x, axis=1), K, depth=np.ones((180, 240)))
        for x in [*range(0, 46, 5), *range(40, -1, -5)]
    ]
    result = rv.register(frames)
    assert result.diagnostics[0]["bundle_adjustment"]["landmarks"] > 20
    assert result.diagnostics[0]["bundle_adjustment"]["loss"] == "soft_l1"
    assert 0 in result.diagnostics[-1]["loop_views"]
    assert 5 in result.diagnostics[13]["loop_views"]
    np.testing.assert_allclose(result.poses[-1], np.eye(4), atol=0.003)
    json.dumps(result.report(), allow_nan=False)

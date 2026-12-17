import json
from dataclasses import replace

import numpy as np
import pytest

import robovision as rv
from robovision import photogrammetry as photo


def sequence():
    """A lateral sweep past two textured planes at 1 and 2 metres."""
    rng = np.random.default_rng(73)
    background = rng.integers(0, 255, (320, 600, 3), dtype=np.uint8)
    foreground = rng.integers(0, 255, (192, 208, 3), dtype=np.uint8)
    frames = []
    depths = []
    for i in range(7):
        rgb = background[:, 10 * i : 10 * i + 480].copy()
        depth = np.full((320, 480), 2.0)
        x = 184 - 20 * i
        rgb[68:260, x : x + 208] = foreground
        depth[68:260, x : x + 208] = 1
        frames.append(rv.Frame(rgb, (400, 400, 239.5, 159.5)))
        depths.append(depth)
    return frames, depths


def test_fixed_camera_reconstruction():
    pytest.importorskip("cv2")
    pytest.importorskip("pycolmap")
    frames, depths = sequence()
    # An intentionally biased prediction. The known first step fixes global scale.
    stream = iter(depths)
    aligned, reg, detail = rv.register_rgb(
        frames, predictor=lambda _: next(stream) * 2, baseline=0.05
    )
    assert detail["intrinsics"] == "supplied"
    assert detail["depth_multiplier"] == pytest.approx(0.5, abs=0.025)
    assert reg.scale_source == "baseline"
    assert reg.diagnostics[0]["landmarks"] > 100
    assert reg.diagnostics[0]["mean_error_px"] < 0.5
    json.dumps(reg.report(), allow_nan=False)
    np.testing.assert_allclose(reg.poses[0], np.eye(4))
    for i, (frame, pose) in enumerate(zip(aligned, reg.poses, strict=True)):
        assert frames[i].depth is None and frames[i].intrinsics == frame.intrinsics
        np.testing.assert_allclose(pose[:3, 3], [-0.05 * i, 0, 0], atol=0.01)
        np.testing.assert_allclose(frame.depth, depths[i], atol=0.075)


def bundle(frames, refine):
    n = len(frames)
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 0, 3] = -0.25 * np.arange(n)
    points = [(x, y, 5 if x < 240 else 10) for x in range(5, 480, 10) for y in range(5, 320, 10)]
    return poses, (400, 400, 239.5, 159.5), [points] * n, {"landmarks": len(points)}


@pytest.mark.parametrize("method", ["estimated", "depth_anchors", "measured_distances"])
def test_shared_scale_and_local_guidance(monkeypatch, method):
    pytest.importorskip("cv2")
    monkeypatch.setattr(photo, "_bundle", bundle)
    frames = sequence()[0][:3]
    depth = np.ones((320, 480))
    depth[:, :240] = 0.94
    depth[:, 240:] = 2.12
    biases = iter([2.0, 2.5, 1.7])
    options = {
        "estimated": {},
        "depth_anchors": {"anchors": [(90, 100, 1.0)]},
        "measured_distances": {"distances": [(40, 40, 120, 40, 0.2)]},
    }[method]
    aligned, reg, detail = rv.register_rgb(
        frames, predictor=lambda _: depth * next(biases), refine_focal=True, **options
    )
    factor = 2.0 if method == "estimated" else 1.0
    assert reg.scale_source == method
    assert detail["intrinsics"] == "bundle_adjusted"
    json.dumps(detail, allow_nan=False)
    for i, f in enumerate(aligned):
        assert f.depth[100, 100] == pytest.approx(factor, rel=0.01)
        assert f.depth[100, 360] == pytest.approx(2 * factor, rel=0.01)
        assert reg.poses[i][0, 3] == pytest.approx(-0.05 * i * factor, rel=0.01)


def test_bad_rgb_inputs(monkeypatch):
    frames, depths = sequence()

    def solve(views, **options):
        return rv.register_rgb(views, predictor=lambda _: depths[0], **options)

    with pytest.raises(ValueError, match="three"):
        solve(frames[:2])
    with pytest.raises(ValueError, match="sensor"):
        solve([*frames[:2], replace(frames[2], depth=depths[2])])
    with pytest.raises(ValueError, match="intrinsics"):
        solve([*frames[:2], replace(frames[2], intrinsics=(400, 400, 239, 159))])
    with pytest.raises(ValueError, match="baseline"):
        solve(frames, baseline=-1)
    with pytest.raises(ValueError, match="one scale"):
        solve(frames, anchors=[(40, 40, 2.0)], baseline=1)
    with pytest.raises(ValueError, match="triangulated"):
        photo._guided_depth(depths[0], [])
    with pytest.raises(ValueError, match="positive"):
        photo._guided_depth(depths[0] * 0, [])
    monkeypatch.setattr(photo, "_bundle", bundle)
    with pytest.raises(ValueError, match="full image"):
        rv.register_rgb(frames, predictor=lambda _: depths[0][1:])

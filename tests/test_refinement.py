"""Feature-based checks of estimated object sweep cameras, without neural models."""

import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import robovision as rv
from robovision import refinement as ref


@pytest.fixture
def sweep():
    rng = np.random.default_rng(123)
    n = 10
    world = rng.uniform(-0.55, 0.55, (96, 3)) + [0, 0, 3]
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, :3, :3] = Rotation.from_euler("y", np.linspace(0, 1.1, n)[:, None]).as_matrix()
    poses[:, :3, 3] = [0, 0, 3] - 3 * poses[:, :3, 2]
    camera = np.repeat(np.arange(n), len(world))
    point = np.tile(np.arange(len(world)), n)
    xyz = np.einsum("nij,nj->ni", poses[camera, :3, :3], world[point]) + poses[camera, :3, 3]
    pixels = xyz[:, :2] / xyz[:, 2:] * 520 + [320, 240]
    pixels += rng.normal(0, 0.18, pixels.shape)
    pixels[::90] += 40
    tracks = ref._Tracks(camera, point, pixels)
    noisy = poses.copy()
    noisy[1:, :3, :3] = (
        Rotation.from_rotvec(rng.normal(0, 0.008, (n - 1, 3))).as_matrix() @ poses[1:, :3, :3]
    )
    noisy[1:, :3, 3] += rng.normal(0, 0.015, (n - 1, 3))
    noisy[1, :3, 3] *= np.linalg.norm(poses[1, :3, 3]) / np.linalg.norm(noisy[1, :3, 3])
    alignment = rv.Registration(tuple(noisy), ({"method": "da3"},), "baseline")
    rgb = np.zeros((480, 640, 3), np.uint8)
    frames = tuple(rv.Frame(rgb, (490, 504, 320, 240)) for _ in range(n))
    return frames, alignment, tracks, poses


@pytest.mark.parametrize("source", ["baseline", "arbitrary"])
def test_bundle_preserves_reference_and_recovers_lens(sweep, monkeypatch, source):
    frames, registration, tracks, poses = sweep
    registration = replace(registration, scale_source=source)
    monkeypatch.setattr(ref, "_tracks", lambda *args: tracks)
    views, updated = ref.refine_cameras(frames, registration)
    detail = updated.diagnostics[-1]
    assert detail["accepted"] and not detail["windows"]
    assert detail["median_after_px"] < 0.5 < detail["median_before_px"]
    assert len({v.intrinsics for v in views}) == 1
    assert views[0].intrinsics == pytest.approx((520, 520, 320, 240), abs=6)
    assert np.array_equal(updated.poses[0], np.eye(4))
    if source == "baseline":
        assert np.linalg.norm(updated.poses[1][:3, 3]) == pytest.approx(
            np.linalg.norm(poses[1, :3, 3])
        )
    assert updated.scale_source == source
    assert frames[0].intrinsics == (490, 504, 320, 240)
    assert len(registration.diagnostics) == 1
    json.dumps(updated.report(), allow_nan=False)


def test_skips_empty_weak_and_inconsistent_tracks(sweep, monkeypatch):
    pytest.importorskip("cv2")
    frames, a, tracks, _ = sweep
    views, b = ref.refine_cameras(frames, a)
    assert views is frames and b.poses is a.poses
    assert b.diagnostics[-1]["reason"] == "no_tracks"
    for count, reason in [(6, "few_multiview_tracks"), (96, "weak_support")]:
        keep = tracks.landmarks < count
        pixels = np.random.default_rng(14).uniform(0, 400, (keep.sum(), 2))
        wrong = ref._Tracks(tracks.cameras[keep], tracks.landmarks[keep], pixels)
        monkeypatch.setattr(ref, "_tracks", lambda *args, data=wrong: data)
        views, b = ref.refine_cameras(frames, a)
        assert views is frames and b.poses is a.poses
        assert b.diagnostics[-1]["reason"] == reason
        json.dumps(b.report(), allow_nan=False)
    with pytest.raises(ValueError, match="estimated"):
        ref.refine_cameras(frames, replace(a, scale_source="depth"))


def test_overlapping_windows_can_repair_reversed_motion(sweep, monkeypatch):
    frames, a, tracks, poses = sweep
    bad = poses.copy()
    bad[5:] = poses[4::-1]
    calls = []

    def local(images):
        start = (0, 2, 5)[len(calls)]
        calls.append(start)
        relative = poses[start : start + len(images)] @ np.linalg.inv(poses[start])
        relative[:, :3, 3] *= 1 + start
        return frames[: len(images)], rv.Registration(tuple(relative), (), "arbitrary")

    monkeypatch.setattr(ref, "_tracks", lambda *args: tracks)
    _, fixed = ref.refine_cameras(frames, replace(a, poses=tuple(bad)), motion=local)
    assert calls == [0, 2, 5]
    assert fixed.diagnostics[-1]["windows"]
    assert fixed.diagnostics[-1]["accepted"]
    assert np.allclose(ref._centers(np.array(fixed.poses)), ref._centers(poses), atol=0.06)
    with pytest.raises(ValueError, match="no baseline"):
        ref._join(poses, np.tile(np.eye(4), (5, 1, 1)), 3)


def test_low_median_error_is_insufficient_when_many_tracks_disagree(sweep, monkeypatch):
    frames, a, tracks, _ = sweep
    # A single mismatched observation on each of 28 out of 96 tracks.
    pixels = tracks.pixels.copy()
    pixels[::90] -= 40
    pixels[::35] += 40
    corrupt = replace(tracks, pixels=pixels)
    monkeypatch.setattr(ref, "_tracks", lambda *args: corrupt)
    views, result = ref.refine_cameras(frames, a)
    detail = result.diagnostics[-1]
    assert views is frames and result.poses is a.poses
    assert detail["median_after_px"] < 0.4 and detail["inlier_fraction"] < 0.75
    assert not detail["accepted"] and detail["reason"] == "weak_support"

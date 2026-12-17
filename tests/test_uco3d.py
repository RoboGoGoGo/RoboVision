"""Offline checks for the object-sweep evaluation protocol."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("cv2")
trimesh = pytest.importorskip("trimesh")


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import evaluate_uco3d

    return evaluate_uco3d


def test_fit_similarity_uses_only_training_cameras(benchmark):
    n = 5
    transform = np.eye(4)
    rotation = Rotation.from_rotvec([0.15, -0.8, 0.45]).as_matrix()
    transform[:3, :3] = rotation * 2.5
    transform[:3, 3] = [0.05, -0.1, 0.14]
    predicted = np.tile(np.eye(4), (n, 1, 1))
    predicted[:, :3, :3] = Rotation.from_rotvec(
        np.arange(n)[:, None] * [0.05, 0.07, 0.14]
    ).as_matrix()
    predicted[:, :3, 3] = np.arange(n)[:, None] * [0.3, 0.1, 0]
    ref = predicted @ np.linalg.inv(transform)
    ref[:, :3] *= 2.5
    fit, angle = benchmark.similarity(predicted, ref)
    assert np.allclose(fit, transform)
    assert angle < 1e-5
    with pytest.raises(ValueError, match="separation"):
        benchmark.similarity(np.tile(np.eye(4), (n, 1, 1)), ref)


def test_held_out_frames_and_camera_interpolation(benchmark):
    frames = np.arange(16) * 10
    numbers = np.arange(151)
    test = benchmark.held_out(frames, numbers)
    assert test == [15, 55, 95, 135] and not set(test) & set(frames)
    with pytest.raises(ValueError, match="gap"):
        benchmark.held_out(frames, frames)
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[1, :3, :3] = Rotation.from_rotvec([0, 0, np.pi / 2]).as_matrix()
    poses[1, :3, 3] = [0, -4, 0]
    result = benchmark._interpolate([0.0, 2.0], poses, [-0.1, 1, 2.2])
    assert np.allclose(result[[0, 2]], poses)
    assert np.allclose(benchmark._centers(result)[1], [2, 0, 0])
    assert np.allclose(result[1, :3, :3], Rotation.from_rotvec([0, 0, np.pi / 4]).as_matrix())


def test_rendered_box_and_denominators(benchmark):
    mesh = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    pose = np.eye(4)
    pose[2, 3] = 1.5
    mask = benchmark.silhouette(mesh, pose, (20, 20, 24, 24), (48, 48))
    assert mask.sum() == 21**2
    pose[2, 3] = -2
    assert not benchmark.silhouette(mesh, pose, (20, 20, 24, 24), (48, 48)).any()
    valid = {
        "targets": [{"iou": x} for x in (0.2, 0.6, 0.7, 0.8)],
        "cloud_median_distance": 0.01,
        "cloud_within_5pct": 0.95,
        "median_rotation_error_deg": 0.2,
        "texture_coverage": 0.8,
    }
    missing = {"error": "missing_scan", "targets": [{"iou": 0}] * 4}
    metrics = benchmark.summarize([valid, missing])
    assert metrics["loaded"] == 1 and metrics["clips"] == 2
    assert metrics["views_at_50"] == 3 and metrics["test_views"] == 8
    assert metrics["objects_at_50"] == 1 and metrics["views_at_75"] == 1
    assert metrics["median_iou"] == 0.1

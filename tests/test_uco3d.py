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
        "surface_within_5pct": 0.7,
        "surface_p90_distance": 0.1,
        "median_rotation_error_deg": 0.2,
        "texture_coverage": 0.8,
    }
    missing = {"error": "missing_scan", "targets": [{"iou": 0}] * 4}
    metrics = benchmark.summarize([valid, missing])
    assert metrics["loaded"] == 1 and metrics["clips"] == 2
    assert metrics["views_at_50"] == 3 and metrics["test_views"] == 8
    assert metrics["objects_at_50"] == 1 and metrics["views_at_75"] == 1
    assert metrics["median_iou"] == 0.1
    assert metrics["surface_within_5pct"] == 0.7
    assert metrics["surface_p90_distance"] == 0.1


def test_surface_distance_detects_excess_and_missing_shape(benchmark):
    cloud = np.column_stack([np.arange(11), np.zeros((11, 2))])
    samples = np.vstack([cloud, cloud + (0, 9.6, 0)])
    result = benchmark.surface_distances(cloud, samples)
    assert result == {
        "cloud_median_distance": 0.0,
        "cloud_within_5pct": 1.0,
        "surface_p90_distance": 1.0,
        "surface_within_5pct": 0.5,
    }
    assert benchmark.surface_distances(2 * cloud + 5, 2 * samples + 5) == result
    partial = benchmark.surface_distances(cloud, cloud[:3])
    assert partial["surface_within_5pct"] == 1.0
    assert partial["cloud_within_5pct"] == round(3 / 11, 5)
    for invalid in (cloud[:0], cloud * np.nan, cloud * 0):
        with pytest.raises(ValueError):
            benchmark.surface_distances(invalid, samples)


def test_progress_and_atomic_final_scores(benchmark, tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    output = tmp_path / "results"
    output.mkdir()
    args = SimpleNamespace(
        root=tmp_path,
        output=output,
        mode="rgb",
        score_only=True,
        resume=False,
        flat_base=False,
        appearance=False,
        texture="local",
    )
    sequences = []
    for key in ("cup", "spoon"):
        video = tmp_path / "dining" / key / "clip" / "rgb_video.mp4"
        video.parent.mkdir(parents=True)
        video.touch()
        sequences.append(
            SimpleNamespace(category=key, name=key, indices=range(10), targets=range(4))
        )
    monkeypatch.setattr(benchmark, "sequences", lambda source: iter(sequences))
    (output / "spoon").mkdir()
    progress = output / "progress.json"

    def check(*args):
        status = json.loads(progress.read_text())
        assert status["status"] == "running" and status["current"] == "spoon"
        assert status["failed"] == ["cup"] and len(status["rows"]) == 1
        return {
            "category": "spoon",
            "targets": [{"iou": 1.0}] * 4,
            "cloud_median_distance": 0.0,
            "cloud_within_5pct": 1.0,
            "surface_within_5pct": 1.0,
            "surface_p90_distance": 0.0,
            "median_rotation_error_deg": 0.0,
            "texture_coverage": 1.0,
        }

    monkeypatch.setattr(benchmark, "score", check)
    report = benchmark.evaluate(args, None)
    status = json.loads(progress.read_text())
    assert status["total"] == 2 and status["current"] is None
    assert status["status"] == "complete" and status["started_ms"] <= status["updated_ms"]
    assert status["rows"] == report["rows"] and report["summary"]["views_at_50"] == 4
    assert json.loads((output / "scores.json").read_text()) == report

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(benchmark, "score", interrupt)
    with pytest.raises(KeyboardInterrupt):
        benchmark.evaluate(args, None)
    status = json.loads(progress.read_text())
    assert status["status"] == "failed" and status["current"] == "spoon"
    assert json.loads((output / "scores.json").read_text()) == report


@pytest.mark.parametrize("mode,refined", [("rgb", True), ("refined", False)])
def test_scoring_rejects_reusing_another_camera_mode(benchmark, monkeypatch, mode, refined):
    from types import SimpleNamespace

    sequence = SimpleNamespace(category="box")
    registration = [{"method": "da3"}]
    if refined:
        registration.append({"method": "feature_refinement", "accepted": False})
    report = {
        "fusion": {
            "registration": registration,
            "sweep": {"masks": "slimsam"},
            "object_label": "box",
        }
    }
    monkeypatch.setattr(benchmark, "registered", lambda *args: (None, report, 0))
    with pytest.raises(ValueError, match="refinement mode"):
        benchmark.score(sequence, None, mode)


def test_scoring_checks_flat_base_setting(benchmark, monkeypatch):
    from types import SimpleNamespace

    sequence = SimpleNamespace(category="box")
    fusion = {
        "registration": [{"method": "da3"}],
        "sweep": {"masks": "slimsam"},
        "object_label": "box",
        "flat_base": {"applied": False},
    }
    monkeypatch.setattr(benchmark, "registered", lambda *args: (None, {"fusion": fusion}, 0))
    with pytest.raises(ValueError, match="base assumption"):
        benchmark.score(sequence, None, "rgb")
    with pytest.raises(ValueError, match="texture mode"):
        benchmark.score(sequence, None, "rgb", flat_base=True, texture="patches")


def test_color_uses_only_overlap_and_exports_separate_review(benchmark, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from PIL import Image

    shape = (24, 32)
    mask = np.zeros(shape, bool)
    mask[:12, :10] = True
    rgb = np.full((*shape, 3), 180, np.uint8)
    color = rgb.copy()
    color[:12, :10, 1] = 150
    color[~mask] = 0
    hit = np.zeros(shape, bool)
    hit[3:14, 5:15] = True

    def images(masks=False):
        for j in range(4):
            yield j, mask if masks else rgb, (12, 12, 10, 10)

    seq = SimpleNamespace(images=images, poses=[np.eye(4)] * 4, indices=[5, 10, 15, 20])
    monkeypatch.setattr(benchmark, "silhouette", lambda *a: hit)
    monkeypatch.setattr(benchmark, "project_base_color", lambda *a: (color, hit))
    targets, tiles = benchmark._targets(seq, None, True)
    assert targets[0]["overlap_pixels"] == 45 and targets[0]["rgb_mae"] == 10
    assert len(tiles) == 4 and targets[-1]["frame"] == 20
    scan = tmp_path / "mug"
    scan.mkdir()
    benchmark._save_review(scan, tiles)
    assert not list(scan.iterdir())
    root = tmp_path / ".robovision" / "mug"
    assert Image.open(root / "checks.webp").size == (1024, 256)
    assert Image.open(root / "colors.webp").size == (1024, 512)
    hit[:] = False
    assert benchmark._targets(seq, None, True)[0][0]["rgb_mae"] is None
    normal, none = benchmark._targets(seq, None, False)
    assert "rgb_mae" not in normal[0] and not none

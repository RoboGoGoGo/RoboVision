"""Reproducibility checks for the benchmarks. No datasets or checkpoints required."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import robovision as rv


@pytest.fixture
def metrics(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import real_metrics

    return real_metrics


def test_one_to_one_and_misses(metrics):
    # A single slightly better pair must not displace two valid matches.
    pairs = metrics.assignment(np.array([[1.0, 0.5], [0.5, 0.49]]))
    assert pairs == [(0, 1), (1, 0)]
    assert metrics.assignment(np.zeros((0, 3))) == []
    assert len(metrics.assignment(np.ones((2, 1)))) == 1
    assert metrics.overlap(np.array([True, True]), np.array([False, True])) == 0.5
    target = {"track": "a", "skin": True, "size_error": 0.2, "held_out": "2", "test_iou": 0.5}
    result = metrics.summary(
        [
            {"targets": [target, {}], "exports": 1, "clean": True},
            {"targets": [{"held_out": "3"}], "exports": 0, "clean": False, "error": "failed"},
        ]
    )
    assert result["targets"] == 3 and result["matches"] == 1
    assert result["exported"] == result["size_within_20pct"] == 1
    assert result["test_targets"] == 2 and result["test_iou_ge_50"] == 1
    assert result["median"]["size_error"] == 0.2
    assert result["median"]["surface_f1"] is None


def test_metre_units_and_symmetry(metrics):
    corners = np.indices((2, 2, 2)).reshape(3, -1).T * 0.1
    assert metrics.diameter(corners) == pytest.approx(0.1 * np.sqrt(3))
    assert metrics.fscore(corners, corners + [0.009, 0, 0]) == 1
    assert metrics.fscore(corners, corners + [0.011, 0, 0]) == 0
    assert metrics.fscore(corners, corners[:4]) == metrics.fscore(corners[:4], corners) == 2 / 3


def test_perception_cache(metrics, tmp_path):
    from real_perception import load, save

    rgb = Image.new("RGB", (13, 20))
    mask = np.arange(20 * 13).reshape(20, 13) % 2 == 0
    z = np.ones((20, 13), dtype=float)
    path = tmp_path / "cache.npz"
    save(path, rgb, [rv.Instance("box", 0.9, mask)], z, "scene/1")
    items, depth = load(path, "scene/1")
    assert items[0].score == 0.9 and items[0].label == "box"
    assert np.array_equal(mask, items[0].mask) and np.array_equal(z, depth)
    with pytest.raises(ValueError, match="Wrong"):
        load(path, "scene/2")
    save(path, rgb, [], z, "scene/2")
    assert not load(path, "scene/2")[0]

from pathlib import Path

import numpy as np


def test_sparse_sampling_and_failure_accounting(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from benchmark_photo import sparse, summary

    depth = np.full((40, 60), 1.5)
    depth[8:13, 13:18] = np.nan
    samples = sparse(depth)
    assert len(samples) == 4
    assert samples[0] == (30, 20, 1.5)
    rows = [
        {"targets": 2, "errors_m": [0.1], "objects": 3, "issues": [], "ms": 250.0},
        {"targets": 4, "errors_m": [], "failure": "No support", "ms": 30.0},
    ]
    report = summary(rows)
    assert report["targets"] == 6 and report["matches"] == 1
    assert report["other_nodes"] == 2 and report["failures"] == 1
    assert report["clean_after_refine"] == 1
    assert report["capture_ms_p50_p90"] == [250.0, 250.0]
    assert report["center_mm_p50_p90"] == [100.0, 100.0]


def test_camera_transfer_uses_relative_pose(monkeypatch):
    import pytest

    import robovision as rv

    pytest.importorskip("robographics")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from evaluate_surfaces import target_camera

    cam = rv.Camera((450, 460, 319.5, 239.5), (0, -0.8, -0.6), 0.98)
    source = {"cam_R_m2c": np.eye(3).flatten(), "cam_t_m2c": [-80, 110, 720]}
    b = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    target = {"cam_R_m2c": b.flatten(), "cam_t_m2c": [115, -20, 810]}
    view = target_camera(cam, source, target, cam.intrinsics)
    point = np.array([0.01, 0.04, 0.075])
    world = cam.basis @ (point + [-0.080, 0.110, 0.720]) + [0, 0, 0.98]
    forward = np.asarray(view.target) - view.eye
    down = -np.asarray(view.up)
    local = np.stack([np.cross(down, forward), down, forward]) @ (world - view.eye)
    np.testing.assert_allclose(local, b @ point + [0.115, -0.020, 0.810], atol=1e-8)

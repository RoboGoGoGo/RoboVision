import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from robovision.__main__ import main
from robovision.survey import registration, solve
from robovision.survey._input import prepare


@pytest.fixture
def marks():
    return json.loads((Path(__file__).parents[1] / "examples/survey.json").read_text())


def test_camera_conventions_and_landmarks(marks, tmp_path):
    path = tmp_path / "marks.json"
    path.write_text(json.dumps(marks))
    out = tmp_path / "fit"
    main(["survey", str(path), "-o", str(out)])
    report = json.loads((out / "survey.json").read_text())
    assert report["source_sha256"] == hashlib.sha256((out / "marks.json").read_bytes()).hexdigest()
    gltf = json.loads((out / "survey.gltf").read_text())
    assert len(gltf["cameras"]) == 3
    assert report["review"]["frames"] == ["1", "2", "3"]
    xyz = np.array(report["landmarks_m"]["Left edge"])
    np.testing.assert_allclose(xyz, [0.18, 0.13, 0.15], atol=0.001)
    registration_data = registration(report)
    np.testing.assert_allclose(registration_data.poses[0], np.eye(4), atol=1e-8)
    first = report["solution"]["cameras"]["1"]
    start = np.array(first["R"]) @ (xyz - first["pos"])
    for i, pose in enumerate(registration_data.poses):
        matrix = np.array(gltf["nodes"][i]["matrix"]).reshape(4, 4).T
        local = np.linalg.inv(matrix) @ [xyz[0], xyz[2], -xyz[1], 1]
        camera = pose @ np.r_[start, 1]
        np.testing.assert_allclose(camera, local * [1, -1, -1, 1], atol=1e-8)
        uv = 900 * camera[:2] / camera[2] + [480, 320]
        np.testing.assert_allclose(uv, marks["points"]["Left edge"]["obs"][str(i + 1)], atol=0.3)
    with pytest.raises(SystemExit):
        main(["survey", str(path), "-o", str(out)])


def test_review_preserves_unreliable_marks(marks):
    marks["points"]["Wrong"] = {"obs": {"1": [280, 100], "2": [490, 360], "3": [235, 465]}}
    marks["points"]["Short"] = {"obs": {"1": [300, 200], "2": [-1, 175]}}
    result = solve(marks)
    assert result["review"]["omitted_marks"][0]["name"] == "Short"
    for name in ("Wrong", "Short"):
        assert result["review"]["landmarks"][name]["issues"]
        assert name not in result["landmarks_m"]
    assert "Left edge" in result["landmarks_m"]


def test_pure_rotation_has_no_metric_export(marks):
    marks["points"] = {}
    corners = marks["reference"]["obs"]["1"]
    marks["reference"]["obs"] = {"2": corners, "10": corners}
    result = solve(marks)
    assert result["review"]["frames"] == ["2", "10"]
    assert "calibration" not in result
    with pytest.raises(ValueError, match="parallax"):
        registration(result)


def test_explicit_grid_and_distance_scale(marks):
    cfg, _, _ = prepare(marks)
    del cfg["reference"]
    assert solve(cfg)["review"]["anchors"] == ["grid 0"]
    del cfg["grids"]
    # Four fixed initial estimates plus a fifth non-coplanar point.
    for name, xyz in zip(
        marks["points"],
        [[0.18, 0.13, 0.15], [0.42, 0.13, 0.15], [0.18, 0.13, 0], [0.18, 0.30, 0.15]],
        strict=True,
    ):
        cfg["points"][name]["init"] = xyz
    for i, (x, y) in enumerate([(0, 0), (0.6, 0), (0.6, 0.4), (0, 0.4)]):
        cfg["points"][str(i)] = {
            "on": "ground",
            "init": [x, y, 0],
            "obs": {f: p[i] for f, p in marks["reference"]["obs"].items()},
        }
    assert "calibration" not in solve(cfg)
    cfg["relations"] = [{"type": "distance", "points": ["0", "1"], "value": 0.6}]
    assert solve(cfg)["review"]["anchors"] == ["distance 0 / 1"]


def test_bad_inputs(marks, tmp_path):
    marks["reference"]["obs"]["1"].reverse()
    source = tmp_path / "bad.json"
    source.write_text(json.dumps(marks))
    with pytest.raises(SystemExit):
        main(["survey", str(source), "-o", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError, match="counterclockwise"):
        solve(marks)
    marks["reference"]["size_m"] = [0, 0.2]
    with pytest.raises(ValueError, match="positive"):
        solve(marks)


def test_render_cameras(marks):
    pytest.importorskip("robographics")
    from robovision.survey import render_cameras

    report = solve(marks)
    for f, camera in render_cameras(report).items():
        calibration = camera.calibration(*marks["image_size"])
        expected = report["solution"]["cameras"][f]
        pose = np.array(calibration["camera_to_world_cv"])
        np.testing.assert_allclose(pose[:3, :3], np.array(expected["R"]).T, atol=1e-7)
        np.testing.assert_allclose(pose[:3, 3], expected["pos"], atol=1e-7)


def test_studio_worker_and_real_sugar_marks(marks):
    from robovision.survey.worker import fit

    with pytest.raises(ValueError, match="rectangle"):
        fit({**marks, "room": {}})
    with pytest.raises(ValueError, match="32"):
        fit({**marks, "points": {str(i): {"obs": {}} for i in range(33)}})
    sugar = json.loads((Path(__file__).parents[1] / "examples/survey-sugar.json").read_text())
    result = fit(sugar)
    assert len(result["gltf"]["cameras"]) == 6
    estimates = result["report"]["landmarks_m"]
    assert set(estimates) == {"lower A", "lower B", "lower C"}
    assert all(0.035 < -p[2] < 0.040 for p in estimates.values())

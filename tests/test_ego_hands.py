"""Metric hand tracks, proxy dynamics, and held-out movement forecasting."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from robovision import ego_hands as hands


@pytest.fixture
def examples(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import ego_batch
    import evaluate_ego_motion

    return ego_batch, evaluate_ego_motion


def trajectory(length=0.16):
    t = np.linspace(0, 1, 61)
    return np.column_stack([length * t, 0.02 * np.sin(t * np.pi), 0.06 * t])


def test_preserve_metric_scale_and_avoid_counting_both_hands():
    xyz = trajectory()
    data = {
        side: (xyz + 1, np.full(61, curl), np.ones(61, bool))
        for side, curl in zip(hands.SIDES, (0.4, 0.7), strict=True)
    }
    segments, counts = hands.windows(data)
    assert len(segments) == 1 and segments[0]["side"] == "right"
    assert counts == {"other_hand": 1}
    path = np.array(segments[0]["lift_path_m"])
    np.testing.assert_allclose(path[-1] - path[0], [0.16, 0, 0.06], atol=0.004)
    np.testing.assert_allclose((path[-1] + path[0])[:2] / 2, [0.45, 0])
    assert path[:, 2].min() == pytest.approx(0.08)
    data["right"][2][14] = False
    data["left"][1][:] = 0.2
    assert hands.windows(data) == ([], {"tracking": 1, "low_curl": 1})


def test_reject_large_or_static_without_rescaling():
    data = {
        k: (trajectory(v), np.ones(61), np.ones(61, bool))
        for k, v in zip(hands.SIDES, (0, 0.42), strict=True)
    }
    assert hands.windows(data) == ([], {"short_or_return": 1, "outside_workspace": 1})


def test_parquet_source_integrity(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    meta = tmp_path / "meta"
    meta.mkdir()
    names = [""] * 188
    state = np.zeros((61, 188))
    for i, side in enumerate(hands.SIDES):
        for k, name in hands.LANDMARKS.items():
            j = i * 94 + 3 * k
            names[j : j + 3] = [f"{side}_{name}_{a}" for a in "xyz"]
            state[:, j : j + 3] = trajectory() @ hands.AXES
            state[:, j] += k * 0.005
        names[i * 94 + 93] = f"{side}_grip_closure"
        state[:, i * 94 + 93] = 0.5
    info = {
        "robot_type": "human_egocentric",
        "fps": 30,
        "total_episodes": 1,
        "coordinate_frame": {"world_up": "-Y", "units": "meters"},
        "features": {"observation.state": {"names": names}},
    }
    (meta / "info.json").write_text(json.dumps(info))
    row = {"episode_index": 0, "tasks": ["test"], "length": 61, "task_index": 0}
    (meta / "episodes.jsonl").write_text(json.dumps(row))
    folder = tmp_path / "data/chunk-000"
    folder.mkdir(parents=True)
    table = {
        "observation.state": state.tolist(),
        "timestamp": np.arange(61) / 30,
        "episode_index": [0] * 61,
        "frame_index": np.arange(61),
        "task_index": [0] * 61,
        "observation.hand_present.left": [1] * 61,
        "observation.hand_present.right": [1] * 61,
        "tracking_quality": [1] * 61,
    }
    path = folder / "episode_000000.parquet"
    pq.write_table(pa.table(table), path)
    record, values = next(hands.load(tmp_path))
    assert len(record["sha256"]) == 64
    assert not values["left"][2].any() and values["right"][2].all()
    np.testing.assert_allclose(
        np.diff(values["right"][0], axis=0), np.diff(trajectory(), axis=0), atol=1e-12
    )
    pq.write_table(pa.table(dict(table, task_index=[1] * 61)), path)
    mismatch, values = next(hands.load(tmp_path))
    assert values is None and "Task ID" in mismatch["rejected"]
    info["coordinate_frame"]["world_up"] = "Z"
    (meta / "info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="metric"):
        hands.manifest(tmp_path)


def test_history_cannot_see_future_or_held_out_groups(examples):
    _, forecast = examples
    xyz = trajectory()
    x, y = forecast.samples(xyz)
    xyz[5:] += 1
    changed, target = forecast.samples(xyz)
    np.testing.assert_array_equal(x[0], changed[0])
    np.testing.assert_allclose(target[0] - y[0], 1000)
    groups = {1: [(x, y)], 2: [(changed, target)]}
    np.testing.assert_array_equal(forecast.fit(groups, 2), forecast.fit({1: groups[1]}, 2))
    data = dict.fromkeys(("human", "panda", "sawyer"), groups)
    result = forecast.evaluate(data)
    assert len(result["folds"]) == 6
    assert all(f["robot_train"] != f["test"] for f in result["folds"])
    with pytest.raises(ValueError, match="two tasks"):
        forecast.evaluate({key: {1: groups[1]} for key in data})


def test_nonlevel_lift_and_placement(examples):
    pytest.importorskip("mujoco")
    if importlib.util.find_spec("robosuite") is None:
        pytest.skip("requires robosuite")
    batch, _ = examples
    path = trajectory()[::10] + [0.37, 0, 0.08]
    attempts, simulation = batch.rollout("panda", path[:, :2], lift=path[:, 2])
    assert simulation is not None and attempts[-1]["success"]
    np.testing.assert_allclose(attempts[-1]["carry_lift_m"], path[1:, 2], atol=0.005)
    with pytest.raises(ValueError, match="heights"):
        batch.rollout("panda", path[:, :2], lift=[0, 1])

"""Optional CPU simulation checks using the locally installed robot assets."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "scan_pick", Path(__file__).resolve().parents[1] / "examples/evaluate_scan_pick.py"
)
pick = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pick)


def scene():
    return {
        "support": {"center": [0, -0.01, 0], "half": [0.45, 0.01, 0.4], "rotation": np.eye(3)},
        "objects": [
            {
                "box": {
                    "center": [-0.15, 0.041, 0.09],
                    "half": [0.05, 0.041, 0.027],
                    "rotation": np.eye(3),
                }
            }
        ],
    }


def test_edited_capture_transform_and_bounds():
    doc = scene()
    fixed, part, _ = pick.layout(doc, 1, "capture")
    assert set(fixed) == {"table"}
    np.testing.assert_allclose(part[0], [0.45, -0.09, 0.041])
    delta = np.eye(4)
    delta[1, 3] = 0.1
    doc["placements"] = [delta.T.ravel()]
    _, part, _ = pick.layout(doc, 1, "capture")
    np.testing.assert_allclose(part[0], [0.45, -0.09, 0.141])
    with pytest.raises(ValueError):
        pick.layout(doc, 2, "capture")
    doc["placements"][0][0] = -1
    with pytest.raises(ValueError, match="rigid"):
        pick.layout(doc, 1, "capture")


@pytest.mark.parametrize("arm", pick.HOME)
def test_collision_replay_and_placement(arm):
    pytest.importorskip("mujoco")
    if importlib.util.find_spec("robosuite") is None:
        pytest.skip("requires robosuite assets")
    doc = scene()
    assert pick.trial(doc, arm, 1, "capture")["success"]
    direct, high = pick.evaluate(doc, arm, 1, "blocked")
    assert direct["grasp"] and not direct["success"]
    assert set(direct["collision"]) == {"barrier", "payload"}
    assert high["success"] and high["miss_mm"] < 20
    doc["objects"][0]["box"]["center"][1] += 0.05
    assert pick.trial(doc, arm, 1, "capture")["reason"] == "unsupported start"


def test_capture_uses_target_surface_and_keeps_other_obstacles():
    doc = scene()
    table = doc["support"]
    upper = {**table, "center": [0, 0.4, 0]}
    doc.update(support=upper, supports=[upper, table])
    doc["objects"][0]["contact"] = {"support": 1}
    fixed, part, _ = pick.layout(doc, 1, "capture")
    assert fixed["support-0"][0][2] == pytest.approx(0.4)
    assert part[0][2] == pytest.approx(0.041)
    doc["objects"][0]["contact"]["support"] = 2
    with pytest.raises(ValueError, match="Unknown support"):
        pick.layout(doc, 1, "capture")


def test_no_landing_preserves_the_recorded_pose():
    pytest.importorskip("mujoco")
    doc = scene()
    doc["supports"] = [doc["support"]]
    doc["objects"][0]["contact"] = {"support": 0, "transfer_angles": []}
    assert pick.trial(doc, "panda", 1, "capture")["reason"] == "no observed landing"
    _, (start, _, _), goal = pick.layout(doc, 1, "replace")
    np.testing.assert_array_equal(start, goal)

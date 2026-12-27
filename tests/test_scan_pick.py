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


@pytest.mark.parametrize("arm", pick.HOME)
def test_offset_avoids_finger_collision_and_rejects_a_full_block(arm, monkeypatch):
    mj = pytest.importorskip("mujoco")
    if importlib.util.find_spec("robosuite") is None:
        pytest.skip("requires robosuite assets")
    doc = scene()
    obstruction = {
        "center": [-0.15, 0.037, 0.139],
        "half": [0.004, 0.037, 0.007],
        "rotation": np.eye(3),
    }
    doc["objects"].append({"box": obstruction})
    result = pick.trial(doc, arm, 1, "capture")
    assert result["success"] and abs(result["grip_offset_mm"]) == 20
    assert {x["wrist_sign"] for x in result["screened_out"]} == {-1, 1}
    assert all(any(g.startswith("finger") for g in x["collision"]) for x in result["screened_out"])
    obstruction["half"][0] = 0.08
    monkeypatch.setattr(mj, "mj_step", lambda *_: pytest.fail("Blocked approach entered dynamics"))
    blocked = pick.trial(doc, arm, 1, "capture")
    assert blocked["reason"] == "predicted collision" and blocked["phase"] == 0
    assert not blocked["success"]


def test_short_object_below_pad_height_stops_before_motion(monkeypatch):
    mj = pytest.importorskip("mujoco")
    if importlib.util.find_spec("robosuite") is None:
        pytest.skip("requires robosuite assets")
    doc = scene()
    box = doc["objects"][0]["box"]
    box["center"][1] = box["half"][1] = 0.003
    monkeypatch.setattr(mj, "mj_step", lambda *_: pytest.fail("Unreachable grasp entered dynamics"))
    result = pick.trial(doc, "panda", 1, "capture")
    assert result["reason"] == "pad out of reach"


def test_refitted_support_keeps_original_base():
    doc = scene()
    surface = doc["support"]
    doc["supports"] = [surface]
    doc["objects"][0]["contact"] = {"support": 0}
    base = pick.base_position(surface)
    _, initial, _ = pick.layout(doc, 1, "capture")
    surface["half"][0] += 0.1
    surface["center"] = [0.04, -0.01, 0.05]
    _, revised, _ = pick.layout(doc, 1, "capture", base=base)
    np.testing.assert_allclose(revised[0], initial[0])

"""First-person carry selection and cross-arm proxy transfer."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from robovision.ego import select, tabletop


def graph():
    event = {
        "event": "carry_candidate",
        "evidence": "stabilized_px",
        "subject": "h",
        "object": "o",
        "start_frame": 0,
        "end_frame": 10,
    }
    rows = [
        {
            "time_s": i / 10,
            "frame": i,
            "stabilization": {"segment": 0},
            "observations": {"h": {}, "o": {"stabilized_px": [300 - 16 * i, 120 + i * i]}},
        }
        for i in range(11)
    ]
    return {
        "nodes": {"h": {"label": "hand"}, "o": {"label": "cup"}},
        "states": rows,
        "events": [event],
    }


@pytest.mark.parametrize(
    "cause", ["gripper", "unstabilized", "reset", "occlusion", "gap", "jump", "stationary"]
)
def test_reject_weak_carries(cause):
    g = graph()
    rows = g["states"]
    if cause == "gripper":
        g["nodes"]["h"]["label"] = "robot gripper"
    elif cause == "unstabilized":
        g["events"][0]["evidence"] = "center_px"
    elif cause == "reset":
        rows[5]["stabilization"]["segment"] = 1
    elif cause == "occlusion":
        rows[4]["observations"]["h"]["recovered"] = True
    elif cause == "gap":
        rows[-1]["time_s"] = 2
    elif cause == "jump":
        rows[3]["observations"]["o"]["stabilized_px"] = [400, 450]
    else:
        for row in rows:
            row["observations"]["o"]["stabilized_px"] = [320, 150]
    with pytest.raises(ValueError, match="stabilized"):
        select(g, [640, 480])


def test_single_longest_carry_preserves_bend_and_rejects_closed_path():
    g = graph()
    g["events"].insert(0, dict(g["events"][0], end_frame=7))
    source = select(g, [640, 480])
    assert source["frames"] == list(range(11))
    xy = tabletop(source)
    np.testing.assert_allclose(np.linalg.norm(xy[-1] - xy[0]), 0.18)
    assert xy[-1, 1] > xy[0, 1] and xy[-1, 0] < xy[0, 0]
    assert np.linalg.norm(xy[3] - xy[[0, -1]].mean(axis=0)) > 0.01
    original = np.array(source["object_stabilized_px"])
    source["object_stabilized_px"] = original * 2 + 40
    np.testing.assert_allclose(tabletop(source), xy, atol=1e-12)
    source["object_stabilized_px"] = np.vstack([original[:6], original[4::-1]])
    with pytest.raises(ValueError, match="start"):
        tabletop(source)


@pytest.mark.parametrize("arm", ["panda", "sawyer"])
def test_simulated_transfer_and_replay(arm, monkeypatch):
    pytest.importorskip("mujoco")
    if importlib.util.find_spec("robosuite") is None:
        pytest.skip("requires robosuite assets")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from types import SimpleNamespace

    import ego_carry as robot

    xy = tabletop(select(graph(), [640, 480]))
    attempts, result = robot.rollout(arm, xy)
    assert attempts[-1]["success"] and robot.path_error(attempts[-1], xy) < 5
    m, trace = result
    assert len(trace.actions) == 3000 and len(trace.states) == 60
    assert len(robot.channels()["action_names"]) == len(trace.actions[0]) == 16
    initial = np.r_[trace.actions[0][:7], 0.04, -0.04, m.qpos0[9:], np.zeros(m.nv)]
    assert len(robot.channels()["state_names"]) == len(initial) == 31
    episode = SimpleNamespace(
        steps=[
            {"state": s, "actions": trace.actions[i * 50 : (i + 1) * 50]}
            for i, s in enumerate([initial, *trace.states])
        ]
    )
    assert robot.verify(episode, arm, xy) == 3000
    trace.states[0][0] += 0.01
    with pytest.raises(AssertionError):
        robot.verify(episode, arm, xy)

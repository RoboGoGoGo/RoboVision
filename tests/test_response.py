"""Action to output inference must survive a later, unused action sequence."""

import numpy as np
import pytest

from robovision.response import Response, fit_response


def program():
    pulse = np.array([0, 0, 0.08, 0.28, 0.49, 0.72, 0.95, 1, 1, 0.8, 0.55, 0.3, 0.12, 0, 0, 0])
    actions = "abxbabxabxbaxabx"
    return {
        k: np.concatenate([pulse if j == k else pulse * 0 for j in actions]) for k in "abx"
    }, 8 * len(pulse)


def test_press_and_toggle():
    history, _ = program()
    expected = np.zeros_like(history["a"])
    for i in (0, 4, 7, 11, 13):
        expected[i * 16 + 5 : i * 16 + 12] = 1
    assert np.array_equal(Response("level", ["a"]).run(history), expected)
    expected[:] = 0
    expected[5:69] = 1
    expected[117:181] = 1
    expected[213:] = 1
    assert np.array_equal(Response("toggle", ["a"]).run(history), expected)


@pytest.mark.parametrize(
    "kind,drivers",
    [("level", ["a"]), ("toggle", ["a"]), ("proportional", ["b"]), ("set_reset", ["b", "x"])],
)
def test_fit_and_later_check(kind, drivers):
    history, start = program()
    rule = Response(kind, drivers, lag_frames=2)
    data = rule.run(history)
    noise = np.random.default_rng(4).normal(0, 0.02, len(data))
    result = fit_response(history, np.clip(data + noise, 0, 1), check_start=start)
    assert result["rule"]["kind"] == kind
    assert result["rule"]["inputs"] == drivers
    assert result["rule"]["lag_frames"] == 2
    assert result["fit_error"] < 0.03 and result["check_error"] < 0.03
    assert np.array_equal(Response(**result["rule"]).run(history), data)
    data[start:] = 1 - data[start:]
    assert fit_response(history, data, check_start=start) is None


def test_refuses_ambiguous_effects_or_missing_actions():
    history, start = program()
    signal = Response("level", ["a"]).run(history)
    assert fit_response(history, signal * 0, check_start=start) is None
    assert fit_response(history, np.roll(signal, -4), check_start=start) is None
    assert fit_response(history, signal, check_start=30) is None
    assert fit_response({**history, "echo": history["a"]}, signal, check_start=start) is None
    history["b"][3] = np.nan
    assert fit_response(history, signal, check_start=start) is None


def test_invalid_response_models():
    with pytest.raises(ValueError, match="type"):
        Response("heater", ["drive"])
    with pytest.raises(ValueError, match="pair"):
        Response("set_reset", ["a", "a"])
    with pytest.raises(ValueError, match="delay"):
        Response("level", ["a"], lag_frames=-1)
    with pytest.raises(ValueError, match="normalized"):
        Response("level", ["a"]).run({"a": [0, None, 1]})


def test_logged_actions_and_idle_windows():
    from robovision.response import verify_trials

    history, start = program()
    controls = {
        k: {"kind": "push", "positions": history[k], "footprint_m": [[[i, 0], [i + 1, 1]]]}
        for i, k in enumerate("ab")
    }
    trials = [
        {
            "start": 16 * i,
            "stop": 16 * (i + 1),
            "target_m": {"a": [0.5, 0.5], "b": [1.5, 0.5], "x": None}[k],
        }
        for i, k in enumerate("abxbabxabxbaxabx")
    ]
    protocol = {"check_start": start, "trials": trials}
    assert verify_trials(protocol, controls) == {
        "idle": [2, 3],
        "actions": {"a": [3, 2], "b": [3, 3]},
    }
    trials[0]["target_m"] = [3.5, 3.5]
    with pytest.raises(ValueError, match="select"):
        verify_trials(protocol, controls)
    trials[0]["target_m"] = None
    with pytest.raises(ValueError, match="Unexpected"):
        verify_trials(protocol, controls)
    trials.pop(0)
    with pytest.raises(ValueError, match="Unlogged"):
        verify_trials(protocol, controls)

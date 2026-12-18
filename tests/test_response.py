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


def color_scene(mode="toggle", bad=None):
    from robovision.face_capture import Face, FaceCapture

    history, start = program()
    n = len(history["a"])
    face = Face(np.array([[0.0, 0.0, 0.0], [0.12, 0.04, 0.08]]), "-y", (80, 120))
    rng = np.random.default_rng(0)
    h = rng.normal(-0.003, 0.0001, (n, *face.shape)).astype(np.float32)
    excluded = np.zeros(face.shape, bool)
    controls = {}
    trials = [
        {
            "start": 16 * i,
            "stop": 16 * (i + 1),
            "target_m": {"a": [0.02, 0.02], "b": [0.09, 0.02], "x": None}[k],
        }
        for i, k in enumerate("abxbabxabxbaxabx")
    ]
    for key, col in (("a", 20), ("b", 90)):
        mask = np.zeros_like(excluded)
        mask[53:67, col - 7 : col + 7] = True
        excluded |= mask
        h[:, mask] -= history[key][:, None] * 0.006
        controls[key] = {
            "kind": "push",
            "positions": (history[key] * 0.006).tolist(),
            "footprint_m": [face.rectangle(mask)[:, face.side].tolist()],
        }
    drivers = ["a", "b"] if mode == "set_reset" else ["a"]
    y = Response(mode, drivers, lag_frames=1).run(history)
    if bad == "later_failure":
        y[start:] = 1 - y[start:]
    colors = np.full((*h.shape, 3), 80, dtype=np.float32)
    colors[:, 13:22, 40:56] = [30, 44, 55] + y[:, None, None, None] * [100, 140, 80]
    if bad == "moved":
        h[:, 13:22, 40:56] += y[:, None, None] * 0.01
    if bad == "exposure":
        colors[:] = 80
        colors += y[:, None, None, None] * [100, 140, 80]
    colors[:, 31:40, 77:92] = 80 + np.roll(y, 29)[:, None, None, None] * 130
    colors += rng.normal(0, 2, colors.shape).astype(np.float32)
    colors += rng.uniform(-12, 12, (n, 1, 1, 3)).astype(np.float32)
    cap = FaceCapture(face, h, colors.clip(0, 255).astype(np.uint8))
    return cap, controls, excluded, {"check_start": start, "trials": trials}


@pytest.mark.parametrize("kind", ["level", "proportional", "toggle", "set_reset"])
def test_visible_output(kind):
    from robovision.indicators import indicators

    cap, controls, mask, trials = color_scene(kind)
    found = indicators(cap, controls, mask, tolerance=0.001, protocol=trials)
    assert found["evidence"] == "logged_trials"
    (out,) = found["outputs"].values()
    assert out["rule"]["kind"] == kind and out["rule"]["lag_frames"] == 1
    assert out["rule"]["inputs"][0] == "a"
    np.testing.assert_allclose(out["bounds_m"], [[0.04, 0.058], [0.056, 0.067]])
    assert found["rejected"][0]["reason"] == "no_unique_repeatable_rule"


@pytest.mark.parametrize("bad", ["later_failure", "exposure", "moved"])
def test_coincidence_or_global_lighting(bad):
    from robovision.indicators import indicators

    cap, controls, mask, trials = color_scene(bad=bad)
    assert not indicators(cap, controls, mask, tolerance=0.001, protocol=trials)["outputs"]


def observed_device(kind="toggle", **options):
    import roboassets as ra

    import robovision as rv

    capture, _, _, trials = color_scene(kind)
    box = ra.Part(
        "housing",
        tuple(capture.face.bounds.mean(axis=0)),
        tuple(capture.face.span),
        ra.Finish((80, 90, 100)),
        "body",
        mass=0.45,
    )
    record = ra.ggg.dumps(ra.Asset("scan", (box,)), inline=True)
    node = rv.Node("console", "object", record, (0.1, 0.3, 0))
    result = rv.discover_parts(
        node,
        zip(capture.colors, 1 - capture.heights, strict=True),
        intrinsics=[[980, 0, 59.5], [0, 980, 39.5], [0, 0, 1]],
        world_from_camera=[[1, 0, 0, 0.06], [0, 0, 1, -1], [0, -1, 0, 0.04], [0, 0, 0, 1]],
        tolerance_m=0.0005,
        trials=trials,
        **options,
    )
    return node, result


def test_replay_color_evidence(tmp_path):
    import json

    from robovision.parts import bind_parts

    node, result = observed_device()
    report = result.save(tmp_path / "verified")
    info = report["responses"]
    assert info["evidence"] == "logged_trials"
    (output,) = info["outputs"].values()
    assert output["rule"]["kind"] == "toggle"
    doc = json.loads((tmp_path / "verified/parts.json").read_bytes())
    (bound,) = bind_parts([node], doc)
    assert bound.record == result.node.record
    assert (
        bound.evidence["functional"]["responses"]["outputs"]["output_00"]["rule"] == output["rule"]
    )
    (light,) = [p for p in bound.place.asset.parts if p.name == "output_00"]
    assert not light.collision
    assert list(light.finish.rgb) == output["initial_rgb"]
    saved = doc["objects"]["console"]["responses"]["outputs"]["output_00"]
    saved["levels"][-128:] = [0] * 128
    with pytest.raises(ValueError, match="holdout"):
        bind_parts([node], doc)


def test_idle_flicker_veto():
    from robovision.indicators import indicators

    cap, controls, mask, trials = color_scene("level")
    cap.colors[34, 13:22, 40:56] = [130, 184, 135]
    outcome = indicators(cap, controls, mask, tolerance=0.001, protocol=trials)
    assert not outcome["outputs"]


@pytest.mark.parametrize("kind", ["level", "toggle", "set_reset", "proportional"])
def test_live_unseen_input(kind, tmp_path):
    import robovision as rv

    _, result = observed_device(kind)
    root = tmp_path / "controller"
    result.save(root)
    device = rv.Device.load(root)
    assert device.evidence == "logged_trials"
    assert device.place.asset == result.node.place.asset
    observed = next(iter(result.report["responses"]["outputs"].values()))
    rule = Response(**observed["rule"])
    travel = {j.name: j.travel for j in device.place.asset.joints}
    histories = {
        key: np.random.default_rng(i + 1).choice([0.0, 0.15, 0.34, 0.78, 1.0], size=40)
        for i, key in enumerate(device.inputs)
    }
    got = []
    for i in range(40):
        commanded = {key: v[i] * travel[key] for key, v in histories.items()}
        got.append(device.sample(commanded)["output_00"])
    np.testing.assert_allclose(got, rule.run(histories), atol=1e-7)
    (lamp,) = [p for p in device.snapshot().parts if p.name == "output_00"]
    assert lamp.finish.rgb == device.colors["output_00"]
    device.reset()
    assert device.levels == {"output_00": 0}
    with pytest.raises(ValueError, match="input"):
        device.sample({})
    (root / "model.ggg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum"):
        rv.Device.load(root)


def test_toggle_from_force():
    pytest.importorskip("robophysics")
    import roboassets as ra

    import robovision as rv

    _, result = observed_device("toggle")
    device = rv.Device(result.node, source_fps=25)
    world = ra.make_world([device.place])
    drive = f"{device.node.name}.{device.inputs[0]}"
    key = world.key(drive, "effort")
    state = device.advance(world, {key: 1}, steps=6)
    assert state[world.key(drive, "q")] > 0.005
    assert device.levels["output_00"] == 0  # one observation frame is eight simulation ticks
    device.advance(world, {key: 1}, steps=20)
    assert device.levels["output_00"] == 1
    device.advance(world, {key: -1}, steps=25)
    assert device.levels["output_00"] == 1
    device.advance(world, {key: 1}, steps=25)
    assert device.levels["output_00"] == 0


def test_display_reuses_graphics_scene():
    pytest.importorskip("robographics")
    import roboassets as ra

    import robovision as rv

    _, result = observed_device("level")
    device = rv.Device(result.node)
    visuals = ra.Visuals([device.place])
    n = visuals.scene.part_count
    display = device.attach(visuals)
    assert visuals.scene.part_count == n + 1
    layer, front, back = display._layers["output_00"]
    np.testing.assert_allclose(layer[0], back)
    command = {j.name: j.travel for j in device.place.asset.joints}
    for _ in range(3):
        device.sample(command)
    display.update()
    np.testing.assert_allclose(layer[0], front)
    device.reset()
    display.update()
    np.testing.assert_allclose(layer[0], back)
    assert visuals.scene.part_count == n + 1


def test_native_signal(tmp_path):
    pytest.importorskip("robophysics")
    import roboassets as ra

    import robovision as rv
    from robovision.parts import bind_parts

    original, result = observed_device("level", signal=True)
    model = result.node.place.asset
    assert model.behavior == "signal"
    assert any(j.name == "control" for j in model.joints)
    report = result.save(tmp_path / "ready", validate=True)
    exercise = report["validation"]["control"]
    assert exercise["passive_return"]
    assert exercise["current_a"][0] > 0.09 and exercise["current_a"][1] == pytest.approx(0.0)
    device = rv.Device.load(tmp_path / "ready", source_fps=30)
    assert device.inputs == ["control"]
    # The standalone GGG needs no RoboVision runtime to press, release or switch current.
    model = ra.ggg.loads((tmp_path / "ready/model.ggg").read_bytes())
    world = ra.make_world([ra.Place("unit", model)])
    effort = world.key("unit.control", "effort")
    current = world.key("unit.load", "current")
    assert world.step({effort: 18}, steps=100)[current] > 0
    state = world.step({effort: 0}, steps=100)
    assert state[current] == pytest.approx(0.0) and state[
        world.key("unit.control", "q")
    ] == pytest.approx(0.0)
    del result.plan["objects"]["console"]["responses"]["protocol"]
    with pytest.raises(ValueError, match="logged"):
        bind_parts([original], result.plan)


def test_no_toggle_as_momentary_signal():
    with pytest.raises(ValueError, match="momentary"):
        observed_device("toggle", signal=True)


def test_nonlinear_indicator_and_edge_shadow():
    from robovision.indicators import indicators

    history, start = program()
    levels = history["a"] ** 0.7
    result = fit_response(history, levels, check_start=start)
    assert result["rule"]["exponent"] == 0.7
    np.testing.assert_allclose(Response(**result["rule"]).run(history), levels)
    cap, controls, mask, trials = color_scene("level")
    shadow = np.zeros(mask.shape, bool)
    shadow[41:48, 7:9] = True
    shadow[46:48, 7:16] = True
    cap.colors[:, shadow] = np.rint(32 + levels[:, None, None] * 88).astype(np.uint8)
    result = indicators(cap, controls, mask, tolerance=0.001, protocol=trials)
    assert len(result["outputs"]) == 1
    assert any(r["reason"] == "sparse_output_outline" for r in result["rejected"])

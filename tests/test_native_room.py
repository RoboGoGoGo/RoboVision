"""RoboPhysics integration including glTF poses, reset and contact."""

import json

import numpy as np
import pytest


def scene(tmp_path):
    pytest.importorskip("robophysics")
    pytest.importorskip("numba")
    from robovision.room_learning.native import NativeRoom
    from robovision.room_learning.physics import write_physics
    from robovision.room_learning.rooms import sample

    write_physics(sample(100003), tmp_path)
    spec = json.loads((tmp_path / "physics.json").read_text())
    return NativeRoom(spec), spec


def test_pose_conversion_and_reset(tmp_path):
    room, spec = scene(tmp_path)
    before = room.poses()
    for part in spec["bodies"]:
        if part["role"] == "fixed":
            continue
        position, frame = before[part["name"]]
        np.testing.assert_allclose(position, part["position"], atol=1e-12)
        np.testing.assert_allclose(frame, np.eye(3).flatten(), atol=1e-12)
        body = room.bodies[part["name"]]
        assert body.mass == part["mass_kg"]
        assert body.friction == part["friction"]
        assert len(body.solid.parts) == len(part["boxes"])
    room.step(15)
    assert room.contacts
    room.reset()
    assert room.poses() == before
    assert not room.contacts


def test_viewer_native_commands(tmp_path):
    room, _ = scene(tmp_path)
    from robovision.room_learning.serve import tick

    before = room.poses()
    name = next(iter(before))
    with pytest.raises(ValueError):
        tick(room, {"steps": 1000})
    with pytest.raises(ValueError):
        tick(room, {"steps": 2, "push": [[name, [1, 0, 0]], [name, [0, np.nan, 0]]]})
    np.testing.assert_array_equal(room.bodies[name].velocity, [0, 0, 0])
    poses = tick(room, {"steps": 12, "push": [[name, [0, 2, 0]]]})
    assert poses[name][0][1] > before[name][0][1] + 0.12
    assert tick(room, {"steps": 0, "reset": True}) == before
    dest = np.array(before[name][0]) + [0, 0.3, 0]
    assert tick(room, {"steps": 12, "drag": [name, dest]})[name][0][1] > 0.03


def test_push_transfers_momentum(tmp_path):
    room, _ = scene(tmp_path)
    from robovision.room_learning.probe import trial

    result = trial(room, "sofa-0", "push")
    assert result["pass"]
    # The predicted sofa starts 30 cm from the chair. The standard push
    # stops short of contact. A stronger push should reach the chair.
    assert result["peak_m"] < 0.30
    assert result["neighbor_m"] < 0.001
    room.reset()
    sofa = room.bodies["sofa-0"]
    start = room.poses()
    sofa.apply_impulse([sofa.mass * 2.2, 0, 0])
    room.step(120)
    end = room.poses()
    assert end["chair-1"][0][0] - start["chair-1"][0][0] > 0.05
    np.testing.assert_allclose(start["table-2"][0], end["table-2"][0], atol=0.001)


def test_layout_restart_preserves_mesh_origin_and_clears_motion(tmp_path):
    room, _ = scene(tmp_path)
    from robovision.room_learning.serve import tick

    initial = room.poses()
    name = next(iter(initial))
    edited = room.poses()
    edited[name][0][1] += 0.2
    edited[name][1] = [0, 0, -1, 0, 1, 0, 1, 0, 0]
    tick(room, {"steps": 5, "push": [[name, [1, 1, 0]]]})
    paused = tick(room, {"steps": 0, "poses": edited})
    for key, (p, m) in paused.items():
        np.testing.assert_allclose(p, edited[key][0], atol=1e-12)
        np.testing.assert_allclose(m, edited[key][1], atol=1e-12)
        assert not room.bodies[key].velocity.any()
        assert not room.bodies[key].angular_momentum.any()
    assert not room.contacts
    # A rejected pose must never partially replace a running scene.
    invalid = room.poses()
    invalid[name][0][1] += 1
    invalid[next(reversed(invalid))][1] = [1, 0, 0, 0, 1, 0, 0, 0, -1]
    for poses in [invalid, {}, None, {**paused, "unknown": paused[name]}]:
        with pytest.raises(ValueError):
            tick(room, {"steps": 0, "poses": poses})
        assert room.poses() == paused
    room.reset()
    assert room.poses() == initial


def test_mode_sessions_and_local_export(tmp_path):
    _, spec = scene(tmp_path)
    from robovision.room_learning.serve import Sessions
    from robovision.room_learning.worker import load_export

    folder = tmp_path / "dining"
    folder.mkdir()
    (folder / "physics.json").write_text(json.dumps(spec))
    sessions = Sessions(lambda key: load_export(tmp_path, key))
    a = {"session": "a" * 36, "steps": 0}
    b = {"session": "b" * 36, "steps": 0}
    assert sessions.run("dining", a) is None
    initial = {
        body["name"]: [body["position"], np.eye(3).flatten().tolist()]
        for body in spec["bodies"]
        if body["role"] == "dynamic"
    }
    name = next(iter(initial))
    first = sessions.run("dining", dict(a, poses=initial))
    initial[name][0][1] += 0.25
    second = sessions.run("dining", dict(b, poses=initial))
    assert second[name][0][1] == pytest.approx(first[name][0][1] + 0.25)
    assert sessions.run("dining", a) == first
    assert sessions.run("dining", b) == second
    assert sessions.run("attic", a) is None
    with pytest.raises(ValueError):
        sessions.run("../other", dict(a, poses=initial))

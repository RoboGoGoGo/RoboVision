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

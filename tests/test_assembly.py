"""Single-image assembly needs no detector, fitted room mesh or source photograph."""

import json
from pathlib import Path

import numpy as np
import pytest

tm = pytest.importorskip("trimesh")
from robovision.assembly import assemble  # noqa: E402


@pytest.fixture(scope="module")
def attic():
    path = Path(__file__).resolve().parents[1] / "examples" / "attic.json"
    return assemble(json.loads(path.read_text()))


def test_parts_and_supports(attic, tmp_path):
    scene, spec = attic
    scene.export(tmp_path / "room.glb")
    loaded = tm.load_scene(tmp_path / "room.glb", process=False)
    assert len(loaded.geometry) == len(spec["bodies"]) == 77
    bounds = {}
    for part in spec["bodies"]:
        name = part["name"]
        pose, geometry = loaded.graph[name]
        np.testing.assert_allclose(pose[:3, 3], part["position"], atol=1e-6)
        np.testing.assert_allclose(pose[:3, :3], part["rotation"], atol=1e-6)
        bounds[name] = loaded.geometry[geometry].copy().apply_transform(pose).bounds
    for top, bottom in [
        ("television", "media_console"),
        ("cup", "tablecloth"),
        ("book_row_01", "cabinet_left"),
        ("near_chair", "floor"),
    ]:
        assert bounds[top][0, 1] == pytest.approx(bounds[bottom][1, 1], abs=1e-5)
    assert bounds["television"][1, 1] == pytest.approx(1.27, abs=1e-4)
    dynamic = {b["name"] for b in spec["bodies"] if b["role"] == "dynamic"}
    assert len(dynamic) == 58
    assert {
        "television",
        "media_console",
        "cabinet_left",
        "cabinet_right",
        "dining_table",
        "side_table",
        "archive",
        "album",
        "place_mat",
    } <= dynamic
    assert len([name for name in dynamic if name.startswith("book")]) == 39
    assert {b["name"] for b in spec["bodies"] if b.get("attached_to") == "dining_table"} == {
        "tablecloth",
        "cloth_end",
    }


def test_attic_contacts_and_rotation(attic):
    pytest.importorskip("robophysics")
    pytest.importorskip("numba")
    from robovision.room_learning.native import NativeRoom
    from robovision.room_learning.serve import tick

    _, spec = attic
    room = NativeRoom(spec)
    before = room.poses()
    for item in spec["bodies"]:
        if item["name"] in before:
            pos, rot = before[item["name"]]
            np.testing.assert_allclose(pos, item["position"], atol=1e-7)
            np.testing.assert_allclose(np.reshape(rot, (3, 3)), item["rotation"], atol=1e-7)
    room.step(30)
    for name, (p, _) in room.poses().items():
        np.testing.assert_allclose(before[name][0], p, atol=0.002)
    moved = tick(room, {"steps": 12, "push": [["near_chair", [0, 2.1, 0]]]})
    assert moved["near_chair"][0][1] > before["near_chair"][0][1] + 0.1
    room.reset()
    assert room.poses() == before


def test_invalid_layout():
    item = {
        "id": "tile",
        "panel": "paint",
        "color": "aaaaaa",
        "size": [1, 1, 0.1],
        "center": [0, 0, 0],
    }
    plan = {
        "schema": "robovision/assembly/1",
        "title": "Test",
        "camera": {
            "pixels": [120, 90],
            "eye": [0, 0, 1],
            "focal_px": 85,
            "heading_deg": 0,
            "pitch_deg": 0,
        },
    }
    with pytest.raises(ValueError, match="duplicate"):
        assemble(dict(plan, objects=[item, item]))
    with pytest.raises(ValueError, match="support"):
        assemble(dict(plan, objects=[dict(item, on="missing")]))
    with pytest.raises(ValueError, match="repeated"):
        assemble(dict(plan, objects=[dict(item, repeat={"count": 2, "delta": [0, 1]})]))


def test_relative_plan_with_default_camera():
    scene, spec = assemble(
        {
            "objects": {
                "seat": {"type": "spindle chair", "count": 4, "around": "table", "gap": 0.15},
                "table": {"asset": "dining_table", "xy": [0, 0], "yaw": 17},
            }
        }
    )
    assert len(scene.geometry) == 5
    assert spec["camera"]["eye"][2] > 0
    assert sum(item["role"] == "dynamic" for item in spec["bodies"]) == 4


def test_carry_plate_from_floor_to_dining_table(attic):
    pytest.importorskip("robophysics")
    pytest.importorskip("numba")
    from robovision.room_learning.native import NativeRoom
    from robovision.room_learning.serve import tick

    room = NativeRoom(attic[1])
    poses = room.poses()
    x, y, z = poses["plate"][0]
    poses["plate"][0] = [0.49, 0.014, -1.97]
    tick(room, {"steps": 0, "poses": poses})
    room.step(12)
    # The path from the floor crosses the back of a dining chair.
    for target in [[0.49, 1.067, -1.97], [x, 1.067, z], [x, y + 0.008, z]]:
        for _ in range(20):
            frame = tick(room, {"steps": 12, "carry": True, "drag": ["plate", target]})
            if np.linalg.norm(np.subtract(frame["plate"][0], target)) < 0.006:
                break
        np.testing.assert_allclose(frame["plate"][0], target, atol=0.006)
    room.step(120)
    np.testing.assert_allclose(room.poses()["plate"][0], [x, y, z], atol=0.002)
    for chair in ("near_chair", "far_chair"):
        np.testing.assert_allclose(room.poses()[chair][0], poses[chair][0], atol=0.002)


def test_wake_sleeping_furniture_and_its_load(attic):
    pytest.importorskip("robophysics")
    pytest.importorskip("numba")
    from robovision.room_learning.native import NativeRoom
    from robovision.room_learning.serve import tick

    room = NativeRoom(attic[1])
    room.step(100)
    assert not room._active
    still = room.poses()
    # A pushed support must wake its load while the other furniture stays asleep.
    moved = tick(room, {"steps": 12, "push": [["dining_table", [0, 1.6, 0]]]})
    for name in ("plate", "dining_table"):
        assert moved[name][0][1] > still[name][0][1] + 0.08
    assert moved["books_01"] == still["books_01"]
    assert moved["television"] == still["television"]
    # Pick up the screen separately, without moving the console.
    target = np.add(still["television"][0], [0, 0.1, 0])
    room.step(24, ("television", target), carry=True)
    assert room.poses()["television"][0][1] > still["television"][0][1] + 0.06
    np.testing.assert_allclose(
        room.poses()["media_console"][0], still["media_console"][0], atol=0.002
    )


@pytest.mark.parametrize("x", [-0.12, 0.0, 0.12])
def test_grip_on_floor_plate_tracks_local_point_and_generates_torque(attic, x):
    pytest.importorskip("robophysics")
    pytest.importorskip("numba")
    from robovision.room_learning.native import NativeRoom
    from robovision.room_learning.serve import tick

    room = NativeRoom(attic[1])
    poses = room.poses()
    poses["plate"][0] = [0.49, 0.014, -1.97]
    room.reset(poses)
    room.step(60)
    before = room.poses()
    anchor = [x, 0.014, 0]
    target = np.add(before["plate"][0], anchor) + [0, 0.3, 0]
    for _ in range(10):
        frame = tick(room, {"steps": 12, "drag": ["plate", target], "anchor": anchor})
    position, rotation = frame["plate"]
    matrix = np.reshape(rotation, (3, 3))
    assert position[1] > 0.16
    np.testing.assert_allclose(position + matrix @ anchor, target, atol=0.01)
    if x:
        assert matrix[1, 0] * np.sign(x) > 0.7
    else:
        np.testing.assert_allclose(matrix, np.eye(3), atol=0.001)
    room.step(90)
    assert room.poses()["plate"][0][1] < 0.15


def test_grab_point_validation_precedes_layout_changes(attic):
    pytest.importorskip("robophysics")
    from robovision.room_learning.native import NativeRoom
    from robovision.room_learning.serve import tick

    room = NativeRoom(attic[1])
    initial = room.poses()
    edited = room.poses()
    edited["plate"][0][1] += 0.2
    command = {"steps": 1, "poses": edited}
    with pytest.raises(ValueError):
        tick(room, dict(command, anchor=[0, 0, 0]))
    for anchor in ([0, 0], [0, np.nan, 0], [0, 1, 0]):
        with pytest.raises(ValueError):
            tick(room, dict(command, drag=["plate", [1, 1, 1]], anchor=anchor))
    assert initial == room.poses()


def test_shake_wakes_sleeping_attic_then_settles(attic):
    pytest.importorskip("robophysics")
    pytest.importorskip("numba")
    from robovision.room_learning.native import GROUND_ACCELERATION, NativeRoom

    room = NativeRoom(attic[1])
    original = room.poses()
    room.step(70)
    assert not room._active
    room.step(80, shake=0)
    assert len(room._active) == len(room.bodies)
    airborne = room.poses()
    for name in ("dining_table", "book_row_01", "television", "plate"):
        delta = np.subtract(airborne[name][0], original[name][0])
        assert delta[1] > 0.08
        np.testing.assert_allclose(delta[[0, 2]], 0, atol=0.003)
    room.step(len(GROUND_ACCELERATION) - 80, shake=80)
    room.step(600)
    assert not room._active
    landed = room.poses()
    for name in ("dining_table", "book_row_01", "television", "plate"):
        np.testing.assert_allclose(landed[name][0], original[name][0], atol=0.005)
    room.reset()
    assert room.poses() == original


def test_scatter_leaves_a_mess_inside_the_room(attic):
    pytest.importorskip("robophysics")
    pytest.importorskip("numba")
    from robovision.room_learning.native import NativeRoom
    from robovision.room_learning.serve import tick

    room = NativeRoom(attic[1])
    original = room.poses()
    for bad in (
        {"scatter": 1},
        {"scatter": True, "shake": 0},
        {"scatter": -1, "shake": 0},
        {"scatter": 1, "shake": 3},
    ):
        with pytest.raises(ValueError, match="scatter"):
            tick(room, {"steps": 5, **bad})
    assert room.poses() == original
    result = tick(room, {"steps": 5, "shake": 0, "scatter": 42})
    while result["next"] is not None:
        result = tick(room, {"steps": 5, "shake": result["next"]})
    room.step(480)
    landed = room.poses()
    assert not room._active
    assert all(p[1] >= 0 for p, _ in landed.values())
    assert sum(name.startswith("book") and p[1] < 0.8 for name, (p, _) in landed.items()) >= 15
    assert (
        sum(
            np.linalg.norm(np.subtract(p, original[name][0])) > 0.5
            for name, (p, _) in landed.items()
        )
        >= 20
    )
    assert any(landed[name][0][1] < 0.6 for name in ("plate", "cup", "papers", "folio"))
    room.reset()
    assert room.poses() == original
    room.scatter(42, held="plate")
    assert not room.bodies["plate"].velocity.any()
    first = room.bodies["cup"].velocity.copy()
    room.reset()
    room.scatter(111)
    assert not np.allclose(room.bodies["cup"].velocity, first)

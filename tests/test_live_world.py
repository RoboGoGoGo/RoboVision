"""Fixed-camera association and anchor composition, without a neural runtime."""

import numpy as np
import pytest
from PIL import Image

from robovision import Camera, Instance, Node, Scene
from robovision.capture import _proxy
from robovision.live_world import FixedCameraWorld
from robovision.spatial import box

CAMERA = Camera((160, 160, 80, 60), (0, -1, 0), 1.5)
FRAME = Image.linear_gradient("L").resize((160, 120)).convert("RGB")


def observe(world, rows):
    objects, nodes = [], []
    for i, (label, column, base, host, score, yaw, height) in enumerate(rows):
        support = label == "countertop"
        size = (0.6, 0.5, height) if support else (0.05, 0.05, height)
        mask = np.zeros((120, 160), bool)
        mask[40:70, column : column + 15] = True
        item = Instance(label, score, mask)
        objects.append(item)
        record = _proxy(size, (100, 150, 200), support)
        nodes.append(
            Node.aligned(
                f"object_{i:03d}",
                label,
                record,
                base,
                yaw,
                role="support" if support else "object",
                evidence={
                    "score": score,
                    "mask_xyxy": item.box,
                    "support": f"object_{host:03d}" if host is not None else "ground",
                },
            )
        )
    scene, ids = world.update(FRAME, objects, Scene(CAMERA, tuple(nodes)))
    return [ids[n.name] for n in nodes], {n.name: n for n in scene.nodes}


def counter(x=0, height=1, yaw=0):
    return ("countertop", 10, (x, 2, 0), None, 0.8, yaw, height)


def cup(column, x, host=0, z=1, score=0.7, height=0.1):
    return ("cup", column, (x, 2, z), host, score, 0, height)


def test_reordering_and_occlusion_do_not_rename_or_duplicate_cups():
    world = FixedCameraWorld()
    (table, left, right), _ = observe(world, [counter(), cup(45, -0.15), cup(100, 0.15)])
    ids, nodes = observe(world, [cup(100, 0.15, 1), counter()])
    assert ids == [right, table]
    assert world.tracks[left].missed == 1 and left in nodes
    ids, _ = observe(world, [cup(100, 0.15, 2), cup(45, -0.15, 2), counter()])
    assert ids == [right, left, table]
    assert world.tracks[left].hits == 2 and world.tracks[left].parent == table
    for _ in range(4):
        _, nodes = observe(world, [counter()])
    assert set(nodes) == {table}
    assert observe(world, [counter(), cup(45, -0.15)])[0][1] != left


def test_pose_fusion_is_parent_relative_and_keeps_contact_on_model_upgrade():
    world = FixedCameraWorld()
    (table, obj), first = observe(world, [counter(yaw=np.pi / 2), cup(60, 0.1)])
    assert world.tracks[obj].local == pytest.approx([0, -0.1, 1])
    _, updated = observe(
        world, [counter(0.08, 1.04, np.pi / 2), cup(60, 0.2, z=1.04, score=0.9, height=0.12)]
    )
    assert first[table].translation == updated[table].translation
    assert 0.1 < box(updated[obj].place).center[0] < 0.12
    assert box(updated[obj].place).bottom == pytest.approx(box(updated[table].place).top)
    assert first[obj].record != updated[obj].record
    _, last = observe(world, [counter(yaw=np.pi / 2), cup(60, 0.1)])
    assert last[obj].record == updated[obj].record
    assert world.tracks[obj].confidence > 0.7


def test_reparent_requires_repeated_evidence_and_never_dangles():
    world = FixedCameraWorld()
    (table, obj), _ = observe(world, [counter(), cup(45, 0.15)])
    for expected in (table, "ground"):
        ids, nodes = observe(world, [counter(), cup(45, 0.15, None, 0)])
        assert ids[1] == obj
        assert nodes[obj].evidence["support"] == expected
    assert box(nodes[obj].place).bottom == pytest.approx(0)


def test_unrelated_view_does_not_replace_fixed_camera():
    world = FixedCameraWorld()
    observe(world, [counter()])
    assert world.compatible(FRAME)
    assert not world.compatible(FRAME.resize((200, 120)))
    flipped = FRAME.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    with pytest.raises(ValueError, match="moved"):
        world.update(flipped, [], None)
    assert world.sequence == 1 and world.camera == CAMERA


def test_inferred_bases_match_by_position_without_a_detector_mask():
    world = FixedCameraWorld()
    record = _proxy((0.6, 0.6, 0.85), (134, 132, 127), True)

    def scene(order):
        return Scene(
            CAMERA,
            tuple(
                Node.aligned(
                    f"base_{i}",
                    "undercounter unit",
                    record,
                    (x, 2, 0),
                    role="support",
                    evidence={"geometry": "inferred", "support": "ground"},
                )
                for i, x in enumerate(order)
            ),
            {"worktop_scale": 0.87, "room_yaw_rad": 0.4},
        )

    _, first = world.update(FRAME, [], scene([-0.55, 0.55]))
    _, second = world.update(FRAME, [], scene([0.56, -0.54]))
    assert first["base_0"] == second["base_1"]
    assert first["base_1"] == second["base_0"]
    assert world.room_yaw == 0.4 and world.depth_scale == 0.87

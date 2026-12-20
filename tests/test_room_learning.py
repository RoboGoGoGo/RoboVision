"""One input image in, separate learned solids out."""

import numpy as np
import pytest

from robovision.room_learning.rooms import CELL, export, sample


def test_generated_targets_are_disjoint_and_reproducible():
    for seed in range(12):
        room = sample(seed)
        np.testing.assert_array_equal(room.volume(), sample(seed).volume())
        assert (room.volume() > 0).sum() == room.solids.sum()


def test_editable_metric_scene(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    room = sample(19)
    export(room, tmp_path / "room.glb", tmp_path / "assets")
    scene = trimesh.load_scene(tmp_path / "room.glb")
    assets = list((tmp_path / "assets").glob("*.glb"))
    assert len(assets) == len(room.kinds)
    assert len(scene.geometry) == len(assets) + 3
    for path in assets:
        i = int(path.stem.split("-")[-1])
        solid = trimesh.load_mesh(path)
        assert solid.volume == pytest.approx(room.solids[i].sum() * CELL**3)
        pose, _ = scene.graph[path.stem]
        x, y = room.positions[i]
        np.testing.assert_allclose(pose[:3, 3], [(x + 9) * CELL, 0, -(y + 9) * CELL], atol=1e-6)


def test_hidden_volume_excludes_observed_hits():
    pytest.importorskip("numba")
    pytest.importorskip("torch")
    from robovision.room_learning.camera import render
    from robovision.room_learning.evaluate import compare

    room = sample(17)
    _, visible, _ = render(room)
    assert 0 < visible.sum() < room.solids.sum()
    counts, keys = compare(room, room)
    assert counts[keys.index("hidden"), 0] == room.solids.sum() - visible.sum()
    np.testing.assert_array_equal(counts[:, 0], counts[:, 1])


def test_training_and_single_image_prediction():
    pytest.importorskip("numba")
    torch = pytest.importorskip("torch")
    from robovision.room_learning.model import RoomModel
    from robovision.room_learning.train import dataset

    data = dataset(0, 2, "cpu")
    model = RoomModel()
    loss = model.loss(*data)
    loss.backward()
    assert torch.isfinite(loss)
    for layer in (model.image[0][0], model.shape[-1], model.presence):
        assert layer.weight.grad.abs().sum() > 0
    model.eval()
    # Missing detections must produce an empty room, without any fallback assets.
    result = model.predict(data[0][:1], threshold=1.0)
    assert len(result) == 1 and not result[0].volume().any()


def test_compound_colliders_cover_exactly_the_segment():
    pytest.importorskip("numba")
    from robovision.room_learning.physics import partition

    for solid in sample(11).solids:
        cover = np.zeros(solid.shape, dtype=int)
        for start, end in partition(solid):
            cover[tuple(slice(a, b) for a, b in zip(start, end, strict=True))] += 1
        np.testing.assert_array_equal(cover, solid)


def test_instance_mask_and_physics(tmp_path):
    import json

    pytest.importorskip("numba")
    from PIL import Image

    from robovision.room_learning.camera import render
    from robovision.room_learning.physics import write_physics

    room = sample(100003)
    write_physics(room, tmp_path)
    spec = json.loads((tmp_path / "physics.json").read_text())
    ids = np.asarray(Image.open(tmp_path / "instances.png"))
    np.testing.assert_array_equal(ids > 0, render(room)[2] > 0)
    parts = [part for part in spec["bodies"] if part["role"] == "dynamic"]
    assert len(parts) == len(room.solids)
    for part in parts:
        i = part["instance"] - 1
        assert sum(np.prod(b["size"]) for b in part["boxes"]) == pytest.approx(
            room.solids[i].sum() * CELL**3
        )
        assert part["support"] == "floor"


def test_mujoco_free_bodies(tmp_path):
    pytest.importorskip("numba")
    mujoco = pytest.importorskip("mujoco")
    from robovision.room_learning.physics import MASS, settle, write_physics
    from robovision.room_learning.rooms import KINDS

    room = sample(100003)
    write_physics(room, tmp_path)
    path = tmp_path / "room.xml"
    model = mujoco.MjModel.from_xml_path(str(path))
    assert model.nv == 6 * len(room.kinds)
    for i, k in enumerate(room.kinds):
        assert model.body(f"{KINDS[k]}-{i}").mass[0] == pytest.approx(MASS[KINDS[k]])
    assert max(settle(path).values()) < 0.01


def test_separation_preserves_geometry_and_original_pose(tmp_path):
    import json

    pytest.importorskip("numba")
    from robovision.room_learning.physics import separate, write_physics
    from robovision.room_learning.rooms import SHAPE, Room

    solids = np.zeros((2, *SHAPE), bool)
    solids[:, 7:11, 7:11, :6] = True
    raw = Room(solids, np.array([1, 2]), np.array([0, 1]), np.array([[6, 6], [9, 6]]))
    placed = separate(raw)
    assert np.count_nonzero(placed.volume()) == solids.sum()
    assert np.abs(placed.positions - raw.positions).sum() == 1
    np.testing.assert_array_equal(raw.positions, [[6, 6], [9, 6]])
    write_physics(placed, tmp_path, raw)
    spec = json.loads((tmp_path / "physics.json").read_text())
    assert spec["extra_occupied_cells"] == 0
    assert sum(p["position"] != p["predicted_position"] for p in spec["bodies"][3:]) == 1
    # A duplicate too deep to separate within the limit must remain visible in counts.
    raw.positions[1] = raw.positions[0]
    unresolved = separate(raw)
    write_physics(unresolved, tmp_path, raw)
    assert json.loads((tmp_path / "physics.json").read_text())["extra_occupied_cells"] > 0

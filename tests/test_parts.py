import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import roboassets as ra

import robovision as rv
from robovision.__main__ import main
from robovision.recording import Writer, entities_for


@pytest.fixture
def case():
    box = ra.Part("case", (0, 0, 0.2), (0.4, 0.15, 0.4), ra.Finish((34, 65, 78)), "body", mass=3)
    record = ra.ggg.dumps(ra.Asset("unit", (box,)), inline=True)
    node = rv.Node("case", "cabinet", record, (0.5, 0.6, 0.1), yaw=0.43)
    scene = rv.Scene(rv.Camera((400, 400, 200, 200), (0, -1, 0), 1), (node,))
    q = np.linspace(0, 1.35, 16)
    door = {
        "bounds_m": [[-0.2, -0.075, 0], [0.2, -0.055, 0.2]],
        "mass_kg": 0.4,
        "trace_m": np.column_stack(
            [-0.2 + 0.36 * np.cos(q), -0.075 - 0.36 * np.sin(q), q * 0 + 0.1]
        ).tolist(),
    }
    slide = {
        "bounds_m": [[-0.2, -0.075, 0.2], [0.2, 0.045, 0.4]],
        "mass_kg": 0.7,
        "trace_m": [[0, y, 0.3] for y in np.linspace(-0.075, -0.16, 10)],
    }
    spec = {
        "asset_sha256": sha256(record).hexdigest(),
        "joints": {"door": door, "tray": slide},
        "voids_m": [[[-0.18, -0.055, 0.02], [0.18, 0.04, 0.18]]],
    }
    return scene, {"schema": "robovision/parts/1", "objects": {"case": spec}}


def test_part_links(case):
    scene, plan = case
    n = rv.functionalize(scene, plan).nodes[0]
    assert n.yaw == 0.43 and n.translation == (0.5, 0.6, 0.1)
    assert scene.nodes[0].place.asset.movable
    a = n.place.asset
    assert not a.movable
    assert [s.actions for s in a.sites] == [("grasp", "rotate"), ("grasp", "pull", "push")]
    assert [j.travel for j in a.joints] == pytest.approx([1.35, 0.085])
    assert sum(p.mass for p in a.parts) == pytest.approx(1.1)
    assert sum(np.prod(p.size) for p in a.parts) == pytest.approx(
        0.4 * 0.15 * 0.4 - 0.36 * 0.095 * 0.16
    )
    assert n.evidence["functional"]["motion"]["tray"]["rms_m"] < 1e-9
    pytest.importorskip("robophysics")
    for j in a.joints:
        assert rv.exercise(a, j.name)["opened"] == pytest.approx(j.travel)


def test_recording_exports(case, tmp_path):
    scene, plan = case
    take = tmp_path / "take"
    scene.save(take)
    w = Writer(take, "photo")
    w.frame(0, np.zeros((400, 400, 3), np.uint8))
    w.finish(entities=entities_for(scene, []))
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    for command in ["asset", "scenario"]:
        main([command, str(take), "--parts", str(path), "-o", str(tmp_path / command)])
    room = rv.Scenario.load(tmp_path / "scenario")
    assert {g["component"] for g in room.goals} == {"case.door", "case.tray"}
    with ra.ObservationLibrary(tmp_path / "asset") as library:
        item = next(iter(library))
        assert item.record() == room.scene.nodes[0].record
        assert item.data["evidence"]["functional"]["mass_source"] == "supplied"
    assert rv.Recording.load(take).scene().nodes[0].place.asset.movable


def test_scanned_box(case, tmp_path):
    pytest.importorskip("trimesh")
    pytest.importorskip("skimage")
    _, plan = case
    scan = rv.from_manifest(Path(__file__).parents[1] / "examples/images/fixture/fixed.json")
    scan.save(tmp_path / "scan")
    node = rv.Node.from_scan(tmp_path / "scan")
    spec = plan["objects"].pop("case")
    spec["asset_sha256"] = sha256(node.record).hexdigest()
    plan["objects"]["object"] = spec
    rv.export_assets(tmp_path / "scan", tmp_path / "out", parts=plan)
    with ra.ObservationLibrary(tmp_path / "out") as library:
        item = next(iter(library))
        assert len(ra.ggg.loads(item.record()).joints) == 2
        assert item.visual() is None
        assert (
            item.data["evidence"]["functional"]["source_glb_sha256"]
            == sha256(node.visual).hexdigest()
        )


@pytest.mark.parametrize(
    "issue",
    ["checksum", "Blocked", "misses moving", "overlap", "net motion", "mass", "Unknown object"],
)
def test_invalid_parts(case, issue):
    scene, plan = case
    spec = plan["objects"]["case"]
    joints = spec["joints"]
    if issue == "checksum":
        spec["asset_sha256"] = "0" * 64
    if issue == "Blocked":
        for point in joints["door"]["trace_m"]:
            point[1] = -0.15 - point[1]
    if issue == "misses moving":
        for point in joints["tray"]["trace_m"]:
            point[0] = 1
    if issue == "overlap":
        joints["tray"]["bounds_m"][0][2] = 0.15
    if issue == "net motion":
        joints["tray"]["trace_m"] = [[0, 0, 0]] * 6
    if issue == "mass":
        joints["door"]["mass_kg"] = 0
    if issue == "Unknown object":
        plan["objects"] = {"wrong": spec}
    with pytest.raises(ValueError, match=issue):
        rv.functionalize(scene, plan)

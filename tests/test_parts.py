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


def appliance(name, turns=0, scale=1):
    asset = ra.reference(name)
    size = np.ptp(ra.Place("source", asset, yaw=turns * np.pi / 2).bounds, axis=0) * scale
    part = ra.Part(
        "proxy", (0, 0, size[2] / 2), tuple(size), ra.Finish((48, 57, 100)), "body", mass=5
    )
    record = ra.ggg.dumps(ra.Asset("source", (part,)), inline=True)
    node = rv.Node("unit", name, record, (0.7, 0.6, 0.2), yaw=0.54)
    scene = rv.Scene(rv.Camera((400, 400, 200, 200), (0, -1, 0), 1), (node,))
    spec = {"asset_sha256": sha256(record).hexdigest(), "reference": name, "quarter_turns": turns}
    return scene, {"schema": "robovision/parts/1", "objects": {"unit": spec}}


@pytest.mark.parametrize("name", ["microwave", "cooling_fan"])
def test_working_controls(name):
    pytest.importorskip("robophysics")
    scene, plan = appliance(name, 1, 1.05)
    converted = rv.functionalize(scene, plan)
    n = converted.nodes[0]
    np.testing.assert_allclose(n.place.bounds, scene.places[0].bounds, atol=1e-8)
    assert n.evidence["functional"]["unobserved_joints"] == [j.name for j in n.place.asset.joints]
    unit = ra.Device(n.place.asset)
    if name == "microwave":
        unit.press("1")
        assert unit.press("GO")["load.current"] > 0
        assert unit.step({"door": 4}, steps=100)["load.current"] == 0 and not unit.running
    else:
        unit.press("power")
        flow = unit.step(steps=180)["air.flow"]
        assert flow > 0
        assert unit.switch(False)["air.flow"] < flow


def test_strokes_in_scan_coordinates():
    scene, plan = appliance("microwave", 1)
    n = rv.functionalize(scene, plan).nodes[0]
    spec = plan["objects"]["unit"]
    frame = np.linalg.inv(scene.places[0].root) @ n.place.root
    j = n.place.asset.joints[0]
    points = np.array(
        [(frame @ j.transform(q) @ np.r_[j.handle, 1])[:3] for q in np.linspace(0, j.travel, 18)]
    )
    spec["strokes"] = {"door": {"trace_m": points.tolist()}}
    report = rv.functionalize(scene, plan).nodes[0].evidence["functional"]
    assert "door" not in report["unobserved_joints"]
    assert report["motion"]["door"]["max_path_disagreement_m"] < 1e-8
    spec["strokes"]["door"]["trace_m"] = (points + 0.03).tolist()
    with pytest.raises(ValueError, match="Starting handle"):
        rv.functionalize(scene, plan)
    spec["strokes"]["door"]["trace_m"] = points[:12].tolist()
    with pytest.raises(ValueError, match="full stroke"):
        rv.functionalize(scene, plan)


def test_no_silent_replacement():
    scene, plan = appliance("microwave")
    spec = plan["objects"]["unit"]
    for name in ["cooling_fan", "mug", "missing"]:
        spec["reference"] = name
        with pytest.raises(ValueError, match="reference|Reference"):
            rv.functionalize(scene, plan)


def test_video_to_plan(case, tmp_path):
    cv = pytest.importorskip("cv2")
    scene, _ = case
    take = tmp_path / "take"
    scene.save(take)
    w = Writer(take, "photo")
    w.frame(0, np.zeros((400, 400, 3), np.uint8))
    w.finish(entities=entities_for(scene, []))
    video = tmp_path / "clip.avi"
    writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"MJPG"), 15, (220, 180))
    if not writer.isOpened():
        pytest.skip("Need MJPEG support")
    tile = np.random.default_rng(22).integers(80, 255, (60, 60, 3), dtype=np.uint8)
    for i in range(16):
        frame = np.zeros((180, 220, 3), np.uint8)
        frame[20 + i * 4 : 80 + i * 4, 80:140] = tile
        writer.write(frame)
    writer.release()
    doc = {
        "video": video.name,
        "roi_xywh": [98, 38, 24, 24],
        "plane": {
            "pixels": [[110, 50], [210, 50], [110, 150]],
            "xyz_m": [[0, -0.07, 0.3], [0.2, -0.07, 0.3], [0, -0.27, 0.3]],
        },
    }
    stroke = tmp_path / "clip.json"
    stroke.write_text(json.dumps(doc))
    path = tmp_path / "plan.json"
    main(
        [
            "parts",
            str(take),
            "--select",
            "case",
            "--stroke",
            str(stroke),
            "--link",
            "upper",
            "--bounds-m",
            "-.2",
            "-.075",
            ".2",
            ".2",
            ".045",
            ".4",
            "--mass-kg",
            ".6",
            "-o",
            str(path),
        ]
    )
    assert video.name not in path.read_text()
    out = tmp_path / "result.ggg"
    main(["asset", str(take), "--parts", str(path), "-o", str(out)])
    (joint,) = ra.ggg.loads(out.read_bytes()).joints
    assert joint.travel == pytest.approx(0.12, abs=0.002)
    assert joint.name == "upper"


def test_obstructed_goal_across_rotated_frames(case, tmp_path):
    scene, plan = case
    # A small post intersects the middle of the arc. Both endpoints clear it.
    center = (scene.places[0].root @ np.array([0.08, -0.24, 0.1, 1]))[:3]
    post = ra.Asset(
        "post", (ra.Part("post", (0, 0, 0), (0.025, 0.025, 0.08), ra.Finish((32, 43, 12))),)
    )
    obstacle = rv.Node("post", "post", ra.ggg.dumps(post, inline=True), tuple(center), yaw=-0.76)
    room = rv.Scene(scene.camera, (*scene.nodes, obstacle))
    take = tmp_path / "take"
    room.save(take)
    w = Writer(take, "photo")
    w.frame(0, np.zeros((400, 400, 3), np.uint8))
    w.finish(entities=entities_for(room, []))
    result = rv.export_scenario(take, tmp_path / "room", parts=plan)
    (issue,) = [i for i in result["validation"]["issues"] if i["kind"] == "blocked_joint"]
    assert (issue["object"], issue["joint"], issue["other"]) == ("case", "door", "post")
    assert 0.2 < issue["q"] < 0.8
    exported = rv.Scenario.load(tmp_path / "room")
    assert [g["component"] for g in exported.goals] == ["case.tray"]
    assert len(exported.places[0].asset.joints) == 2

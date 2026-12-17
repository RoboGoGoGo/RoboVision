import json

import numpy as np
import pytest
import roboassets as ra

import robovision as rv
from robovision.__main__ import main
from robovision.recording import Writer


def fixture(root, positions, asset=None):
    root.mkdir()
    asset = asset or ra.storage(drawers=1)
    j = asset.joints[0]
    (root / "mechanism.ggg").write_bytes(ra.ggg.dumps(asset, inline=True))
    (root / "motion.json").write_text(
        json.dumps({"link": j.name, "alignment": {"origin_m": [1, 0, 0]}})
    )
    writer = Writer(root, "mechanism")
    for i, v in enumerate(positions):
        row = writer.frame(i * 2, np.zeros((20, 30, 3), np.uint8))
        if v is not None:
            row["objects"]["fixture"] = {
                "joint": j.name,
                "q": v * j.travel,
                "unit": "rad" if j.pivot else "m",
            }
    writer.finish(entities={"fixture": {"label": asset.name}}, fps=20.0)
    return j


def test_part_graph_and_timed_actions(tmp_path):
    source = tmp_path / "source"
    j = fixture(source, [0, 0.02, 0.4, 0.9, 1, 0.5, 0])
    main(["graph", str(source), "-o", str(tmp_path / "graph")])
    graph = rv.SceneGraph.load(tmp_path / "graph", source)
    assert [(e["event"], e["start_frame"], e["end_frame"]) for e in graph.data["events"]] == [
        ("open", 2, 6),
        ("close", 8, 12),
    ]
    assert graph.at(6)["time_s"] == pytest.approx(0.3)
    with pytest.raises(KeyError):
        graph.at(5)
    key = "fixture.part.drawer_0_pull"
    np.testing.assert_allclose(graph.position(key, 8) - graph.position(key, 0), [0, -j.travel, 0])
    assert all(
        e["subject"] in graph.data["nodes"] and e["object"] in graph.data["nodes"]
        for e in graph.data["edges"]
    )
    fixture(tmp_path / "other", [0, None, 1])
    with pytest.raises(ValueError, match="do not match"):
        rv.SceneGraph.load(tmp_path / "graph", tmp_path / "other")
    assert rv.build_graph(tmp_path / "other").data["events"] == []


def test_button_motion(tmp_path):
    fixture(tmp_path / "switch", [0, 0.5, 1, 0], ra.reference("cooling_fan"))
    graph = rv.build_graph(tmp_path / "switch")
    assert [e["event"] for e in graph.data["events"]] == ["press", "release_button"]
    assert "press" in graph.data["nodes"]["fixture.site.control"]["actions"]


def test_three_exports_share_graph(tmp_path):
    source = tmp_path / "drawer"
    fixture(source, [0, 0.4, 1])
    graph = tmp_path / "graph"
    rv.build_graph(source).save(graph)
    for cmd in ("asset", "scenario", "demonstration"):
        extra = ["--instruction", "Open it"] if cmd == "demonstration" else []
        main([cmd, str(source), "--graph", str(graph), "-o", str(tmp_path / cmd), *extra])
    scenario = rv.Scenario.load(tmp_path / "scenario")
    episode = rv.Episode(tmp_path / "demonstration")
    assert scenario.graph == episode.info["graph"]
    assert episode.steps[-1]["joint_states"]["fixture"]["state"] == "open"
    assert not episode.steps[0]["action_valid"]
    with pytest.raises(ValueError, match="supervision"):
        list(episode.training_windows())
    row = json.loads((tmp_path / "asset" / "library.json").read_bytes())["occurrences"][0]
    with ra.ObservationLibrary(tmp_path / "asset") as library:
        (observed,) = library.search(event="open", mechanism="slide")
        assert observed.data["evidence"]["observed_joint"] == "drawer_0"
        assert observed.record() == (source / "mechanism.ggg").read_bytes()
    assert row["events"] == scenario.graph["events"]
    assert "fixture.part.drawer_0_pull" in row["parts"]
    with pytest.raises(ValueError, match="catalog"):
        rv.export_assets(source, tmp_path / "one.ggg", graph=graph)
    fixture(tmp_path / "other", [0, 0.6, 1])
    with pytest.raises(ValueError, match="do not match"):
        rv.export_scenario(tmp_path / "other", tmp_path / "bad", graph=graph)
    assert not (tmp_path / "bad").exists()


def test_measure_a_panel_from_mask_and_depth(tmp_path):
    from robovision.recording import entities_for, world_from_first

    camera = rv.Camera((100, 100, 59.5, 49.5), (0, -1, 0), 0.481)
    asset = ra.storage(drawers=1)
    scene = rv.Scene(
        camera, (rv.Node("case", "cabinet", ra.ggg.dumps(asset, inline=True), (0, 1.5, 0)),)
    )
    scene._write(tmp_path)
    writer = Writer(tmp_path, "action")
    mask = np.zeros((100, 120), bool)
    mask[35:65, 45:75] = True
    travel = asset.joints[0].travel
    for i, f in enumerate((0, 0.5, 1, 0, 4)):
        depth = np.full(mask.shape, 1.5 - 0.282 - f * travel)
        row = writer.frame(
            i, np.zeros((*mask.shape, 3), np.uint8), depth=depth, pose=world_from_first(camera)
        )
        writer.observe(row, "front", rv.Instance("drawer", 1.0, mask))
    writer.finish(
        entities=entities_for(scene, [("front", "drawer")]),
        fps=20,
        calibration={"intrinsics": camera.intrinsics, "fixed_camera": True},
    )
    graph = rv.build_graph(tmp_path, links=["case.drawer_0_panel=front"])
    assert graph.at(1)["observations"]["case"]["q"] == pytest.approx(travel / 2)
    assert [e["event"] for e in graph.data["events"]] == ["open", "close"]
    assert "case" not in graph.at(4)["observations"]
    with pytest.raises(ValueError, match="moving joint"):
        rv.build_graph(tmp_path, links=["case.base=front"])

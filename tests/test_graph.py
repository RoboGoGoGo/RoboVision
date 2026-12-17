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

import json
from pathlib import Path

import pytest

import robovision as rv
from robovision.__main__ import main


@pytest.fixture
def desk(tmp_path):
    source = Path(__file__).resolve().parents[1] / "examples/images/desk"
    root = tmp_path / "desk"
    main(
        [
            "scene",
            str(source / "rgb.png"),
            "--instances",
            str(source / "instances.json"),
            "--depth",
            str(source / "depth.png"),
            "--depth-scale",
            ".001",
            "--intrinsics",
            "697",
            "697",
            "479.5",
            "319.5",
            "--up",
            "0",
            "-.8",
            "-.6",
            "--camera-height",
            "1.54",
            "--record",
            "-o",
            str(root),
        ]
    )
    return rv.Recording.load(root.rename(tmp_path / "moved"))


def test_portable_photo(desk):
    row = desk.data["frames"][0]
    assert len(row["objects"]) == 7 and row["time_s"] == 0
    assert all(n.name in row["objects"] for n in desk.scene().nodes)
    assert desk.read(row["depth_m"]).startswith(b"\x93NUMPY")
    name = row["objects"]["object_000"]["mask"]
    (desk.root / name).write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        desk.read(name)
    with pytest.raises(ValueError, match="path"):
        desk.read("../file")


def test_invalid_timeline(desk):
    data = desk.data
    data["frames"] *= 2
    (desk.root / "recording.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="increase"):
        rv.Recording.load(desk.root)


def test_catalog_and_scenario(desk, tmp_path):
    import roboassets as ra

    root = tmp_path / "library"
    main(["asset", str(desk.root), str(desk.root), "-o", str(root)])
    rows = json.loads((root / "library.json").read_bytes())["occurrences"]
    assert len(rows) == len(desk.scene().nodes)
    with ra.ggg.Catalog(root / "catalog") as catalog:
        for row, node in zip(rows, desk.scene().nodes, strict=True):
            assert catalog[row["key"]] == node.place.asset
    with ra.ObservationLibrary(root) as library:
        node = desk.scene().nodes[0]
        observed = library.get(desk.id, node.name)
        assert observed.asset == node.place.asset
        evidence = observed.data["evidence"]
        assert evidence["scale_source"] == "provided_depth"
        assert evidence["geometry"] == node.evidence["geometry"]
        assert "estimated_scale" not in evidence["warnings"]
        reviewed = tmp_path / "reviewed"
        ra.build_collection(reviewed, [("desk/sample", observed)])
    with ra.ObservationLibrary(reviewed) as library:
        item = library.get(desk.id, node.name)
        assert item.record() == node.record
        assert item.data["evidence"] == evidence
    selected = tmp_path / "selected.ggg"
    with pytest.raises(ValueError, match="single"):
        rv.export_assets(desk.root, selected)
    rv.export_assets(desk.root, selected, select=rows[0]["track"])
    assert selected.read_bytes() == desk.scene().nodes[0].record
    scenario = tmp_path / "workspace"
    main(["scenario", str(desk.root), "-o", str(scenario)])
    room = rv.Scenario.load(scenario)
    assert room.places == desk.scene().places
    assert room.goals and not (scenario / "frames").exists()
    assert not any(f.suffix == ".png" for f in scenario.rglob("*"))


def test_asset_evidence_is_explicit():
    from types import SimpleNamespace

    from robovision.exports import _observation_evidence

    node = SimpleNamespace(evidence={"scan": {"views": 1, "projected_area_fraction": 0.3}})
    scene = {"depth": "monocular", "source": "excluded", "height": "support_plane"}
    row = _observation_evidence("photo", scene, node)
    assert row["warnings"] == ["assumed_hidden_surface", "estimated_scale"]
    assert row["projected_area_fraction"] == 0.3
    assert "source" not in row
    scene["depth_anchors"] = {"samples": [[1, 2, 3]], "disagreement": True}
    row = _observation_evidence("photo", scene, node)
    assert row["scale_source"] == "depth_anchors" and "samples" not in str(row)
    assert "anchor_disagreement" in row["warnings"]
    scene["measured_distances"] = scene.pop("depth_anchors")
    row = _observation_evidence("photo", scene, node)
    assert row["scale_source"] == "measured_distances" and "samples" not in str(row)
    assert "distance_disagreement" in row["warnings"]
    assert _observation_evidence("scan", {"scale_source": "depth"}, node)["scale_source"] == "depth"

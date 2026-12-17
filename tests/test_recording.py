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

import json

import numpy as np
import pytest
from PIL import Image

import robovision as rv
from robovision.__main__ import main

K = (250, 250, 99.5, 79.5)
CAL = {"intrinsics": K, "up": (0, 0, -1), "height": 1.5}


def frame():
    v, u = np.indices((160, 200))
    surface = (u >= 10) & (u < 190) & (v >= 15) & (v < 145)
    angle = 0.46
    a, b = u - 62, v - 74
    first = (abs(a * np.cos(angle) - b * np.sin(angle)) < 21) & (
        abs(a * np.sin(angle) + b * np.cos(angle)) < 10
    )
    second = (u >= 125) & (u < 160) & (v >= 70) & (v < 98)
    table = surface & ~(first | second)
    masks = [
        rv.Instance("part", 1.0, first),
        rv.Instance("cup", 0.98, second),
        rv.Instance("dining table", 1.0, table),
    ]
    rgb = np.full((160, 200, 3), 240, np.uint8)
    depth = np.full((160, 200), 1.5)
    for item, z, color in zip(
        masks, [0.82, 0.87, 1.0], [(21, 94, 140), (198, 217, 41), (101, 80, 42)], strict=True
    ):
        rgb[item.mask] = color
        depth[item.mask] = z
    return rgb, depth, masks


def test_metric_tabletop(tmp_path):
    rgb, depth, masks = frame()
    scene = rv.capture(rgb, depth=depth, instances=masks, **CAL)
    assert len(scene.nodes) == 3
    table, part, cup = scene.nodes
    assert table.role == "support"
    assert cup.place.asset.name == "cup" and cup.place.asset.radial.capacity > 0
    assert part.yaw == pytest.approx(0.46, abs=0.035)
    np.testing.assert_allclose(
        part.translation, [-37.5 * 0.82 / 250, 5.5 * 0.82 / 250, 0.5], atol=0.003
    )
    assert part.place.bounds[1, 2] == pytest.approx(0.68)
    assert len([e for e in scene.relations() if e["object"] == table.name]) == 2
    assert rv.validate(scene)["ok"]
    scene.save(tmp_path / "desk")
    assert rv.Scene.load(tmp_path / "desk").places == scene.places
    pytest.importorskip("robophysics")
    assert rv.validate(scene, steps=50)["ok"]


def test_cli(tmp_path):
    rgb, depth, masks = frame()
    Image.fromarray(rgb).save(tmp_path / "photo.png")
    Image.fromarray(np.rint(depth * 1000).astype(np.uint16)).save(tmp_path / "depth.png")
    rows = []
    for i, m in enumerate(masks):
        Image.fromarray(m.mask).save(tmp_path / f"{i}.png")
        rows.append({"mask": f"{i}.png", "label": m.label})
    (tmp_path / "instances.json").write_text(json.dumps(rows))
    out = tmp_path / "result"
    main(
        [
            "scene",
            str(tmp_path / "photo.png"),
            "--instances",
            str(tmp_path / "instances.json"),
            "--depth",
            str(tmp_path / "depth.png"),
            "--depth-scale",
            ".001",
            "--intrinsics",
            *map(str, K),
            "--up",
            "0",
            "0",
            "-1",
            "--camera-height",
            "1.5",
            "-o",
            str(out),
        ]
    )
    assert json.loads((out / "validation.json").read_text())["ok"]
    assert len(rv.Scene.load(out).nodes) == 3
    main(["validate", str(out)])


def test_monocular_and_missing_depth():
    rgb, depth, masks = frame()
    depth[masks[0].mask] = 0
    scene = rv.capture(
        rgb,
        segmenter=lambda _: masks,
        predictor=lambda _: depth * 2,
        plane_mask=masks[2].mask,
        intrinsics=K,
        up=(0, 0, -1),
        height=1.0,
    )
    assert scene.evidence["depth_multiplier"] == 0.5
    assert {s["reason"] for s in scene.evidence["skipped"]} == {
        "insufficient_depth",
        "coincident_with_ground",
    }
    assert scene.nodes[0].label == "cup"
    with pytest.raises(ValueError, match="No instances"):
        rv.capture(rgb, instances=[], depth=depth, **CAL)


def test_distant_floor_does_not_dominate_table():
    frame = np.zeros((200, 200, 3), np.uint8)
    mask = np.zeros(frame.shape[:2], bool)
    mask[90:110, 80:120] = True
    depth = np.full(mask.shape, 2.0)
    depth[60:140, 55:145] = 1.0
    depth[mask] = 0.9
    scene = rv.capture(
        frame,
        instances=[rv.Instance("part", 1.0, mask)],
        depth=depth,
        intrinsics=(200, 200, 99.5, 99.5),
        up=(0, 0, -1),
    )
    assert scene.evidence["plane_mask"] == "adjacent_background"
    assert scene.camera.height_m == pytest.approx(1)
    assert scene.nodes[0].place.bounds[1, 2] == pytest.approx(0.1)


def test_packaged_desk_command(tmp_path):
    from pathlib import Path

    root = Path(__file__).parents[1] / "examples/images/desk"
    out = tmp_path / "scene"
    main(
        [
            "scene",
            str(root / "rgb.png"),
            "--instances",
            str(root / "instances.json"),
            "--depth",
            str(root / "depth.png"),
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
            "-o",
            str(out),
        ]
    )
    scene = rv.Scene.load(out)
    assert len(scene.nodes) == 7
    assert sum(r["object"] == "object_000" for r in scene.relations()) == 6
    assert rv.validate(scene)["ok"]
    assert scene.nodes[4].place.asset.behavior == "powered"
    assert scene.nodes[1].place.asset.behavior == "keyboard"
    assert scene.nodes[6].place.asset.radial.capacity > 0


def test_tabletop_uses_detected_surface_as_ground():
    rgb, depth, items = frame()
    camera = {"intrinsics": K, "up": (0, 0, -1)}
    background = np.zeros(depth.shape, bool)
    background[60:100, :8] = True
    items.append(rv.Instance("shelf", 0.8, background))
    scene = rv.capture(
        rgb,
        instances=items,
        tabletop=True,
        **camera,
        predictor=lambda _: depth * 2,
        anchors=[(90, 110, 1.0)],
    )
    assert scene.camera.height_m == pytest.approx(1.0)
    assert scene.evidence["plane_mask"] == "detected_tabletop"
    assert len(scene.nodes) == 2
    assert rv.validate(scene)["ok"]
    assert {s["reason"] for s in scene.evidence["skipped"]} == {
        "reference_surface",
        "outside_tabletop",
    }
    with pytest.raises(ValueError, match="visible table"):
        rv.capture(rgb, depth=depth, instances=items[:2], tabletop=True, **camera)
    manual = rv.capture(
        rgb, depth=depth, instances=items[:2], tabletop=True, plane_mask=items[2].mask, **camera
    )
    assert manual.places == scene.places


def test_clutter_without_a_support_keeps_individual_assets(tmp_path):
    import roboassets as ra

    rgb = np.full((160, 200, 3), 170, dtype=np.uint8)
    d = np.full(rgb.shape[:2], 1.2)
    mask = np.zeros(d.shape, dtype=bool)
    mask[60:120, 50:140] = True
    instances = [rv.Instance("block", 0.92, mask)]
    # A flat front wall supplies no ground normal. Arbitrary height must not become a floor.
    with pytest.raises(ValueError, match="support"):
        rv.capture(rgb, instances=instances, depth=d, intrinsics=K)
    with pytest.raises(ValueError, match="support"):
        rv.capture(
            rgb, instances=instances, depth=d, intrinsics=K, allow_unanchored=True, plane_mask=~mask
        )
    with pytest.raises(ValueError, match="positive depth"):
        rv.capture(rgb, instances=instances, depth=d * 0, intrinsics=K, allow_unanchored=True)
    take = tmp_path / "take"
    lib = tmp_path / "assets"
    Image.fromarray(rgb).save(tmp_path / "rgb.png")
    Image.fromarray(mask).save(tmp_path / "object.png")
    np.save(tmp_path / "d.npy", d)
    (tmp_path / "instances.json").write_text(json.dumps([{"label": "block", "mask": "object.png"}]))
    main(
        [
            "asset",
            str(tmp_path / "rgb.png"),
            "--instances",
            str(tmp_path / "instances.json"),
            "--depth",
            str(tmp_path / "d.npy"),
            "--intrinsics",
            *map(str, K),
            "--keep-recording",
            str(take),
            "-o",
            str(lib),
        ]
    )
    scene = rv.Recording.load(take).scene()
    assert scene.evidence["unanchored"] and scene.evidence["height"] == "arbitrary_origin"
    assert "support" not in scene.nodes[0].evidence
    report = rv.validate(scene, steps=10)
    assert not report["ok"] and report["simulation"]["steps"] == 0
    with ra.ObservationLibrary(lib) as library:
        (item,) = library
        assert "unanchored" in item.data["evidence"]["warnings"]
        assert item.asset == scene.nodes[0].place.asset
    with pytest.raises(ValueError, match="support frame"):
        rv.export_scenario(take, tmp_path / "room")
    assert not (tmp_path / "room").exists()
    with pytest.raises(SystemExit):
        main(["asset", str(take), "--mesh", "-o", str(tmp_path / "bad")])


def test_asset_mesh_direct_from_photo(tmp_path):
    pytest.importorskip("trimesh")
    pytest.importorskip("skimage")
    from pathlib import Path

    import roboassets as ra

    desk = Path(__file__).resolve().parents[1] / "examples/images/desk"
    lib = tmp_path / "library"
    main(
        [
            "asset",
            str(desk / "rgb.png"),
            "--instances",
            str(desk / "instances.json"),
            "--depth",
            str(desk / "depth.png"),
            "--depth-scale",
            "0.001",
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
            "--scan-all",
            "-o",
            str(lib),
        ]
    )
    with ra.ObservationLibrary(lib) as library:
        skins = [item for item in library if item.visual() is not None]
        assert skins
        assert all(x.data["evidence"]["views"] == 1 for x in skins)
        assert all("unanchored" not in x.data["evidence"]["warnings"] for x in library)

import json

import numpy as np
import pytest
import roboassets as ra
from PIL import Image

import robovision as rv

pytest.importorskip("skimage")
pytest.importorskip("trimesh")


def arch():
    front = np.zeros((64, 64, 4), np.uint8)
    front[8:56, 8:56] = [40, 114, 199, 255]
    front[24:56, 24:40] = 0
    side = np.zeros_like(front)
    side[8:56, 16:48] = [201, 104, 24, 255]
    return front, side


def test_visual_hull(tmp_path):
    front, side = arch()
    Image.fromarray(front).save(tmp_path / "front.png")
    Image.fromarray(side).save(tmp_path / "side.png")
    desc = {
        "mass_kg": 0.45,
        "size_m": [0.16, 0.16, 0.16],
        "views": [
            {"projection": "front", "image": "front.png"},
            {"projection": "right", "image": "side.png"},
        ],
    }
    manifest = tmp_path / "object.json"
    manifest.write_text(json.dumps(desc))
    scan = rv.from_manifest(manifest)
    assert scan.mesh.is_watertight and scan.mesh.volume > 0
    assert scan.volume == pytest.approx((0.12 * 0.12 - 0.04 * 0.08) * 0.08)
    assert scan.mesh.volume == pytest.approx(scan.volume, rel=0.02)
    np.testing.assert_allclose(scan.mesh.extents, [0.12, 0.08, 0.12], atol=0.001)
    result = tmp_path / "export"
    scan.save(result)
    model = ra.import_asset(result / "model.ggg")
    assert model.compound and model == scan.asset
    assert model.parts[0].mass == 0.45
    if pytest.importorskip("robographics"):
        skin = ra.import_mesh(result / "model.glb", name="scan", mass=0.45)
        np.testing.assert_allclose(skin.skin.bounds, model.bounds, atol=1e-6)


def test_depth_carving_and_misses():
    front, _ = arch()
    projection = [[120, 0, 32, -6], [0, 120, 32, -6], [0, 0, 1, 0.4]]
    view = rv.View.capture(front, projection)
    depth = rv.View.capture(front, projection, depth=np.full((64, 64), 0.45))
    options = {"size": [0.1, 0.1, 0.1], "resolution": 32, "mass": 0.2}
    whole = rv.reconstruct([view], **options)
    partial = rv.reconstruct([depth], **options)
    assert partial.volume < whole.volume * 0.8
    assert rv.reconstruct([view, depth, view], max_misses=1, **options).volume == whole.volume
    with pytest.raises(ValueError, match="Miss allowance"):
        rv.reconstruct([view, depth], max_misses=1, **options)
    with pytest.raises(ValueError, match="projection"):
        rv.reconstruct([rv.View.capture(front, np.zeros((3, 4)))], **options)


def test_proxy_in_simulation():
    pytest.importorskip("robophysics")
    front, side = arch()
    scan = rv.reconstruct(
        [rv.View.capture(front, "front"), rv.View.capture(side, "right")],
        size=[0.16] * 3,
        mass=0.45,
    )
    world = ra.make_world([ra.Place("bridge", scan.asset, (0, 0, 0.04))])
    key = world.key("bridge.body", "position")
    before = world.observe()[key][2]
    assert world.step(steps=100)[key][2] == pytest.approx(before - 0.04, abs=0.001)


def test_texture_orientation_and_background(tmp_path):
    from robovision.texture import bake

    front, side = arch()
    front[:8, :, :3] = [255, 0, 255]
    front[10:20, 20:40, :3] = [246, 215, 38]
    scan = rv.reconstruct(
        [rv.View.capture(front, "front"), rv.View.capture(side, "right")],
        size=[0.16] * 3,
        mass=0.45,
        finish="polymer",
        resolution=32,
    )
    textured, coverage = bake(scan)
    assert 0 < coverage < 1
    assert np.allclose(textured.bounds, scan.mesh.bounds)
    assert (textured.visual.uv >= 0).all() and (textured.visual.uv <= 1).all()
    pixels = np.asarray(textured.visual.material.baseColorTexture)
    assert np.any(np.all(pixels == [246, 215, 38], axis=2))
    assert not np.any(np.all(pixels == [255, 0, 255], axis=2))
    assert textured.visual.material.roughnessFactor == scan.asset.parts[0].finish.roughness
    report = scan.save(tmp_path / "plain", texture=False)
    assert report["projected_area_fraction"] == 0


def test_physical_estimation(tmp_path):
    front, side = arch()
    views = [rv.View.capture(front, "front"), rv.View.capture(side, "right")]
    scan = rv.reconstruct(views, size=[0.16] * 3, resolution=32, density=350, finish="polymer")
    report = scan.save(tmp_path / "estimate", texture=False)
    proxy = ra.import_asset(tmp_path / "estimate" / "model.ggg").parts[0]
    assert proxy.mass == pytest.approx(350 * scan.volume)
    assert proxy.friction == 0.4
    assert report["mass_kg"]["source"] == "estimated"
    assert proxy.material.density.value == 350
    assert proxy.mass_source.reference == report["mass_kg"]["reference"]
    with pytest.raises(ValueError, match="mass_kg"):
        rv.reconstruct(views, size=[0.16] * 3, resolution=16)


def test_visual_scene_roundtrip(tmp_path):
    from dataclasses import replace

    front, side = arch()
    scan = rv.reconstruct(
        [rv.View.capture(front, "front"), rv.View.capture(side, "right")],
        size=[0.16] * 3,
        resolution=32,
        mass=0.45,
    )
    node = scan.node("arch", (0.12, 0.15, 0), yaw=0.32)
    other = replace(node, name="copy", translation=(0.42, 0.15, 0))
    scene = rv.Scene(rv.Camera((480, 480, 199, 149), (0, -0.8, -0.6), 1), (node, other))
    path = tmp_path / "scene"
    scene.save(path)
    assert len(list((path / "assets").glob("*.glb"))) == 1
    restored = rv.Scene.load(path)
    assert restored.places == scene.places
    assert restored.nodes[0].visual is restored.nodes[1].visual
    assert rv.validate(restored)["ok"]
    skin = next((path / "assets").glob("*.glb"))
    skin.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="digest"):
        rv.Scene.load(path)
    with pytest.raises(ValueError, match="GLB"):
        replace(node, visual=b"bad")
    pytest.importorskip("robographics")
    visuals = restored.skins()
    assert visuals["arch"].skin is visuals["copy"].skin
    assert visuals["arch"].asset == node.place.asset
    assert visuals["arch"].skin.parts[0].mesh.triangles == len(scan.mesh.faces)
    assert b"baseColorTexture" in node.visual


def test_missing_normals_use_field_gradient(monkeypatch):
    import trimesh

    original = trimesh.geometry.weighted_vertex_normals

    def missing(*args, **kwargs):
        normals = original(*args, **kwargs).copy()
        normals[0] = 0
        return normals

    front, side = arch()
    monkeypatch.setattr(trimesh.geometry, "weighted_vertex_normals", missing)
    scan = rv.reconstruct(
        [rv.View.capture(front, "front"), rv.View.capture(side, "right")],
        size=[0.16, 0.16, 0.16],
        resolution=32,
        mass=0.4,
    )
    np.testing.assert_allclose(np.linalg.norm(scan.mesh.vertex_normals, axis=1), 1, atol=1e-6)


def test_shared_exposure_excludes_clipped_pixels():
    from robovision.visibility import _gains

    a = np.full(128, 80.0)
    b = np.full(128, 120.0)
    b[:24] = 255
    gains = _gains([a, b])
    assert gains[0] > 1 and gains[1] < 1
    assert gains[0] * 80 == pytest.approx(gains[1] * 120)
    np.testing.assert_allclose(_gains([a, np.zeros_like(b)]), 1)


def test_color_balance_needs_consistent_shared_surface():
    from robovision.visibility import _balance

    base = np.random.default_rng(15).integers(55, 185, (256, 3))
    tinted = base * [1.09, 0.94, 1.0]
    gains = _balance([base, base, tinted])
    np.testing.assert_allclose(gains[:2], 1)
    corrected = tinted * gains[2]
    assert np.mean(abs(corrected - base)) < 0.25 * np.mean(abs(tinted - base))
    np.testing.assert_allclose(_balance([base, base, tinted * 0]), 1)
    tinted[1::2] = base[1::2]
    np.testing.assert_allclose(_balance([base, base, tinted]), 1)


def test_multiview_finish_rejects_first_frame_color_cast():
    from robovision.reconstruction import _base_color

    projection = np.array([[200, 0, 31, 0], [0, 200, 31, 0], [0, 0, 1, 0]])
    mask = np.zeros((64, 64), bool)
    mask[16:48, 16:48] = True
    views = []
    for color in [(220, 150, 150), (125, 90, 90), (125, 90, 90)]:
        image = np.full((64, 64, 3), 255, np.uint8)
        image[mask] = color
        views.append(rv.View(image, mask, projection))
    assert _base_color(views) == (125, 90, 90)


def test_load_scan_and_export_observation_library(tmp_path):
    from robovision.__main__ import main

    front, side = arch()
    scan = rv.reconstruct(
        [rv.View.capture(front, "front"), rv.View.capture(side, "right")],
        size=[0.16] * 3,
        resolution=32,
        mass=0.4,
    )
    scan.fusion = {"scale_source": "estimated", "object_label": "arch"}
    directory = tmp_path / "scan"
    report = scan.save(directory)
    assert set(report["sha256"]) == {"model.ggg", "model.glb"}
    node = rv.Node.from_scan(directory, name="bridge", bottom=(1, 2, 0))
    assert node.name == "bridge" and node.label == "arch"
    assert node.record == (directory / "model.ggg").read_bytes()
    assert node.visual == (directory / "model.glb").read_bytes()
    output = tmp_path / "library"
    main(["asset", str(directory), str(directory), "-o", str(output)])
    with ra.ObservationLibrary(output) as library:
        (item,) = list(library)
        assert item.label == "arch"
        assert item.record() == node.record and item.visual() == node.visual
        assert "estimated_scale" in item.data["evidence"]["warnings"]
    (directory / "model.glb").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        rv.export_assets(directory, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    (directory / "model.glb").write_bytes(node.visual)
    del report["sha256"]
    (directory / "scan.json").write_text(json.dumps(report))
    assert rv.Node.from_scan(directory).evidence["warnings"] == ["unverified_scan_files"]
    report["size_m"] = [1, 2, 3]
    (directory / "scan.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="dimensions"):
        rv.Node.from_scan(directory)

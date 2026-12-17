import io

import numpy as np
import pytest

import robovision as rv

pytest.importorskip("skimage")
trimesh = pytest.importorskip("trimesh")

K = (400, 400, 119.5, 99.5)


def photo():
    mask = np.zeros((200, 240), bool)
    mask[30:150, 35:185] = True
    mask[72:150, 85:135] = False
    rgb = np.full((*mask.shape, 3), [255, 0, 255], np.uint8)
    rgb[mask] = [30, 140, 200]
    rgb[46:60, 65:155] = [251, 220, 40]
    depth = np.where(mask, 0.8, 1.0)
    return rgb, depth, rv.Instance("unknown", 1.0, mask)


def test_unknown_object_mesh(tmp_path):
    rgb, depth, arch = photo()
    options = {"instances": [arch], "intrinsics": K, "up": (0, 0, -1), "height": 1.0}
    scene = rv.capture(rgb, depth=depth, mesh=True, **options)
    node = scene.nodes[0]
    assert node.visual is not None
    assert node.evidence["geometry"] == "single_view_mesh"
    assert node.evidence["surface_inlier_fraction"] > 0.9
    assert "assumed_hidden_surface" in node.evidence["warnings"]
    assert node.evidence["scan"]["proxy_boxes"] > 1
    assert node.place.asset.compound
    assert 0 < node.evidence["scan"]["projected_area_fraction"] < 1
    assert node.place.bounds[0, 2] == pytest.approx(0)
    visual = trimesh.load(io.BytesIO(node.visual), file_type="glb", force="mesh", process=False)
    pixels = np.asarray(visual.visual.material.baseColorTexture)
    assert np.any(np.all(pixels == [251, 220, 40], axis=2))
    assert not np.any(np.all(pixels == [255, 0, 255], axis=2))
    np.testing.assert_allclose(
        visual.extents[[0, 2, 1]], np.ptp(node.place.asset.bounds, axis=0), atol=1e-5
    )
    scene.save(tmp_path / "scene")
    restored = rv.Scene.load(tmp_path / "scene")
    assert rv.validate(restored)["ok"]
    assert restored.nodes[0].visual == node.visual
    assert rv.capture(rgb, depth=depth, **options).nodes[0].visual is None
    pytest.importorskip("robophysics")
    assert rv.validate(restored, steps=100)["ok"]


def test_keep_templates_and_report_fallback():
    rgb, depth, arch = photo()
    tiny = np.zeros_like(arch.mask)
    tiny[165:173, 180:188] = True
    depth[tiny] = 0.99
    items = [
        rv.Instance("computer keyboard", 1.0, arch.mask, "keyboard"),
        rv.Instance("small", 1.0, tiny),
    ]
    options = {"instances": items, "intrinsics": K, "up": (0, 0, -1), "height": 1.0, "mesh": True}
    scene = rv.capture(rgb, depth=depth, **options)
    assert scene.nodes[0].place.asset.behavior == "keyboard"
    assert all(n.visual is None for n in scene.nodes)
    assert "mesh_fallback" in scene.nodes[1].evidence
    with pytest.raises(ValueError, match="resolution"):
        rv.capture(rgb, depth=depth, resolution=3, **options)


def test_oblique_projection():
    from robovision.meshfit import _projection

    cam = rv.Camera(K, (0, -0.8, -0.6), 1.1)
    origin = np.array([-0.2, 0.4, 0])
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    points = np.array([[0.0, 0.1, 0.1], [0.04, 0.0, 0.1], [0, 0, 0]])
    m = _projection(cam, rotation, origin)
    projected = points @ m[:, :3].T + m[:, 3]
    np.testing.assert_allclose(
        projected[:, :2] / projected[:, 2:], cam.project(points @ rotation.T + origin)
    )


def test_bundled_single_view_cli(tmp_path):
    from pathlib import Path

    from robovision.__main__ import main

    path = Path(__file__).resolve().parents[1] / "examples/images/arch"
    scene = tmp_path / "arch"
    main(
        [
            "scene",
            str(path / "input.png"),
            "--instances",
            str(path / "instances.json"),
            "--depth",
            str(path / "depth.png"),
            "--depth-scale",
            "0.001",
            "--intrinsics",
            "1450",
            "1450",
            "399.5",
            "319.5",
            "--up",
            "0",
            "-0.8",
            "-0.6",
            "--camera-height",
            "0.445",
            "--mesh",
            "--resolution",
            "80",
            "-o",
            str(scene),
        ]
    )
    restored = rv.Scene.load(scene)
    node = restored.nodes[0]
    assert node.visual and node.evidence["scan"]["views"] == 1
    assert node.evidence["scan"]["projected_area_fraction"] > 0.25
    assert node.evidence["scan"]["proxy_boxes"] > 1
    pytest.importorskip("robophysics")
    assert rv.validate(restored, steps=100)["ok"]

"""Photo to physical box, including texture and geometry after serialization."""

import json
from pathlib import Path

import numpy as np
import pytest
import roboassets as ra
from PIL import Image
from scipy import ndimage

import robovision as rv
from robovision.__main__ import main
from robovision.appearance import project_base_color
from robovision.preview import _mesh

pytest.importorskip("trimesh")
pytest.importorskip("cv2")

K = (710, 690, 245, 184)
SIZE = np.array([0.16, 0.09, 0.105])


def photo(eye):
    # Intersect independent pinhole rays with six planes. Facets have different
    # colors and narrow stripes so orientation errors and smearing are visible.
    forward = -eye / np.linalg.norm(eye)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    y, x = np.indices((384, 512))
    rays = np.stack([(x - K[2]) / K[0], (y - K[3]) / K[1], np.ones_like(x)], -1) @ rotation
    with np.errstate(divide="ignore"):
        a, b = ((sign * SIZE / 2 - eye) / rays for sign in (-1, 1))
    enter = np.minimum(a, b)
    mask = enter.max(2) <= np.maximum(a, b).min(2)
    rgb = np.full((*mask.shape, 3), [255, 0, 255], np.uint8)
    rgb[mask] = np.eye(3, dtype=np.uint8)[enter[mask].argmax(1)] * 200
    rgb[mask & (x % 10 < 4)] //= 5
    return rgb, mask


@pytest.mark.parametrize("side", [1, -1])
def test_estimated_box(tmp_path, side):
    rgb, mask = photo(np.array([side * 0.31, -0.5, 0.34]))
    scan = rv.fit_box(rgb, longest=0.16, intrinsics=K, mass=0.3, friction=0.33)
    np.testing.assert_allclose(sorted(scan.size[:2]), [0.09, 0.16], atol=0.002)
    assert scan.size[2] == pytest.approx(0.105, abs=0.002)
    assert scan.mesh.is_watertight
    path = tmp_path / "package"
    report = scan.save(path, preview=True)
    assert report["projected_area_fraction"] == pytest.approx(0.5)
    assert report["preview"]["input_iou"] > 0.98
    node = rv.Node.from_scan(path)
    mesh = _mesh(node.visual)
    assert len(mesh.faces) == 12
    assert len(np.unique(mesh.vertex_normals.round(5), axis=0)) == 6
    assert np.allclose(mesh.bounds, node.place.asset.bounds, atol=1e-6)
    (body,) = [part for part in node.place.asset.parts if part.collision]
    assert body.mass == 0.3 and body.friction == 0.33
    assert np.allclose(body.size, scan.size)
    assert np.allclose(body.center, [0, 0, scan.size[2] / 2])
    pose = report["fusion"]["first_camera_from_asset"]
    pred, _ = project_base_color(mesh, pose, K, mask.shape)
    inner = ndimage.binary_erosion(mask, iterations=4)
    assert np.mean(np.abs(pred[inner].astype(float) - rgb[inner])) < 7
    atlas = np.asarray(mesh.visual.material.baseColorTexture)
    assert not ((atlas[:, :, 0] > 230) & (atlas[:, :, 2] > 230)).any()


def test_front_needs_measured_depth():
    rgb, mask = photo(np.array([0.0, -0.6, 0.0]))
    with pytest.raises(ValueError, match="three clear faces"):
        rv.fit_box(rgb, mask=mask, longest=0.16, intrinsics=K)
    scan = rv.fit_box(rgb, mask=mask, size=SIZE, intrinsics=K)
    np.testing.assert_allclose(scan.size, SIZE)
    assert scan.fusion["scale_source"] == "supplied_dimensions"
    assert scan.asset.parts[0].mass_source.uncertainty > 0


def test_reject_invalid_evidence():
    rgb, mask = photo(np.array([0.3, -0.5, 0.34]))
    for params in (
        {},
        {"longest": np.nan},
        {"size": [0.1, 0, 0.1]},
        {"size": SIZE, "longest": 0.16},
    ):
        with pytest.raises(ValueError):
            rv.fit_box(rgb, **params)
    with pytest.raises(ValueError, match="margin"):
        rv.fit_box(rgb[:, 240:], mask=mask[:, 240:], longest=0.16, intrinsics=K)
    y, x = np.indices(mask.shape)
    with pytest.raises(ValueError, match="Poor box fit"):
        rv.fit_box(rgb, mask=(x - 250) ** 2 + (y - 190) ** 2 < 100**2, longest=0.16, intrinsics=K)


def test_real_box_cli(tmp_path, capsys):
    source = Path(__file__).resolve().parents[1] / "examples/images/box"
    out = tmp_path / "box"
    main(
        [
            "box",
            str(source / "sugar.png"),
            "--mask",
            str(source / "mask.png"),
            "--intrinsics",
            "1066.778",
            "1067.487",
            "312.9869",
            "241.3109",
            "--longest",
            ".176",
            "--preview",
            "-o",
            str(out),
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["fusion"]["box"]["edge_refinements"] > 0
    assert report["preview"]["input_iou"] > 0.92
    assert report["size_m"] == pytest.approx([0.087, 0.176, 0.036], abs=0.005)
    with Image.open(out / "preview.webp") as preview:
        assert preview.size == (384, 384)
    pytest.importorskip("robophysics")
    scene = rv.Scene(rv.Camera(K, (0, -1, 0), 0.5), (rv.Node.from_scan(out),))
    result = rv.validate(scene, steps=100)
    assert result["ok"] and result["simulation"]["steps"] == 100
    elevated = rv.Node.from_scan(out, bottom=(0, 0, 0.08))
    world = ra.make_world([elevated.place])
    center = world.key("object.body", "position")
    assert world.step(steps=200)[center][2] == pytest.approx(report["size_m"][2] / 2, abs=1e-4)

"""Reviewed material samples must follow their own geometry and leave physics intact."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

tm = pytest.importorskip("trimesh")
from robovision.assembly import assemble  # noqa: E402
from robovision.assembly_finishes import apply_finishes  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_attic_export_with_synthetic_reference(tmp_path):
    scene, spec = assemble(json.loads((EXAMPLES / "attic.json").read_text()))
    recipe = json.loads((EXAMPLES / "attic-finishes.json").read_text())
    before = {k: m.triangles.copy() for k, m in scene.geometry.items()}
    counts = apply_finishes(scene, Image.new("RGB", (256, 192), "green"), recipe)
    assert len(counts) == 50
    assert min(counts.values()) > 0
    assert "media_console" not in counts
    scene.export(tmp_path / "room.glb")
    loaded = tm.load_scene(tmp_path / "room.glb", process=False)
    for body in spec["bodies"]:
        name = body["name"]
        pose, key = loaded.graph[name]
        np.testing.assert_allclose(pose[:3, 3], body["position"], atol=1e-6)
        np.testing.assert_allclose(pose[:3, :3], body["rotation"], atol=1e-6)
        mesh = loaded.geometry[key]
        np.testing.assert_allclose(mesh.triangles, before[name], atol=1e-6)
        if name in counts:
            assert mesh.visual.material.baseColorTexture is not None
            assert np.all((mesh.visual.uv >= 0) & (mesh.visual.uv <= 1))


def strip():
    scene = tm.Scene()
    for name in ("first", "second"):
        mesh = tm.creation.box()
        mesh.visual.vertex_colors = [5, 20, 30, 255]
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    photo = Image.new("RGB", (32, 16), "red")
    photo.paste("blue", (16, 0, 32, 16))
    row = {
        "objects": ["first", "second"],
        "right": "x",
        "up": "z",
        "corners": [[0, 0], [32, 0], [32, 16], [0, 16]],
    }
    return scene, photo, {"pixels": [32, 16], "samples": [row]}


def test_adjacent_assets_have_independent_local_textures():
    scene, photo, recipe = strip()
    assert apply_finishes(scene, photo, recipe) == {"first": 2, "second": 2}
    for name, rgb in [("first", [255, 0, 0]), ("second", [0, 0, 255])]:
        mesh = scene.geometry[name]
        texture = np.asarray(mesh.visual.material.baseColorTexture)
        colors = mesh.visual.vertex_attributes["color"]
        for face, normal in zip(mesh.faces, mesh.face_normals, strict=True):
            u, v = mesh.visual.uv[face].mean(0)
            color = texture[int((1 - v) * len(texture)), int(u * texture.shape[1])]
            if normal[2] > 0.99:
                assert color.tolist() == rgb
                assert np.all(colors[face] == 255)
            else:
                assert np.all(color == 255)
                assert np.all(colors[face] == [5, 20, 30, 255])


@pytest.mark.parametrize(
    "change",
    [
        {"corners": [[0, 0], [32, 0], [32, 17], [0, 16]]},
        {"corners": [[0, 0], [32, 0], [0, 16], [32, 16]]},
        {"objects": ["absent"]},
        {"objects": ["first", "first"]},
        {"tiles": [1, 0]},
        {"gain": float("nan")},
        {"right": "-z"},
    ],
)
def test_reject_invalid_samples(change):
    scene, photo, recipe = strip()
    recipe["samples"][0].update(change)
    with pytest.raises(ValueError):
        apply_finishes(scene, photo, recipe)

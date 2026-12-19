import io
import json
import struct
from hashlib import sha256

import numpy as np
import pytest
from PIL import Image

from robovision import Camera
from robovision.surface import run, triangulate

CAMERA = Camera((150, 150, 5, 4), (0, -1, -0.1), 1.25)


def test_surface_preserves_pixel_centres_and_cuts_depth_edges():
    depth = np.ones((8, 10))
    depth[:, 5:] = 1.6
    depth[0, 0] = np.nan
    xyz, faces, uv = triangulate(CAMERA, depth, stride=2)
    pixels = CAMERA.project(xyz)
    np.testing.assert_allclose(pixels, uv * [10, -8] + [-0.5, 7.5], atol=1e-7)
    assert np.allclose(pixels.max(0), [9, 7])
    z = ((xyz - [0, 0, 1.25]) @ CAMERA.basis)[:, 2]
    assert np.max(np.ptp(z[faces], axis=1)) < 1e-6
    assert not np.any(np.all(np.isclose(pixels, 0), axis=1))
    assert len(np.unique(faces)) == len(xyz)


def test_missing_depth_and_invalid_grid_are_rejected():
    with pytest.raises(ValueError, match="continuous"):
        triangulate(CAMERA, np.zeros((6, 6)))
    with pytest.raises(ValueError, match="stride"):
        triangulate(CAMERA, np.ones((6, 6)), stride=0)
    with pytest.raises(ValueError, match="relative"):
        triangulate(CAMERA, np.ones((6, 6)), max_jump=2)


def test_standalone_photo_exports_textured_self_contained_glb(tmp_path, monkeypatch):
    trimesh = pytest.importorskip("trimesh")
    from robovision import surface

    path = tmp_path / "room.png"
    image = Image.new("RGB", (48, 40), "navy")
    image.save(path)
    monkeypatch.setattr(surface, "depth_model", lambda *a, **kw: lambda photo: np.ones((40, 48)))
    output = tmp_path / "exports"
    run([path], output)
    info = json.loads((output / "room" / "surface.json").read_text())
    data = (output / "room" / "surface.glb").read_bytes()
    assert info["asset"] == sha256(data).hexdigest()
    size = struct.unpack_from("<I", data, 12)[0]
    tree = json.loads(data[20 : 20 + size])
    assert "KHR_materials_unlit" in tree["materials"][0]["extensions"]
    assert "uri" not in tree["images"][0]
    scene = trimesh.load(io.BytesIO(data), file_type="glb")
    mesh = next(iter(scene.geometry.values()))
    assert len(mesh.faces) == info["triangles"] == 960
    assert mesh.visual.uv.shape == (info["vertices"], 2)
    assert np.allclose(mesh.vertices[:, 2], -1)
    with pytest.raises(ValueError, match="destinations"):
        run([path], output)


def test_anchor_uses_valid_depth_and_rejects_ambiguous_inputs(tmp_path):
    from robovision.surface import anchor_depth

    depth = np.full((23, 25), 4.0)
    depth[0, 0] = np.nan
    assert anchor_depth(depth, (0, 0, 2.0)) == 0.5
    for value in ((1.5, 2, 1), (25, 4, 1), (2, 3, np.inf), (3, 4, -1)):
        with pytest.raises(ValueError):
            anchor_depth(depth, value)
    with pytest.raises(ValueError, match="single photo"):
        run([tmp_path / "a", tmp_path / "b"], tmp_path / "out", anchor=(1, 2, 3))

import json
from hashlib import sha256

import numpy as np
import pytest

from robovision.recording import Writer
from robovision.room_mesh import export


def plane(root, depth=1):
    root.mkdir()
    scan = Writer(root, "scan")
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    rgb[:24, :, 0] = 255
    rgb[24:, :, 2] = 255
    for index in range(2):
        pose = np.eye(4)
        pose[:3, 3] = [3 + index * 0.12, -1, 2]
        scan.frame(index, rgb, depth=np.full((48, 64), depth), pose=pose)
    scan.finish(entities={}, calibration={"intrinsics": [60, 60, 31.5, 23.5]}, fps=1)
    return root


def test_fused_plane_uses_first_camera_and_has_no_artificial_back(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("skimage")
    root = plane(tmp_path / "scan")
    out = root / "mesh"
    report = export(root, out, resolution=48)
    assert report == json.loads((out / "room.json").read_text())
    assert report["asset"] == sha256((out / "room.glb").read_bytes()).hexdigest()
    assert report["texture_views"] == 2
    mesh = trimesh.load(out / "room.glb", process=False).to_geometry()
    assert report["triangles"] == len(mesh.faces) > 1000
    assert np.min(mesh.vertices[:, 0]) < -0.45
    assert np.max(mesh.vertices[:, 0]) > 0.58
    np.testing.assert_allclose(mesh.vertices[:, 2], -1, atol=1e-6)
    atlas = np.asarray(mesh.visual.material.baseColorTexture)
    u, v = mesh.visual.uv.T
    rgb = atlas[((1 - v) * len(atlas)).astype(int), (u * atlas.shape[1]).astype(int)]
    assert (rgb[mesh.vertices[:, 1] > 0.1, 0] == 255).all()
    assert (rgb[mesh.vertices[:, 1] < -0.1, 2] == 255).all()


def test_failed_export_leaves_no_mesh(tmp_path):
    pytest.importorskip("skimage")
    root = plane(tmp_path / "scan", depth=0)
    out = root / "mesh"
    with pytest.raises(ValueError, match="32 to 320"):
        export(root, out, 512)
    with pytest.raises(ValueError, match="Insufficient"):
        export(root, out)
    (root / "frames/00000001.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        export(root, out)
    assert not out.exists()


def test_camera_choice_prefers_consistent_visible_patches():
    from robovision.room_mesh import _coherent_scores, _neighborhood

    # A slightly sharper triangle in an otherwise occluded view should
    # stay with its neighbors. A disconnected patch cannot influence it.
    faces = np.array([[0, 1, 2], [2, 1, 3], [1, 0, 4], [5, 6, 7]])
    neighbors = _neighborhood(faces)
    reference = _coherent_scores(neighbors, np.array([1, 1, 1, 0]))
    other = _coherent_scores(neighbors, np.array([1.2, 0, 0, 100]))
    assert np.allclose(reference, [1, 1, 1, 0])
    assert other[0] < reference[0]
    assert other[1] == other[2] == 0
    assert other[3] > 99

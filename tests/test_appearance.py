"""Check textured GLB evaluation with known pixels and camera geometry."""

import numpy as np
import pytest
from PIL import Image

from robovision.appearance import _hit_pixels, project_base_color

pytest.importorskip("cv2")
trimesh = pytest.importorskip("trimesh")


def test_depth_and_perspective():
    # Screen positions (0,0), (4,0), (0,4). Two triangles share the same
    # footprint. The oblique one is always closer.
    front = np.array([[0, 0, 1], [8, 0, 2], [0, 16, 4]], float)
    back = np.array([[0, 0, 6], [24, 0, 6], [0, 24, 6]], float)
    points = np.vstack([front, back, -front])
    triangles = np.arange(9).reshape(3, 3)
    for ids in ([1, 0, 2], [2, 0, 1]):
        hit, w = _hit_pixels(points, triangles[ids], (1, 1, 0, 0), (6, 6))
        assert (hit >= 0).sum() == 15
        assert hit[1, 1] == 1 and hit[4, 4] == -1
        expected = np.array([0.5, 0.25 / 2, 0.25 / 4])
        np.testing.assert_allclose(w[1, 1], expected / expected.sum())
        np.testing.assert_allclose(w[hit >= 0].sum(1), 1)


def test_unlit_texture_has_correct_origin_and_mask():
    colors = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 0]]], np.uint8)
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 1], [2, 0, 1], [0, 2, 1], [2, 2, 1]],
        faces=[[0, 1, 2], [1, 3, 2]],
        visual=trimesh.visual.TextureVisuals(
            uv=[[0.25, 0.75], [0.75, 0.75], [0.25, 0.25], [0.75, 0.25]],
            material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(colors)),
        ),
        process=False,
    )
    args = (np.eye(4), (1, 1, 1, 1), (5, 5))
    pred, mask = project_base_color(mesh, *args)
    assert mask.sum() == 9 and not pred[~mask].any()
    np.testing.assert_array_equal(pred[1:4:2, 1:4:2], colors)
    np.testing.assert_allclose(pred[2, 2], colors.mean((0, 1)), atol=1)
    behind = np.eye(4)
    behind[2, 3] = -2
    rgb, mask = project_base_color(mesh, behind, *args[1:])
    assert not mask.any() and not rgb.any()
    with pytest.raises(ValueError, match="texture"):
        project_base_color(trimesh.creation.box(), *args)
    with pytest.raises(ValueError, match="camera"):
        project_base_color(mesh, np.eye(3), *args[1:])
    with pytest.raises(ValueError, match="shape"):
        project_base_color(mesh, *args[:2], (320, 9999))

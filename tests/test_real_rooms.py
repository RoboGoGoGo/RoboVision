# ruff: noqa: E402
# The training modules require the optional torch dependency.
import io

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from robovision.room_learning.evaluate_scans import masks_score, validate_checkpoint, view_score
from robovision.room_learning.features import GRID
from robovision.room_learning.real_model import QUERIES, SceneDecoder, instances, loss, targets
from robovision.room_learning.scans import H, W


def test_empty_targets_and_two_depth_layers():
    model = SceneDecoder()
    feature = torch.randn(2, 768, 24, 32)
    baseline = torch.ones(2, 1, H, W)
    out = model(feature, baseline)
    score, masks, z, rear = out
    assert z.shape == (2, *GRID)
    assert torch.allclose(z, torch.ones_like(z))
    assert (rear > z).all()
    truth = torch.zeros_like(masks, dtype=torch.bool)
    assert torch.isfinite(loss(out, truth, z.detach(), torch.zeros_like(rear)))
    truth[1, 0, 2:22, 10:30] = True
    loss(out, truth, z.detach() * 0.75, rear.detach() + 0.5).backward()
    assert model.queries.grad.abs().sum() > 0
    assert (model.geometry.bias.grad.abs() > 0).all()
    assert instances(torch.full_like(score, -10), masks).count_nonzero() == 0


def test_mask_matching_counts_missed_instances_and_rejects_small_masks():
    ids = np.zeros(GRID, dtype=int)
    ids[0, 2] = 1
    ids[:10, 5:15] = 3
    ids[:10, 15:25] = 8
    truth = targets(ids)
    assert truth.sum() == 200
    merged = np.where(ids > 1, 1, 0)
    report = masks_score(truth, merged, ids >= 0)
    assert report["expected"] == 2 and report["predicted"] == 1
    assert report["matches"] == 0
    report = masks_score(truth, ids, ids >= 0)
    assert report["matches"] == 2
    logits = torch.full((1, QUERIES, *GRID), -4.0)
    logits[0, 3, :10, 5:15] = 4.0
    score = torch.ones((1, QUERIES))
    assert instances(score, logits).count_nonzero() == 100


def test_view_projection_penalizes_missing_geometry():
    depth = np.ones(GRID)
    k = np.array([W, H, 212.0, 212.0, W / 2, H / 2])
    rgb = np.full((H, W, 3), 120, np.uint8)
    c = view_score(
        [depth, depth, depth * 0, depth * 1.2], k, k, np.eye(4)[:3], np.ones((H, W)), rgb, rgb
    )
    assert c["views"] == 1
    assert c["frozen_rgb"] == c["pixels"] == np.prod(GRID)
    assert c["scaled_close"] == c["trained_close"] == 0


def test_validation_rejects_a_checkpoint_trained_on_another_split():
    state = {"training": [{"fold": "Training", "video": "42"}], "encoder": "a"}
    meta = {"scans": [{"fold": "Training", "video": "43"}], "encoder": "a"}
    with pytest.raises(ValueError, match="training split"):
        validate_checkpoint(state, meta)


def test_textured_objects_round_trip():
    trimesh = pytest.importorskip("trimesh")
    from robovision.room_learning.reconstruct import surface_scene

    rgb = np.full((H, W, 3), 210, np.uint8)
    z = np.ones((H, W))
    labels = np.zeros((H, W), np.uint8)
    labels[:, W // 2 :] = 4
    z[:, W // 2 :] = 2
    glb = surface_scene(rgb, z, labels)
    scene = trimesh.load_scene(io.BytesIO(glb), file_type="glb")
    assert set(scene.graph.nodes_geometry) == {"background", "object-04"}
    for name, distance in (("background", 1.0), ("object-04", 2.0)):
        pose, key = scene.graph[name]
        mesh = scene.geometry[key]
        assert mesh.visual.uv.shape == (len(mesh.vertices), 2)
        np.testing.assert_allclose(mesh.vertices[:, 2] + pose[2, 3], -distance)

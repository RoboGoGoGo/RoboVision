"""Shared camera, label, scale and physics checks without neural inference."""

import json
from zipfile import ZipFile

import numpy as np
import pytest

from robovision import hybrid
from robovision.hybrid_physics import release
from robovision.registration import Frame
from robovision.rgbmap import Sweep
from robovision.segment import Instance
from robovision.tracking import Track


def sweep_data():
    poses = np.stack([np.eye(4)] * 3)
    poses[:, 0, 3] = [0, 0.02, 0.04]
    depth = np.ones((48, 64))
    frames = tuple(
        Frame(np.full((48, 64, 3), 120, dtype=np.uint8), (50, 50, 32, 24), depth=depth)
        for _ in poses
    )
    vertices = np.zeros((96, 14), np.float32)
    vertices[:, :2] = (np.indices((8, 12)).reshape(2, -1).T - [4, 6]) * 0.02
    vertices[:, 2] = 1
    vertices[:, 7:10] = -4
    vertices[:, 10] = 1
    return Sweep(frames, poses), vertices


def test_scale_applies_to_every_layer():
    sweep, vertices = sweep_data()
    scaled, points, factor = hybrid.rescale(sweep, vertices, [32, 24, 2])
    assert factor == 2
    np.testing.assert_allclose(scaled.poses[:, :3, 3], 2 * sweep.poses[:, :3, 3])
    np.testing.assert_allclose(scaled.frames[0].depth, 2)
    np.testing.assert_allclose(points[:, :3], 2 * vertices[:, :3])
    np.testing.assert_allclose(points[:, 7:10], vertices[:, 7:10] + np.log(2))
    np.testing.assert_array_equal(points[:, 10:], vertices[:, 10:])


def test_label_rejects_occlusions():
    mask = np.ones((48, 64), bool)
    sweep, _ = sweep_data()
    views = [
        (np.array(f.intrinsics), pose, f.depth, None)
        for f, pose in zip(sweep.frames, sweep.poses, strict=True)
    ]
    tracks = [Track("part", {i: Instance("book", 0.9, mask) for i in range(3)})]
    pts = np.array([[0.0, 0, 1], [0, 0, 2], [0, 0, -1], [5, 0, 1]])
    assert hybrid.label_points(views, pts, tracks, 0.01).tolist() == [1, 0, 0, 0]


def test_bundle_reprojects_and_raycast_hits_same_object(tmp_path, monkeypatch):
    pytest.importorskip("skimage")
    pytest.importorskip("trimesh")
    pytest.importorskip("robophysics")
    sweep, vertices = sweep_data()
    mask = np.zeros((48, 64), bool)
    mask[12:36, 20:44] = True
    track = Track("part", {i: Instance("book", 0.9, mask) for i in range(3)})
    monkeypatch.setattr(hybrid, "track", lambda *_: [track])
    path = tmp_path / "room.zip"
    report = hybrid.build(
        path, vertices, sweep, [0, 5, 10], anchor=[32, 24, 2], resolution=48, detector=object()
    )
    assert report["objects"] == 1
    with ZipFile(path) as z:
        doc = json.loads(z.read("scene.json"))
        assert doc["scale_source"] == "anchor"
        assert len(z.read("faces.u8")) == doc["triangles"]
        assert set(z.read("splats.u8")) == {1}
        raw = z.read("scene.ply").split(b"end_header\n")[1]
        assert np.frombuffer(raw, "<f4", 14)[2] == 2
    scene = hybrid.collision_scene(path)
    distance, index = scene.raycast([[0, 0, 0]], [[0, 0, -1]])
    assert distance[0] == pytest.approx(2, abs=0.01)
    assert scene.shapes[index[0]].name == "part"

    def placed(matrix):
        edited = tmp_path / "edited.zip"
        doc["placements"] = [matrix.T.ravel().tolist()]
        with ZipFile(path) as src, ZipFile(edited, "w") as out:
            for name in src.namelist():
                out.writestr(name, json.dumps(doc) if name == "scene.json" else src.read(name))
        return hybrid.collision_scene(edited)

    delta = np.eye(4)
    delta[2, 3] = -0.2
    moved = placed(delta)
    distance, index = moved.raycast([[0, 0, 0]], [[0, 0, -1]])
    assert distance[0] == pytest.approx(2.2, abs=0.01)
    assert moved.shapes[index[0]].name == "part"
    delta[0, 0] = -1
    with pytest.raises(ValueError, match="rigid"):
        placed(delta)


def test_release_on_finite_support():
    pytest.importorskip("robophysics")
    fixed = {"center": [0, -0.05, 0], "half": [1, 0.05, 1], "rotation": np.eye(3).tolist()}
    body = {**fixed, "center": [0, 0.25, 0], "half": [0.03, 0.03, 0.03]}
    result = release({"fixed": [fixed], "body": body})
    assert result["contact"] and len(result["frames"]) == 60
    assert result["frames"][-1]["center"][1] == pytest.approx(0.03, abs=0.002)
    with pytest.raises(ValueError):
        release({"fixed": [fixed], "body": {**body, "half": [0, 0, 0]}})


def test_mask_agreement_counts_visible_detections_and_rejects_ambiguous_tracks():
    # One point is visible in all six cameras. Missed detections do not vote
    # against it. A closer surface or a competing mask changes that evidence.
    depth = np.ones((5, 5))
    views = [(np.array([5, 5, 2, 2]), np.eye(4), depth.copy(), None) for _ in range(6)]
    point = np.array([[0.0, 0.0, 1.0]])
    instance = Instance("cup", 0.9, np.ones_like(depth, bool))
    a = Track("cup-a", {0: instance, 1: instance})
    b = Track("cup-b", {2: instance, 3: instance})
    assert hybrid.label_points(views, point, [a], 0.005).tolist() == [1]
    for pair in ([a, b], [b, a]):
        assert hybrid.label_points(views, point, pair, 0.005).tolist() == [0]
    views[1][2][2, 2] = 0.975
    assert hybrid.label_points(views, point, [a], 0.005).tolist() == [0]


def test_ycb_scoring_penalizes_merged_objects_and_background(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from score_scan_ycb import match

    # Two predictions, including a fragment of object 1 and a merged
    # prediction. Object 3 is missing entirely and must count as zero.
    counts = np.array([[0, 2, 0], [0, 3, 6], [0, 8, 0], [10, 0, 0]])
    scores, assigned = match(counts)
    assert assigned == {0: 2, 1: 1}
    np.testing.assert_allclose(scores, [6 / 9, 8 / 13, 0])


def test_pick_scores_require_the_same_full_replay_and_count_retries_once(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from score_scan_ycb import placements

    report = {
        "manifest_sha256": "abc",
        "tracks": 2,
        "track_by_object": {4: 1, 5: 2},
        "iou": {4: 0.8, 5: 0.1, 6: 0.0},
    }
    trials = [
        {"mode": "capture", "arm": arm, "object_id": i, "success": True}
        for arm in ("panda", "sawyer")
        for i in (1, 2)
    ]
    replay = {"manifest_sha256": "abc", "trials": [dict(trials[0], success=False), *trials]}
    assert placements(report, replay) == {
        "tracked_pairs": 4,
        "placed": 4,
        "annotated_pairs": 6,
        "placed_iou_at_least_half": 2,
    }
    with pytest.raises(ValueError, match="manifests"):
        placements(report, dict(replay, manifest_sha256="def"))
    with pytest.raises(ValueError, match="all tracks"):
        placements(report, dict(replay, trials=trials[:2]))

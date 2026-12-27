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

import json

import numpy as np
import pytest
from PIL import Image

import robovision as rv
from robovision.__main__ import main
from robovision.movie import _support_height

cv = pytest.importorskip("cv2")
pytest.importorskip("trimesh")
pytest.importorskip("skimage")


def recording(tmp_path):
    rng = np.random.default_rng(25)
    rgb = np.full((240, 352, 3), 245, np.uint8)
    rgb[55:190, 30:125] = rng.integers(5, 185, (135, 95, 3), np.uint8)
    rgb[85:190, 188:278] = rng.integers(15, 180, (105, 90, 3), np.uint8)
    path = tmp_path / "source.avi"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 12, (352, 240))
    if not writer.isOpened():
        pytest.skip("MJPEG unavailable")
    try:
        for i in range(6):
            frame = np.roll(rgb, 10 * i, axis=1)
            writer.write(cv.cvtColor(frame, cv.COLOR_RGB2BGR))
            Image.fromarray(np.full((240, 352), 1000, np.uint16)).save(tmp_path / f"{i:06d}.png")
    finally:
        writer.release()
    return path


def test_video_to_scene(tmp_path):
    path = recording(tmp_path)
    out = tmp_path / "output"
    main(
        [
            "video",
            str(path),
            "-o",
            str(out),
            "--backend",
            "components",
            "--sensor-dir",
            str(tmp_path),
            "--intrinsics",
            "350",
            "350",
            "175",
            "119",
            "--up",
            "0",
            "-1",
            "0",
            "--camera-height",
            ".2",
            "--min-motion",
            ".02",
            "--tabletop",
            "--resolution",
            "40",
            "--cache",
            str(tmp_path / "cache"),
        ]
    )
    scene = rv.Scene.load(out)
    assert len(scene.nodes) == 2
    assert all(n.visual and abs(n.translation[2]) < 0.001 for n in scene.nodes)
    np.testing.assert_allclose(
        sorted(n.translation[0] for n in scene.nodes), [-0.28, 0.165], atol=0.025
    )
    assert scene.evidence["scale_source"] == "depth"
    doc = json.loads((out / "cameras.json").read_text())
    assert doc["frame_indices"] == list(range(6))
    assert doc["world_from_first"][2][3] == 0.2
    assert len(list((out / "masks").glob("*.png"))) == 12
    assert json.loads((out / "validation.json").read_text())["ok"]
    assert (out / "preview.mp4").stat().st_size > 1024
    with pytest.raises(ValueError, match="new scene"):
        rv.video_scene(path, out)
    with pytest.raises(ValueError, match="baseline"):
        rv.video_scene(path, tmp_path / "bad", baseline=0.03, sensor_dir=tmp_path)


def test_support_plane_and_late_track():
    k = (320, 320, 159.5, 119.5)
    rgb = np.full((240, 320, 3), 100, np.uint8)
    depth = np.ones((240, 320))
    mask = np.zeros((240, 320), bool)
    mask[175:205, :] = True
    y = np.indices(mask.shape)[0]
    depth[mask] = 0.2 * 320 / (y[mask] - 119.5)
    surface = rv.Instance("table", 1, mask)
    first = rv.Frame(rgb, k, depth=depth)
    table = rv.Track("table", {0: surface, 1: surface, 2: surface})
    assert _support_height(first, [table], (0, -1, 0)) == pytest.approx(0.2)
    views = []
    poses = []
    a = rv.Track("early")
    b = rv.Track("late")
    for i in range(4):
        frame = rv.Frame(rgb, k, depth=np.ones((240, 320)))
        views.append(rv.Keyframe(i, frame, 0, 1))
        pose = np.eye(4)
        pose[0, 3] = i * 0.05
        poses.append(pose)
        m = np.zeros_like(mask)
        m[90:170, 65 + 16 * i : 135 + 16 * i] = True
        a.observations[i] = rv.Instance("box", 1, m)
        if i:
            b.observations[i] = a.observations[i]
    scene = rv.assemble(
        views,
        [table, a, b],
        rv.Registration(poses, (), "depth"),
        up=(0, -1, 0),
        budget=0,
        resolution=40,
    )
    assert scene.evidence["rejected_tracks"]["table"] == "reference_surface"
    assert len(scene.nodes) == 2
    np.testing.assert_allclose(scene.nodes[0].translation, scene.nodes[1].translation, atol=0.012)
    assert not rv.validate(scene)["ok"]

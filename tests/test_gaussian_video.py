"""Video reconstruction contracts independent of a CUDA device or checkpoint."""

from pathlib import Path

import numpy as np
import pytest

from robovision.__main__ import main
from robovision.gaussian_video import keyframes, seeds, write_scene
from robovision.registration import Frame
from robovision.rgbmap import Sweep


def scene():
    poses = np.stack([np.eye(4)] * 3)
    frames = []
    for i, pose in enumerate(poses):
        pose[0, 3] = i
        frames.append(
            Frame(
                np.full((12, 16, 3), i * 75, dtype=np.uint8),
                (24, 20, 7.5, 5.5),
                depth=np.ones((12, 16)),
            )
        )
    return Sweep(tuple(frames), poses)


def test_sample_each_camera_and_embed_path(tmp_path):
    sweep = scene()
    xyz, rgb, radii = seeds(sweep, 150)
    assert xyz.shape == (150, 3)
    for i, points in enumerate(xyz.reshape(3, 50, 3)):
        assert np.all(abs(points[:, 0] - i) < 0.4)
        np.testing.assert_allclose(rgb[i * 50 : (i + 1) * 50], i * 75 / 255)
    np.testing.assert_allclose(radii, 1 / np.sqrt(480))
    data = np.zeros((150, 14), np.float32)
    data[:, :3] = xyz
    data[:, 10] = 1
    path = tmp_path / "test.ply"
    write_scene(path, data, sweep, [1, 9, 19])
    header, binary = path.read_bytes().split(b"end_header\n")
    assert header.count(b"comment robovision_view ") == 3
    assert b"comment robovision_view 19 24 20 7.5 5.5 2 0 0 0 0 0 1" in header
    assert len(binary) == 150 * 56 + 128
    assert np.frombuffer(binary[-28:-20], dtype="<u4").tolist() == [16, 12]
    with pytest.raises(FileExistsError):
        write_scene(path, data, sweep, [1, 9, 19])
    data[1, 0] = np.nan
    with pytest.raises(ValueError, match="converge"):
        write_scene(tmp_path / "bad.ply", data, sweep, [1, 9, 19])


def test_clip_sampling_covers_end_and_rejects_duplicates(tmp_path):
    av = pytest.importorskip("av")
    for still in (False, True):
        path = tmp_path / f"video-{still}.mp4"
        with av.open(str(path), "w") as out:
            stream = out.add_stream("mpeg4", rate=20)
            stream.width = 96
            stream.height = 64
            for i in range(40):
                pixels = np.full((64, 96, 3), 100 if still else i * 5, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                out.mux(stream.encode(frame))
            out.mux(stream.encode())
        if still:
            with pytest.raises(ValueError, match="distinct"):
                keyframes(path, 5)
        else:
            ids, images = keyframes(path, 5)
            assert len(ids) == 5 and ids[0] < 8 and ids[-1] >= 32
            assert all(im.size == (96, 64) for im in images)


def test_cli(monkeypatch):
    from robovision import gaussian_video

    seen = {}
    monkeypatch.setattr(gaussian_video, "reconstruct", lambda **kwargs: seen.update(kwargs))
    main(["gaussian-video", "desk.mp4", "--views", "7", "--steps", "30", "-o", "scene.ply"])
    assert seen == {
        "source": Path("desk.mp4"),
        "views": 7,
        "model_dir": Path("build/room-model"),
        "steps": 30,
        "budget": 300000,
        "output": Path("scene.ply"),
    }

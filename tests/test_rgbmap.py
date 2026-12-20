import json

import numpy as np
import pytest
from PIL import Image

from robovision import rgbmap
from robovision.__main__ import main
from robovision.recording import Recording
from robovision.registration import Frame
from robovision.world import World, reconstruct


def sweep():
    rgb = np.zeros((40, 48, 3), np.uint8)
    frames = tuple(Frame(rgb, (f, f, 24, 20), depth=np.ones((40, 48))) for f in (60, 65))
    poses = np.stack([np.eye(4), np.eye(4)])
    poses[1, 0, 3] = 0.1
    return rgbmap.Sweep(frames, poses)


def test_scaled_map_is_reproducible_from_recording(tmp_path, monkeypatch, capsys):
    take = sweep()
    photos = []
    for i, f in enumerate(take.frames):
        p = tmp_path / f"photo-{i}.png"
        Image.fromarray(f.rgb).save(p)
        photos.append(str(p))
    monkeypatch.setattr(rgbmap, "MultiView", lambda *_: lambda photos, intrinsics: take)
    out = tmp_path / "room"
    main(["room", *photos, "--model-dir", "unused", "--anchor", "18", "18", "2", "-o", str(out)])
    result = json.loads(capsys.readouterr().out)
    scan = Recording.load(out)
    assert scan.id == result["recording"]
    assert scan.data["frames"][1]["intrinsics"] == [65, 65, 24, 20]
    assert scan.data["frames"][1]["world_from_camera"][0][3] == pytest.approx(0.2)
    assert take.poses[1, 0, 3] == 0.1
    reconstruct(out, tmp_path / "again", voxel=0.01)
    world = World.load(out / "map")
    np.testing.assert_allclose(world.xyz, World.load(tmp_path / "again").xyz)
    np.testing.assert_allclose(world.xyz[:, 2], 2)
    with pytest.raises(ValueError, match="new output"):
        rgbmap.run(photos, out, model_dir="unused")


def test_bad_camera_and_empty_scan():
    take = sweep()
    poses = take.poses.copy()
    poses[0, 0, 3] = 2
    with pytest.raises(ValueError, match="origin"):
        rgbmap.Sweep(take.frames, poses)
    with pytest.raises(ValueError, match="matching"):
        rgbmap.Sweep(take.frames[1:], poses)
    with pytest.raises(ValueError, match="valid first-frame"):
        rgbmap.run(
            [Image.fromarray(f.rgb) for f in take.frames],
            "unused",
            model_dir="unused",
            anchor=(-1, 1, 1),
        )


def test_video_indices_and_timing(monkeypatch):
    pytest.importorskip("cv2")
    from robovision import video

    def frames(path, timing):
        a = np.random.default_rng(12).integers(0, 256, (128, 192, 3), dtype=np.uint8)
        for i in range(10):
            timing.append((i / 30, 30))
            yield np.roll(a, i * 5, axis=1)

    monkeypatch.setattr(video, "decode", frames)
    photos, size, ids, timing = rgbmap.inputs(["test.avi"], 3, 2)
    assert ids == [0, 2, 4]
    assert size == (192, 128) and len(photos) == 3
    assert timing[4][0] == 4 / 30

import os

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import robovision as rv
from robovision.pose import _cameras


def test_predict_relative_motion_from_camera_centers():
    orientations = Rotation.from_euler("y", [[90], [110], [160]], degrees=True)
    centers = np.array([[1, 2, 3], [1, 2, 7], [2, 3, 9]])
    data = np.column_stack([centers, orientations.as_quat(), np.full((3, 2), np.pi / 2)])
    poses, k = _cameras(data, (360, 640), baseline=0.2)
    assert np.allclose(k, [[320, 180, 320, 180]] * 3)
    assert np.array_equal(poses[0], np.eye(4))
    assert np.allclose(np.linalg.norm(poses[1, :3, 3]), 0.2)
    world = np.array([4, 5, 7])
    expected = orientations.inv().apply(world - centers) * 0.05
    assert np.allclose(poses[:, :3, :3] @ expected[0] + poses[:, :3, 3], expected)
    unscaled, _ = _cameras(data, (360, 640))
    assert np.linalg.norm(unscaled[1, :3, 3]) == pytest.approx(4.0)
    for invalid in [0, -0.1, np.inf]:
        with pytest.raises(ValueError, match="baseline"):
            _cameras(data, (360, 640), baseline=invalid)
    data[1, :3] = data[0, :3]
    with pytest.raises(ValueError, match="motion"):
        _cameras(data, (360, 640), baseline=0.25)
    data[1, 7] = 0
    with pytest.raises(ValueError, match="prediction"):
        _cameras(data, (360, 640))


def test_camera_weights_and_invalid_input(tmp_path):
    with pytest.raises(ValueError, match="base or small"):
        rv.CameraMotion(model="other")
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    (tmp_path / "model.safetensors").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="pinned"):
        rv.CameraMotion(model_dir=tmp_path)
    model = object.__new__(rv.CameraMotion)
    rgb = np.zeros((48, 64, 3), np.uint8)
    for frames in [[rgb] * 2, [rgb] * 33, [rgb, rgb, rgb[:40]]]:
        with pytest.raises(ValueError, match="3 to 32"):
            model(frames)


@pytest.mark.skipif(not os.getenv("RV_POSE_DIR"), reason="Local DA3 Base weights required")
def test_camera_model_on_rgb_frames():
    from pathlib import Path

    directory = Path(__file__).resolve().parents[1] / "examples" / "images"
    image = rv.Frame.capture(directory / "desk" / "rgb.png").rgb
    images = [np.roll(image, i, axis=1) for i in (0, 8, 16)]
    motion = rv.CameraMotion(
        model_dir=os.getenv("RV_POSE_DIR"), device=os.getenv("ROBOVISION_DEVICE", "cpu")
    )
    frames, alignment = motion(images, baseline=0.05)
    assert len(frames) == len(alignment.poses) == 3
    assert np.array_equal(frames[2].rgb, images[2])
    assert np.linalg.norm(alignment.poses[1][:3, 3]) == pytest.approx(0.05)
    assert alignment.scale_source == "baseline"
    assert np.isfinite(frames[2].intrinsics).all()
    assert np.allclose(np.linalg.det(np.stack(alignment.poses)[:, :3, :3]), 1.0)


def test_arbitrary_coordinates_cannot_silently_become_metres():
    from robovision.registration import Registration

    raw = Registration((np.eye(4), np.eye(4)), (), "arbitrary")
    image = np.zeros((16, 16, 3), np.uint8)
    frame = rv.Frame(image, (16, 16, 8, 8), np.ones((16, 16), bool))
    with pytest.raises(ValueError, match="measured baseline"):
        rv.fuse([frame, frame], alignment=raw)

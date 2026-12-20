import numpy as np
import pytest

from robovision.recording import Writer
from robovision.registration import Frame
from robovision.world import World, reconstruct, refine_depths

K = (10, 10, 4, 4)
RGB = np.zeros((9, 9, 3), np.uint8)
POSE = np.eye(4)


def point(x, z):
    a = np.zeros(RGB.shape[:2])
    a[4, x] = z
    return a


def test_revisit_and_visibility(tmp_path):
    world = World()
    target = point(4, 1)
    world.update(RGB, target, K, POSE, masks={"cup": target})
    world.update(RGB, point(4, 0.5), K, POSE)
    assert len(world.xyz) == 2
    assert world.objects["cup"]["last_seen"] == 0
    assert world.render(K, POSE, target.shape)[4, 4] == 0.5
    world.save(tmp_path / "map")
    world = World.load(tmp_path / "map")
    pose = POSE.copy()
    pose[0, 3] = 0.1
    assert world.render(K, pose, target.shape, radius=0)[4, 3] == 1
    assert np.isinf(world.render(K, pose, target.shape, radius=0)[4, 4])
    removed = world.update(RGB + 100, target, K, POSE, masks={"cup": target})
    assert removed == 1
    assert world.objects["cup"]["observations"] == 2
    assert world.views.tolist() == [2]
    np.testing.assert_allclose(world.rgb, 50)


def test_moving_track_retires_previous_layer():
    world = World()
    for i in [2, 6]:
        mask = point(i, 1)
        world.update(RGB, mask, K, POSE, masks={"box": mask}, moving=True)
    assert world.owners.tolist() == [1]
    np.testing.assert_allclose(world.xyz, [[0.2, 0, 1]])
    assert world.objects["box"]["last_seen"] == 1


def test_bad_input_does_not_advance_memory():
    world = World()
    for depth, pose in [(point(4, np.nan), POSE), (point(4, 1), -POSE)]:
        with pytest.raises(ValueError):
            world.update(RGB, depth, K, pose)
    assert world.frames == 0


def test_recording_and_checksum(tmp_path):
    w = Writer(tmp_path, "scan")
    for i in range(2):
        w.frame(i, RGB, depth=point(4, 1), pose=POSE)
    w.finish(entities={}, calibration={"intrinsics": K}, fps=10)
    report = reconstruct(tmp_path, tmp_path / "out")
    assert report["cells"] == 1
    assert report["frames"] == 2
    assert (tmp_path / "out" / "world.ply").read_bytes().startswith(b"ply\n")
    (tmp_path / w.frames[-1]["depth_m"]).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        reconstruct(tmp_path, tmp_path / "second")
    assert not (tmp_path / "second").exists()


def test_calibrated_rgb_scale_and_zero_baseline():
    pytest.importorskip("cv2")
    image = np.random.default_rng(4).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    frames = [
        Frame(np.roll(image, x, axis=1), (300, 300, 159.5, 119.5), depth=np.full((240, 320), 1.4))
        for x in (0, 12)
    ]
    pose = POSE.copy()
    pose[0, 3] = -0.04
    for d, stats in refine_depths(frames, [POSE, pose]):
        assert np.median(d) == pytest.approx(1, abs=0.01)
        assert stats["samples"] >= 12
    for d, stats in refine_depths(frames, [POSE, POSE]):
        assert stats["samples"] == 0
        np.testing.assert_allclose(d, 1.4)


@pytest.mark.parametrize("source,baseline", [("estimated", 0.2), ("sensor", 0.1)])
def test_anchor_only_rescales_estimated_trajectory(tmp_path, source, baseline):
    w = Writer(tmp_path, "scan")
    for i in range(2):
        pose = POSE.copy()
        pose[0, 3] = 0.1 * i
        w.frame(i, RGB, depth=point(4, 1), pose=pose)
    w.finish(entities={}, calibration={"intrinsics": K, "scale_source": source}, fps=10)
    reconstruct(tmp_path, tmp_path / "out", anchor=[4, 4, 2.0])
    world = World.load(tmp_path / "out")
    np.testing.assert_allclose(world.xyz[:, 2], 2)
    assert np.ptp(world.xyz[:, 0]) == pytest.approx(baseline)

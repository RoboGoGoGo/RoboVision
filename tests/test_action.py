import numpy as np
import pytest

import robovision as rv
from robovision.__main__ import main

cv = pytest.importorskip("cv2")


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "motion.avi"
    stream = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 20, (200, 144))
    if not stream.isOpened():
        pytest.skip("Need MJPEG support")
    for i, x in enumerate([45, 45, 45, 50, 55, 60, 65, 70, 75, 75]):
        rgb = np.full((144, 200, 3), 245, np.uint8)
        rgb[48:86, x : x + 42] = [40, 50, 210]
        stream.write(rgb)
        depth = np.full(rgb.shape[:2], 1000, np.uint16)
        depth[48:86, x : x + 42] = 900
        np.save(tmp_path / f"{i:06d}.npy", depth)
    stream.release()
    return path


def test_action_snapshot(clip, tmp_path):
    root = tmp_path / "take"
    main(
        [
            "record",
            str(clip),
            "-o",
            str(root),
            "--backend",
            "components",
            "--snapshot",
            "--sensor-dir",
            str(tmp_path),
            "--intrinsics",
            "300",
            "300",
            "100",
            "72",
            "--up",
            "0",
            "0",
            "-1",
            "--camera-height",
            "1",
            "--stride",
            "2",
        ]
    )
    take = rv.Recording.load(root)
    assert len(take.data["entities"]) == 1
    samples = take.data["frames"]
    key = take.scene().nodes[0].name
    assert [r["frame"] for r in samples] == [0, 2, 4, 6, 8]
    assert samples[2]["time_s"] == pytest.approx(0.2)
    positions = np.array([r["objects"][key]["surface_world_m"] for r in samples])
    assert positions[-1, 0] - positions[0, 0] == pytest.approx(0.09, abs=0.004)
    assert positions[0, 2] == pytest.approx(0.1)
    assert np.linalg.norm(positions[1] - positions[0]) < 0.001
    rv.export_assets(root, tmp_path / "asset.ggg")
    rv.export_scenario(root, tmp_path / "room")


def test_action_with_no_depth(clip, tmp_path):
    root = tmp_path / "take"
    rv.record_actions(clip, root, backend="components", fps=10)
    take = rv.Recording.load(root)
    assert take.data["clock"] == "supplied_fps"
    assert take.data["frames"][-1]["time_s"] == pytest.approx(0.9)
    with pytest.raises(ValueError, match="no reconstructed"):
        rv.export_scenario(root, tmp_path / "room")
    assert not (tmp_path / "room").exists()
    with pytest.raises(ValueError, match="stride"):
        rv.record_actions(clip, tmp_path / "bad", backend="components", stride=0)
    assert not (tmp_path / "bad").exists()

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


def test_observations_and_control_alignment(clip, tmp_path):
    import json

    take = tmp_path / "take"
    rv.record_actions(clip, take, backend="components", stride=2)
    plain = tmp_path / "observed"
    main(["demonstration", str(take), "-o", str(plain), "--instruction", "Move the block right"])
    episode = rv.Episode(plain)
    assert all(not row["action_valid"] and row["actions"] is None for row in episode.steps)
    assert episode.steps[-1]["dt_s"] is None
    with pytest.raises(ValueError, match="no robot action"):
        next(episode.training_windows())
    rows = [{"frame": i, "state": [i / 100]} for i in range(0, 10, 2)]
    for row in rows[:-1]:
        row.update(next_frame=row["frame"] + 2, actions=[[row["frame"]], [row["frame"] + 1]])
    controls = {
        "recording": rv.Recording.load(take).id,
        "controller": "test",
        "source": "simulation",
        "state_names": ["x_m"],
        "action_names": ["fx_N"],
        "commands_per_step": 2,
        "samples": rows,
    }
    path = tmp_path / "commands.json"
    path.write_text(json.dumps(controls))
    target = tmp_path / "actions"
    rv.export_demonstration(take, target, instruction="move", controls=path)
    episode = rv.Episode(target)
    assert not episode.steps[-1]["action_valid"]
    batch = list(episode.training_windows(2))
    assert len(batch) == 3 and batch[0]["rgb"].shape == (144, 200, 3)
    assert batch[-1]["frame"] == 4 and batch[-1]["state"][0] == 0.04
    np.testing.assert_array_equal(batch[-1]["actions"][:, 0], [4, 5, 6, 7])
    rows[0]["next_frame"] = 3
    with pytest.raises(ValueError, match="next retained"):
        rv.export_demonstration(take, tmp_path / "bad", instruction="move", controls=controls)
    rows[0]["next_frame"] = 2
    rows[1]["state"] = [float("nan")]
    with pytest.raises(ValueError, match="finite"):
        rv.export_demonstration(take, tmp_path / "bad", instruction="move", controls=controls)
    controls["recording"] = "incorrect"
    with pytest.raises(ValueError, match="another recording"):
        rv.export_demonstration(take, tmp_path / "bad", instruction="move", controls=controls)
    (target / episode.steps[0]["rgb"]).write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        next(episode.training_windows())


def test_direct_video_can_keep_recording(tmp_path, clip):
    saved = tmp_path / "reusable"
    out = tmp_path / "dataset"
    main(
        [
            "demonstration",
            str(clip),
            "--backend",
            "components",
            "--instruction",
            "move",
            "--keep-recording",
            str(saved),
            "-o",
            str(out),
        ]
    )
    assert rv.Episode(out).info["recording"] == rv.Recording.load(saved).id


def test_known_layout_keeps_tracks_separate(clip, tmp_path):
    import roboassets as ra

    camera = rv.Camera((300, 300, 100, 72), (0, -1, 0), 0.481)
    # The fixture and the automatic detection would share an ID without namespacing.
    node = rv.Node(
        "object_001",
        "cabinet",
        ra.ggg.dumps(ra.storage(drawers=1), inline=True),
        (0, 1.182, 0),
        role="container",
    )
    rv.Scene(camera, (node,)).save(tmp_path / "layout")
    target = tmp_path / "take"
    main(
        [
            "record",
            str(clip),
            "--layout",
            str(tmp_path / "layout"),
            "--sensor-dir",
            str(tmp_path),
            "--backend",
            "components",
            "-o",
            str(target),
        ]
    )
    take = rv.Recording.load(target)
    assert take.data["calibration"]["fixed_camera"]
    assert set(take.data["entities"]) == {"object_001", "track_object_001"}
    main(
        [
            "graph",
            str(target),
            "--link",
            "object_001.drawer_0_panel=track_object_001",
            "-o",
            str(tmp_path / "graph"),
        ]
    )
    obs = rv.SceneGraph.load(tmp_path / "graph", target).at(0)["observations"]
    assert obs["object_001"]["q"] == pytest.approx(0, abs=0.003)
    with pytest.raises(ValueError, match="fixed camera"):
        rv.record_actions(clip, tmp_path / "bad", layout=tmp_path / "layout", snapshot=True)


def test_panning_does_not_create_carry(tmp_path):
    rng = np.random.default_rng(41)
    bg = rng.integers(0, 180, (180, 320, 3), np.uint8)
    video = tmp_path / "pan.avi"
    stream = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"MJPG"), 20, (320, 180))
    if not stream.isOpened():
        pytest.skip("Need MJPEG")
    for i in range(7):
        image = bg.copy()
        image[48:80, 60:84] = 235
        image[48:80, 84:108] = 210
        stream.write(np.roll(image, i * 5, axis=1))
    stream.release()

    class Detector:
        def __init__(self):
            self.index = 0

        def batch(self, images, **kwargs):
            batch = []
            for rgb in images:
                items = []
                for label, x in (("hand", 60), ("cup", 84)):
                    mask = np.zeros(rgb.shape[:2], bool)
                    left = x + self.index * 5
                    mask[48:80, left : left + 24] = True
                    items.append(rv.Instance(label, 0.95, mask))
                batch.append(items)
                self.index += 1
            return batch

    for enabled in (False, True):
        root = tmp_path / str(enabled)
        rv.record_actions(video, root, detector=Detector(), stabilize=enabled)
        graph = rv.build_graph(root)
        events = [e["event"] for e in graph.data["events"]]
        assert "contact_candidate" in events
        assert ("carry_candidate" in events) is not enabled
        if enabled:
            assert graph.at(6)["stabilization"]["status"] == "tracked"
            obs = graph.at(6)["observations"]["object_001"]
            assert obs["center_px"][0] - obs["stabilized_px"][0] == pytest.approx(30, abs=0.5)


def test_retrack_keeps_source_clock_and_masks(tmp_path, clip):
    src = tmp_path / "take"
    dst = tmp_path / "new"
    rv.record_actions(clip, src, backend="components", stride=2, sensor_dir=tmp_path)
    main(["retrack", str(src), "-o", str(dst), "--max-gap", "8"])
    old, new = map(rv.Recording.load, (src, dst))
    assert new.data["source_recording"] == old.id
    assert new.id != old.id and old.data["clock"] == new.data["clock"]
    for before, after in zip(old.data["frames"], new.data["frames"], strict=True):
        assert (before["frame"], before["time_s"]) == (after["frame"], after["time_s"])
        for field in ("rgb", "depth_m"):
            assert old.read(before[field]) == new.read(after[field])
        for obj in after["objects"].values():
            assert old.read(before["objects"][obj["source_track"]]["mask"]) == new.read(obj["mask"])
    (src / old.data["frames"][0]["rgb"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        rv.retrack(src, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()

"""The training release preserves all actions without inventing a terminal target."""

from pathlib import Path

import numpy as np
import pytest

import robovision as rv
from robovision.panda_bench import Payload
from robovision.panda_data import _metadata, _schedule
from robovision.recording import _digest, encode

vla = pytest.importorskip("roboscenario.vla")
pytest.importorskip("trimesh")
pytest.importorskip("cv2")


@pytest.fixture
def recording(tmp_path):
    """A real payload and synthetic synchronized signals. No physics engine required."""
    root = tmp_path / "recording"
    box = Path(__file__).resolve().parents[1] / "examples/images/box"
    rv.export_box(
        box / "sugar.png",
        root / "payload",
        mask=box / "mask.png",
        longest=0.176,
        intrinsics=(1066.778, 1067.487, 312.9869, 241.3109),
    )
    schedule = _schedule(42, 1, 0, 1)
    doc = _metadata(Payload.load(root / "payload"), schedule, 64)
    episodes = doc["episodes"] = {}
    t = np.arange(93, dtype=float)
    (root / "trajectories").mkdir()
    for n, group in enumerate(vla._groups(schedule, 8)):
        for key, row in group.items():
            passed = not row["control"] and row["goal"] != "orange"
            row.update(
                status="success" if passed else "failure",
                measurements={"success": passed},
                start=str(n) * 64,
                view_start=str(n) * 64,
                sha256="a" * 64,
                evaluation_sha256="b" * 64,
                trajectory_sha256="c" * 64,
            )
            if passed and n == 0:
                dest = root / "trajectories" / (key + ".npz")
                rgb = np.zeros((93, 2, 64, 64, 3), np.uint8)
                rgb[:, 0, :, :, 0] = t[:, None, None] * 2
                rgb[:, 1, :, :, 1] = 201
                np.savez_compressed(
                    dest,
                    time=t / 25,
                    rgb=rgb,
                    action=np.tile(t[:-1, None], (1, 4)),
                    **{k: np.tile(t[:, None], (1, w)) for k, w in vla.PROPRIO.items()},
                )
                row["trajectory_sha256"] = _digest(dest.read_bytes())
            episodes[key] = row
    (root / "manifest.json").write_bytes(encode(doc))
    return root


def test_duplicate_layouts_rejected_before_export(recording, tmp_path):
    with pytest.raises(ValueError, match="Repeated layouts"):
        rv.export_panda_lerobot([recording, recording], tmp_path / "bad")


def test_training_only_round_trip(recording, tmp_path):
    pytest.importorskip("lerobot.configs.video")
    sdk = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    root = tmp_path / "dataset"
    summary = rv.export_panda_lerobot(recording, root)
    assert summary["episodes"] == 2 and summary["frames"] == 184
    with pytest.raises(ValueError, match="new output"):
        rv.export_panda_lerobot(recording, root)
    source = rv.LeRobotSource(root)
    assert [item["key"] for item in source.panda["episodes"]] == [
        "layout-42-blue",
        "layout-42-still",
    ]
    first, second = source.cameras
    official = sdk.LeRobotDataset("local/robovision-panda", root=root, video_backend="pyav")
    assert len(official) == 184
    assert bool(official[91]["next.done"]) and not bool(official[92]["next.done"])
    assert official[183]["task"] == "Keep still."
    assert round(float(official[183][first][0, 0, 0]) * 255) == 182
    episode = source.episode(1)
    samples = list(episode.training_windows(8))
    assert len(samples) == 85
    assert samples[-1]["actions"][-1, 0] == 91
    assert samples[-1]["dt_s"][-1] == pytest.approx(0.04)
    assert samples[-1]["images"][first][0, 0, 0] == 168
    assert samples[-1]["images"][second][0, 0, 1] == 201
    assert len(list(episode.training_windows())) == 92
    source.panda["episodes"][1]["rgb_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="RGB changed"):
        list(episode.frames())
    assert episode.terminal[1][first][0, 0, 0] == 184
    assert episode.terminal[0][0] == 92
    out = tmp_path / "saved"
    with pytest.raises(ValueError, match="simulation"):
        episode.export(out, camera=first, controller="test", source="robot")
    episode.export(out, camera=first, controller="test", source="simulation")
    steps = rv.Episode(out).steps
    assert len(steps) == 93 and steps[-1]["actions"] is None
    assert steps[-2]["actions"][0][0] == 91 and steps[-1]["state"][0] == 92
    (root / "robovision/1.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="alignment"):
        source.episode(1)
    next((recording / "trajectories").glob("*-blue.npz")).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        rv.export_panda_lerobot(recording, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()

"""An offline multi-camera LeRobot v3 shard with two episodes and a blank instruction."""

import json
from pathlib import Path

import numpy as np
import pytest

import robovision as rv
from robovision.__main__ import main

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
cv = pytest.importorskip("cv2")

CAMERAS = ("observation.images.external", "observation.images.wrist")
TABLE = "data/chunk-001/file-012.parquet"
EPISODES = "meta/episodes/chunk-000/file-000.parquet"


def write_table(root, name, rows):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=3)


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "source"
    video = {"dtype": "video", "names": ["height", "width", "channel"], "shape": [32, 48, 3]}
    info = {
        "codebase_version": "v3.0",
        "total_frames": 21,
        "fps": 10,
        "features": {
            "observation.state": {"shape": [2], "names": None, "dtype": "float32"},
            "action": {"shape": [2], "names": {"motors": ["x", "y"]}, "dtype": "float32"},
            **dict.fromkeys(CAMERAS, video),
        },
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }
    episodes = []
    frames = []
    tasks = ["", "Move the cup"]
    write_table(
        root,
        "meta/tasks.parquet",
        [{"task_index": i, "__index_level_0__": s} for i, s in enumerate(tasks)],
    )
    (root / "meta/info.json").write_text(json.dumps(info))
    for i, task in enumerate(tasks):
        start = 11 + 5 * i
        row = {
            "episode_index": i + 2,
            "dataset_from_index": start,
            "dataset_to_index": start + 5,
            "data/chunk_index": 1,
            "data/file_index": 12,
            "tasks": [task],
            "length": 5,
        }
        for j, key in enumerate(CAMERAS):
            pre = f"videos/{key}/"
            row.update(
                {
                    pre + "chunk_index": 2,
                    pre + "file_index": 4,
                    pre + "from_timestamp": (5 * i + j) / 10,
                    pre + "to_timestamp": (5 * i + j + 5) / 10,
                }
            )
        episodes.append(row)
        for k in range(5):
            frames.append(
                {
                    "index": start + k,
                    "episode_index": i + 2,
                    "frame_index": k,
                    "task_index": i,
                    "timestamp": k / 10,
                    "next.done": k == 4,
                    "action": [float(start + k), -1.0],
                    "observation.state": [10.0 * i, float(k)],
                }
            )
    write_table(root, EPISODES, episodes)
    write_table(root, TABLE, frames)
    for j, key in enumerate(CAMERAS):
        path = root / info["video_path"].format(video_key=key, chunk_index=2, file_index=4)
        path.parent.mkdir(parents=True)
        writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), 10.0, (48, 32))
        if not writer.isOpened():
            pytest.skip("MP4 encoder unavailable")
        for t in range(10 + j):
            rgb = np.full((32, 48, 3), [20 * (t - j) + 20, 120 * j, 80], np.uint8)
            writer.write(cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
        writer.release()
    return root


def test_multi_camera_windows_and_standalone_episode(release, tmp_path, capsys):
    source = rv.LeRobotSource(release)
    assert source.episodes == (2, 3)
    assert source.labeled_episodes == (3,)
    assert source.cameras == CAMERAS
    assert source.action_names == ("x", "y")
    assert source.state_names == ("observation.state[0]", "observation.state[1]")
    main(["lerobot", str(release)])
    assert json.loads(capsys.readouterr().out)["frames"] == 10
    episode = source.episode(3)
    rows = list(episode.training_windows(2))
    assert [r["frame"] for r in rows] == [0, 1, 2]
    for i, row in enumerate(rows):
        assert row["instruction"] == "Move the cup"
        assert np.allclose(row["state"], [10, i])
        assert np.allclose(row["actions"], [[16 + i, -1], [17 + i, -1]])
        assert np.allclose(row["dt_s"], [0.1, 0.1])
        for j, name in enumerate(CAMERAS):
            assert np.allclose(row["images"][name][12, 12], [120 + 20 * i, 120 * j, 80], atol=6)
    out = tmp_path / "saved"
    main(
        [
            "lerobot",
            str(release),
            "--episode",
            "3",
            "--camera",
            CAMERAS[0],
            "--controller",
            "test",
            "--source",
            "simulation",
            "-o",
            str(out),
        ]
    )
    saved = rv.Episode(out)
    assert saved.info["calibration"]["source"]["episode_index"] == 3
    assert saved.info["controls"]["source"] == "simulation"
    assert saved.steps[-1]["actions"] is None
    for a, b in zip(rows, saved.training_windows(2), strict=True):
        for key in ("rgb", "actions", "state", "dt_s"):
            assert np.array_equal(a[key], b[key])


def test_blank_or_bad_task(release):
    source = rv.LeRobotSource(release)
    assert not source.episode(2).instruction
    with pytest.raises(ValueError, match="no instruction"):
        next(source.episode(2).training_windows())
    first = next(
        source.episode(2).training_windows(instruction="Verified instruction", cameras=[CAMERAS[1]])
    )
    assert first["instruction"] == "Verified instruction" and list(first["images"]) == [CAMERAS[1]]
    with pytest.raises(ValueError, match="Unknown episode"):
        source.episode(42)
    with pytest.raises(ValueError, match="Unknown RGB"):
        next(source.episode(2).frames("camera"))
    with pytest.raises(ValueError, match="horizon"):
        next(source.episode(3).training_windows(0))


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("episode_index", 3, "episode_index"),
        ("frame_index", 4, "frame_index"),
        ("task_index", 1, "single known task"),
        ("timestamp", 0.5, "Timestamps"),
        ("action", [0.0, float("nan")], "Non-finite"),
        ("next.done", True, "terminal"),
    ],
)
def test_reject_misaligned_or_corrupt_command_rows(release, key, value, message):
    rows = pq.read_table(release / TABLE).to_pylist()
    rows[1][key] = value
    write_table(release, TABLE, rows)
    with pytest.raises(ValueError, match=message):
        rv.LeRobotSource(release).episode(2)


def test_video_times_and_unsafe_paths(release):
    rows = pq.read_table(release / EPISODES).to_pylist()
    rows[0]["videos/" + CAMERAS[0] + "/from_timestamp"] = 0.1
    write_table(release, EPISODES, rows)
    with pytest.raises(ValueError, match="Video timestamps"):
        next(rv.LeRobotSource(release).episode(2).frames())
    path = Path(release, "meta/info.json")
    info = json.loads(path.read_text())
    info["data_path"] = "../unrelated.parquet"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="escapes"):
        rv.LeRobotSource(release).episode(3)
    info["codebase_version"] = "v2.1"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="v3"):
        rv.LeRobotSource(release)


def test_studio_index_uses_observed_successors(release):
    import gzip
    import runpy

    script = Path(__file__).resolve().parents[1] / "studio/scripts/prepare_episodes.py"
    runpy.run_path(str(script))["prepare"](release)
    index = release / ".robovision"
    rows = json.loads((index / "index.json").read_bytes())["episodes"]
    assert [row["index"] for row in rows] == [2, 3]
    for row in rows:
        signals = json.loads(gzip.decompress((index / f"{row['index']}.json.gz").read_bytes()))
        assert len(signals["states"]) == row["steps"] == 5
        assert len(signals["actions"]) == 4
        assert [s["name"] for s in row["streams"]] == list(CAMERAS)

"""Verify calibrated re-fusion, fixed probes and retry accounting without ML."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from robovision import hybrid, rescan
from robovision.recording import Writer
from robovision.registration import Frame
from robovision.rgbmap import Sweep


@pytest.fixture
def loop(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import rescan_pick

    return rescan_pick


def sweep():
    poses = np.stack([np.eye(4)] * 5)
    poses[:, 0, 3] = [0, 0.02, 0.04, 0.06, 0.15]
    frames = tuple(
        Frame(np.full((48, 64, 3), 120, np.uint8), (50, 50, 32, 24), depth=np.full((48, 64), 0.9))
        for _ in poses
    )
    return Sweep(frames, poses)


def scan(labels, frames=(0, 1, 2)):
    objects = [
        {
            "id": i,
            "box": {"center": [0, 0, -1], "half": [0.1] * 3, "rotation": np.eye(3)},
            "contact": {"support": None},
        }
        for i in range(1, max(labels) + 1)
    ]
    doc = {"objects": objects, "input_frames": list(frames), "cell_m": 0.005}
    centers = np.array([[x, 0, -0.9] for x in (-0.08, -0.04, 0, 0.04, 0.08)])
    return rescan.Scan(doc, centers, np.array(labels, np.uint8), "digest")


def test_correspondence_requires_distinct_mutual_geometry():
    original = scan([1, 1, 2, 2, 0])
    swapped = scan([2, 2, 1, 1, 0])
    assert {k: v["id"] for k, v in rescan.correspond(original, swapped).items()} == {1: 2, 2: 1}
    merged = scan([1, 1, 1, 1, 0])
    assert not rescan.correspond(original, merged)
    assert not rescan.correspond(merged, original)
    assert not rescan.correspond(original, scan([0] * 5))
    swapped.centers += 1
    assert not rescan.correspond(original, swapped)


def test_rank_skips_used_cameras_and_ignores_unseen_depth():
    before = scan([1, 1, 1, 1, 0])
    data = sweep()
    ids = list(range(5))
    scores = rescan.rank(before, [1], data, ids)
    assert set(scores) == {3, 4} and scores[4] > scores[3] > 0
    for frame in data.frames[3:]:
        frame.depth.fill(0)
        frame.rgb.fill(0)
    assert scores == rescan.rank(before, [1, 1], data, ids)
    with pytest.raises(ValueError, match="first"):
        rescan.subset(data, ids, [1, 2, 3])


def test_compare_counts_losses_and_depth_agreement_at_original_probes():
    before = scan([1, 1, 1, 1, 0])
    after = scan([0, 1, 1, 1, 1], frames=range(4))
    after.doc["objects"][0]["box"]["center"][0] = 0.3
    data = sweep()

    def compare():
        return rescan.compare(before, after, data, list(range(5)))[1]["object"]

    assert compare() == {
        "samples": 125,
        "before": 4,
        "after": 4,
        "added": 1,
        "lost": 1,
        "confirmed": 1,
    }
    data.frames[3].depth.fill(0.5)
    assert compare()["confirmed"] == 0


def test_recording_roundtrip_and_source_verification(tmp_path, monkeypatch, loop):
    for required in ("skimage", "trimesh", "cv2"):
        pytest.importorskip(required)
    data = sweep()
    writer = Writer(tmp_path, "scan")
    for i, (f, p) in enumerate(zip(data.frames, data.poses, strict=True)):
        p[1, 3] = 2
        writer.frame(i, f.rgb, pose=p, depth=f.depth)
    writer.finish(entities={}, calibration={"intrinsics": list(f.intrinsics)}, fps=30)
    take, ids = rescan.recording(tmp_path)
    np.testing.assert_allclose(take.poses[0], np.eye(4))
    monkeypatch.setattr(hybrid, "track", lambda *_: [])
    path = tmp_path / "original.zip"
    rescan.build(path, rescan.subset(take, ids, ids[:3]), ids[:3], object(), resolution=48)
    output = tmp_path / "retry"
    report = loop.run(take, ids, object(), output, source=path)
    assert report["depth_verified"] and report["stop"] == "no tracks"
    assert path.read_bytes() == (output / "scan-0.zip").read_bytes()
    with pytest.raises(ValueError, match="new output"):
        loop.run(take, ids, object(), output, source=path)
    take.frames[4].depth.fill(0.2)
    rescan.read(path, take, ids)
    take.poses[1, 0, 3] += 0.01
    with pytest.raises(ValueError, match="cameras"):
        rescan.read(path, take, ids)
    take.poses[1, 0, 3] -= 0.01
    changed = replace(take.frames[1], rgb=np.zeros_like(f.rgb))
    with pytest.raises(ValueError, match="images"):
        rescan.read(path, Sweep((take.frames[0], changed, *take.frames[2:]), take.poses), ids)
    take.frames[1].depth.fill(0.2)
    with pytest.raises(ValueError, match="depth"):
        loop.run(take, ids, object(), tmp_path / "failed", source=path)
    assert not (tmp_path / "failed").exists()


def test_loop_retries_and_keeps_losses_visible(tmp_path, loop, monkeypatch):
    built = []

    def build(path, data, ids, detector):
        built.append(ids)
        path.touch()

    def read(path, data, ids):
        return scan([1, 1, 2, 2, 0] if len(built) == 1 else [0, 0, 1, 1, 0], built[-1])

    def replay(scene, bases):
        return {
            "trials": [
                {"object_id": o["id"], "arm": a, "success": len(built) > 1, "reason": "test"}
                for o in scene.doc["objects"]
                for a in loop.HOME
            ]
        }

    monkeypatch.setattr(rescan, "build", build)
    monkeypatch.setattr(rescan, "read", read)
    monkeypatch.setattr(loop, "replay", replay)
    output = tmp_path / "out"
    report = loop.run(sweep(), list(range(5)), object(), output, initial=3, rounds=2)
    assert built == [[0, 1, 2], [0, 1, 2, 4]]
    assert report["stop"] == "no rejected picks"
    rows = json.loads((output / "report.json").read_text())["rounds"][-1]["replay"]
    assert [r["status"] for r in rows] == ["unmatched"] * 2 + ["recovered"] * 2
    assert rows[-1]["original"] == 2 and rows[-1]["current"] == 1


def test_recovery_can_regress_in_later_round(loop, monkeypatch, tmp_path):
    monkeypatch.setattr(rescan, "build", lambda *args: None)
    scans = iter(scan([1, 1, 1, 1, 0], range(n)) for n in (3, 4, 5))
    monkeypatch.setattr(rescan, "read", lambda *_: next(scans))

    def replay(scene, bases):
        trials = []
        for arm in loop.HOME:
            placed = arm == "sawyer" and len(scene.doc["input_frames"]) == 4
            trials.append(
                {
                    "object_id": 1,
                    "arm": arm,
                    "success": placed,
                    "reason": "placed" if placed else "failed",
                }
            )
        return {"trials": trials}

    monkeypatch.setattr(loop, "replay", replay)
    report = loop.run(
        sweep(), list(range(5)), object(), tmp_path / "out", initial=3, rounds=2, selection="next"
    )
    first, second, third = report["rounds"]
    assert first["selected"] == 3 and second["selected"] == 4
    assert {r["status"] for r in second["replay"]} == {"rejected", "recovered"}
    assert {r["status"] for r in third["replay"]} == {"rejected"}
    assert {r["status"] for r in third["previous_replay"]} == {"regressed", "rejected"}

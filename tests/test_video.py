import json

import numpy as np
import pytest
from PIL import Image

import robovision as rv
from robovision.__main__ import main

cv = pytest.importorskip("cv2")


def sequence():
    scene = np.random.default_rng(312).integers(0, 256, (120, 192, 3), dtype=np.uint8)
    mask = np.zeros((120, 192), bool)
    mask[26:86, 34:90] = True
    return [np.roll(scene, 3 * i, axis=1) for i in range(15)], mask


def test_propagation_and_bounds():
    images, mask = sequence()
    selected = rv.keyframes(iter(images), mask, min_motion=0.04, limit=4)
    assert len(selected) == 4
    assert selected[0].index == 0
    for k in selected:
        truth = np.roll(mask, k.index * 3, axis=1)
        match = (truth & k.frame.mask).sum() / (truth | k.frame.mask).sum()
        assert match > 0.95
        assert k.consistency > 0.9
    with pytest.raises(ValueError, match="distinct"):
        rv.keyframes([images[0]] * 3, mask)
    with pytest.raises(ValueError, match="stride"):
        rv.keyframes(images, mask, stride=0)


def test_video_cli(tmp_path):
    images, mask = sequence()
    path = tmp_path / "clip.avi"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 12, (192, 120))
    if not writer.isOpened():
        pytest.skip("No MJPEG encoder")
    try:
        for image in images:
            writer.write(cv.cvtColor(image, cv.COLOR_RGB2BGR))
    finally:
        writer.release()
    output = tmp_path / "views"
    Image.fromarray(mask).save(tmp_path / "mask.png")
    main(
        [
            "keyframes",
            str(path),
            "--mask",
            str(tmp_path / "mask.png"),
            "--baseline",
            ".05",
            "--min-motion",
            ".04",
            "--limit",
            "3",
            "-o",
            str(output),
        ]
    )
    doc = json.loads((output / "views.json").read_text())
    assert len(doc["views"]) == 3 and doc["baseline_m"] == 0.05
    for row in doc["views"]:
        assert (output / row["image"]).is_file()
        assert (output / row["mask"]).is_file()


def test_recover_large_planar_step():
    from robovision.video import _recover_plane

    previous = np.random.default_rng(61).integers(0, 256, (240, 320), dtype=np.uint8)
    mask = np.zeros(previous.shape, bool)
    mask[50:180, 30:150] = True
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    recovered, score, count = _recover_plane(previous, np.roll(previous, 95, axis=1), mask, flow)
    goal = np.roll(mask, 95, axis=1)
    assert count >= 10 and score > 0.95
    assert (recovered & goal).sum() / (recovered | goal).sum() > 0.98
    with pytest.raises(ValueError, match="texture"):
        _recover_plane(previous, np.zeros_like(previous), mask, flow)


def test_lost_foreground_can_end_a_box_prefix_only_if_requested(monkeypatch):
    from robovision import video

    images, mask = sequence()
    blank = np.zeros_like(images[0])
    track = video._track

    def stop_on_blank(previous, current, mask, flow):
        if not current.any():
            raise ValueError("scene cut")
        return track(previous, current, mask, flow)

    monkeypatch.setattr(video, "_track", stop_on_blank)
    options = {"min_motion": 0.04, "plane_recoveries": []}
    with pytest.raises(ValueError, match="frame 9"):
        rv.keyframes([*images[:9], blank], mask, **options)
    with pytest.raises(ValueError, match="frame 1"):
        rv.keyframes([images[0], blank], mask, tracking_stop={}, **options)
    stop = {}
    keys = rv.keyframes([*images[:9], blank], mask, tracking_stop=stop, **options)
    assert len(keys) >= 3 and keys[-1].index < 9
    assert stop["frame"] == 9 and stop["reason"]

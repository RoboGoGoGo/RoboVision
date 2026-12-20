import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from robovision.room_learning.scans import (
    H,
    W,
    behind,
    instances,
    project,
    rays,
    records,
    transfer,
    validate,
)

K = np.array([W, H, 200, 200, 128, 96])
POSE = np.eye(4)[:3]


def test_split_by_visit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from room_scans import select

    rows = [
        {"video_id": str(i + 1), "visit_id": str(visit), "fold": fold, "sky_direction": "Up"}
        for i, (visit, fold) in enumerate(
            [
                (10, "Training"),
                (10, "Training"),
                (11, "Validation"),
                (12, "Training"),
                (12, "Validation"),
            ]
        )
    ]
    jobs = select(rows, 1, 1, 42)
    assert jobs == select(rows[::-1], 1, 1, 42)
    assert [j["video"] for j in jobs] == ["1", "3"]
    for j in jobs:
        j["sha256"] = j["video"]
    validate(jobs)
    with pytest.raises(ValueError, match="visit"):
        validate([jobs[0], {**jobs[1], "visit": "10"}])


def test_projection_boxes_and_second_surface():
    p = rays(K) * 2
    shifted = POSE.copy()
    shifted[0, 3] = 0.1
    T = transfer(POSE, shifted)
    u, v, ok = project((p[96, 128] @ T[:, :3].T + T[:, 3])[None], K)
    assert (u[0], v[0], ok[0]) == (138, 96, True)
    assert np.allclose(transfer(shifted, POSE)[:, 3], [-0.1, 0, 0])
    box = {
        "normalizedAxes": [0, 1, 0, -1, 0, 0, 0, 0, 1],
        "centroid": [0, 0, 2],
        "axesLengths": [1, 0.2, 0.4],
    }
    ids = instances(p, POSE, [box])
    assert ids[130, 128] == 1 and ids[96, 160] == 0
    depth = np.full((H // 4, W // 4), 2.0)
    result = behind(depth, POSE, K, [(p, POSE), (p * 2, POSE), (p * 1.5, POSE)])
    assert np.all(result == 3)
    assert not behind(depth, POSE, K, [(p, POSE)]).any()


def test_zipped_observations_are_separate_from_target():
    def png(data):
        stream = io.BytesIO()
        Image.fromarray(data).save(stream, "PNG")
        return stream.getvalue()

    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr("1_3dod_annotation.json", json.dumps({"data": []}))
        z.writestr("lowres_wide.traj", "".join(f"{i} 0 0 0 0 0 0\n" for i in range(13)))
        for i in range(13):
            z.writestr(f"f/lowres_wide/1_{i}.png", png(np.full((H, W, 3), i, np.uint8)))
            z.writestr(f"f/lowres_depth/1_{i}.png", png(np.full((H, W), 1000 + i * 100, np.uint16)))
            z.writestr(f"f/lowres_wide_intrinsics/1_{i}.pincam", " ".join(map(str, K)))
    with zipfile.ZipFile(stream) as z:
        sample = next(records(z, 1))
    assert sample["rgb"].max() == 0 and sample["target_rgb"].min() == 12
    assert np.allclose(sample["depth"], 1) and np.allclose(sample["target"], 2.2)
    assert not sample["rear"].any()

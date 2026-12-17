import numpy as np
import pytest

import robovision as rv
from robovision.tracking import associate, detections, sample_video

pytest.importorskip("cv2")


def pair():
    views = []
    for i in range(4):
        image = np.full((128, 192, 3), 255, np.uint8)
        if i != 1:
            image[30:70, 20:60] = [200, 0, 0]
        image[30:70, 110:150] = [0, 10, 190]
        views.append(rv.Keyframe(i, rv.Frame(image, (200, 200, 96, 64)), 0, 1))
    return views


def test_recovery_and_cache(tmp_path):
    views = pair()
    segmenter = rv.Segmenter("components")
    found = detections(views, segmenter, cache=tmp_path, namespace="components")
    assert len(list(tmp_path.glob("*.npz"))) == 2
    cached = detections(views, None, cache=tmp_path, namespace="components")
    cached[2].reverse()
    red, blue = associate(views, cached)
    assert list(red.observations) == [0, 2, 3] and red.recovered == [2]
    assert red.observations[2].mask[34, 30]
    assert len(blue.observations) == 4 and blue.recovered == []
    assert len(associate(views, found, max_gap=0)) == 3
    with pytest.raises(ValueError, match="namespace"):
        detections(views, segmenter, cache=tmp_path)


def test_empty_and_changed_instances(tmp_path):
    views = pair()
    assert associate(views, [[] for _ in views]) == []
    bad = rv.Instance("bad", 0.7, np.ones((32, 32), bool))
    with pytest.raises(ValueError, match="full-size"):
        associate(views[:1], [[bad]])
    with pytest.raises(ValueError, match="stride"):
        sample_video([], stride=0)
    with pytest.raises(ValueError, match="texture"):
        sample_video([np.zeros((180, 200, 3), np.uint8)])


def test_selected_frames():
    image = np.random.default_rng(17).integers(0, 256, (120, 192, 3), np.uint8)
    views = sample_video(
        (np.roll(image, 4 * i, axis=1) for i in range(12)), limit=4, min_motion=0.05
    )
    assert [v.index for v in views] == [0, 3, 6, 9]

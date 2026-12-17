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


def moving_samples(positions):
    for i, locations in enumerate(positions):
        rgb = np.full((128, 192, 3), 230, np.uint8)
        items = []
        for x in locations:
            mask = np.zeros(rgb.shape[:2], bool)
            mask[48:66, x : x + 16] = True
            rgb[mask] = [230, 0, 0]
            items.append(rv.Instance("cup", 0.9, mask))
        yield rv.Keyframe(i, rv.Frame.capture(rgb), 0, 1), items


def test_predict_through_occlusion():
    from robovision.tracking import assign

    samples = moving_samples([[14], [22], [30], [], [], [165, 54]])
    matches = list(assign(samples, dynamic=True))
    start = matches[0][1][0][0]
    far, near = matches[-1][1]
    assert near[0] == start and near[2]
    assert far[0] != start and not far[2]
    assert not matches[3][1] and not matches[4][1]


def test_reject_distant_reappearance():
    from robovision.tracking import assign

    samples = moving_samples([[14], [14], [], [151]])
    matches = list(assign(samples, dynamic=True))
    assert matches[-1][1][0][0] != matches[0][1][0][0]


def test_stabilization_reset_and_pan():
    from robovision.stabilization import Stabilizer
    from robovision.tracking import assign

    rng = np.random.default_rng(5)
    bg = rng.integers(0, 150, (180, 320, 3), np.uint8)
    samples = []
    for i in range(6):
        image = np.roll(bg, 6 * i, axis=1) if i != 5 else np.zeros_like(bg)
        mask = np.zeros(image.shape[:2], bool)
        mask[51:79, 70 + 6 * i : 90 + 6 * i] = True
        image[mask] = 240
        samples.append(
            (rv.Keyframe(i, rv.Frame.capture(image), 0, 1), [rv.Instance("cup", 1.0, mask)])
        )
    stab = Stabilizer()
    for i, (_, matches) in enumerate(assign(samples, dynamic=True, stabilizer=stab)):
        if i < 5:
            assert matches[0][0] == "object_001"
            np.testing.assert_allclose(stab.center((80 + 6 * i, 65)), [80, 65], atol=0.35)
        else:
            assert stab.report["status"] == "reset"
            assert stab.segment == 1


def test_no_motion_across_unregistered_frames():
    from robovision.demonstration import _changes
    from robovision.stabilization import Stabilizer
    from robovision.tracking import assign

    stab = Stabilizer()
    samples = moving_samples([[14], [14], [14]])
    names = [items[0][0] for _, items in assign(samples, dynamic=True, stabilizer=stab)]
    assert len(set(names)) == 1 and stab.segment == 2
    row = {"objects": {"cup": {"center_px": [1, 2], "stabilized_px": [3, 4]}}}
    assert _changes(row, {**row, "stabilization": stab.report}) == {
        "cup": {"delta_center_px": [0, 0]}
    }


def test_partial_mask_and_shaded_reappearance():
    from robovision.tracking import assign

    def sequence():
        for i in range(19):
            image = np.full((160, 320, 3), 240, np.uint8)
            items = []
            if i < 8 or i >= 16:
                x = 30 + i * 9
                mask = np.zeros(image.shape[:2], bool)
                mask[60:90, x : x + (16 if i in (7, 16) else 28)] = True
                image[mask] = [200, 60, 40] if i < 8 else [120, 36, 24]
                if i < 8:
                    image[60:72, x : x + (16 if i == 7 else 28)] = [120, 36, 24]
                items.append(rv.Instance("cup", 1.0, mask))
            yield rv.Keyframe(i, rv.Frame.capture(image), 0, 1), items

    matches = list(assign(sequence(), dynamic=True, max_gap=8))
    assert matches[16][1][0][0] == "object_001"
    assert matches[16][1][0][2] and not matches[17][1][0][2]

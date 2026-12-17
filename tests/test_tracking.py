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


def test_static_surface_across_camera_jump_and_similar_distractor():
    # Identical pixels and labels. The camera moves 0.40 m left and the
    # original area now contains a different red object at a different depth.
    views = []
    observations = []
    poses = []
    for i in range(3):
        rgb = np.full((120, 200, 3), 155, np.uint8)
        z = np.full(rgb.shape[:2], np.nan)
        found = []
        if i != 1:
            for start, depth in [(25, 1)] if not i else [(25, 0.65), (105, 1)]:
                mask = np.zeros_like(z, dtype=bool)
                mask[32:75, start : start + 25] = True
                z[mask] = depth
                found.append(rv.Instance("box", 0.91, mask))
        views.append(rv.Keyframe(i, rv.Frame(rgb, (200, 200, 100, 60), depth=z), 0, 1))
        pose = np.eye(4)
        pose[0, 3] = 0.2 * i
        poses.append(pose)
        observations.append(found)
    registration = rv.Registration(tuple(poses), (), "depth")
    first, other = associate(views, observations, registration=registration)
    assert first.observations[2].mask[50, 115] and first.recovered == [2]
    assert list(other.observations) == [2] and other.observations[2].mask[50, 40]
    assert len(associate(views, observations, max_gap=0, registration=registration)) == 3
    with pytest.raises(ValueError, match="one camera"):
        associate(views[:-1], observations[:-1], registration=registration)
    poses[-1][0, 0] = -1
    with pytest.raises(ValueError, match="rigid"):
        associate(views, observations, registration=registration)


def test_registered_views_without_valid_depth_keep_flow():
    from dataclasses import replace

    views = pair()
    views = [
        replace(v, frame=replace(v.frame, depth=np.zeros(v.frame.rgb.shape[:2]))) for v in views
    ]
    items = detections(views, rv.Segmenter("components"))
    reg = rv.Registration(tuple(np.eye(4) for _ in views), (), "depth")
    with_depth = associate(views, items, registration=reg)
    assert [list(t.observations) for t in with_depth] == [[0, 2, 3], [0, 1, 2, 3]]


def test_stationary_return_matches_geometry_across_camera_displacement():
    views = []
    detections = []
    poses = []
    for i in range(10):
        shift = 0 if i < 5 else 24
        rgb = np.zeros((112, 240, 3), np.uint8)
        p = np.eye(4)
        p[0, 3] = shift / 200
        poses.append(p)
        row = []
        if i < 3 or i >= 7:
            for x in [20, 115] if i < 3 else [115, 20]:
                mask = np.zeros(rgb.shape[:2], bool)
                mask[30:64, x + shift : x + shift + 36] = True
                rgb[mask] = [251, 184, 19]
                row.append(rv.Instance("box", 1.0, mask))
        frame = rv.Frame(rgb, (200, 200, 119.5, 55.5), depth=np.ones(rgb.shape[:2]))
        views.append(rv.Keyframe(i, frame, 0, 1))
        detections.append(row)
    path = rv.Registration(tuple(poses), (), "depth")
    assert len(associate(views, detections, registration=path, max_gap=1)) == 4

    def run(rows):
        return associate(views, rows, registration=path, max_gap=1, revisit=True)

    a, b = run(detections)
    assert a.observations[7].box[0] == 44 and b.observations[7].box[0] == 139
    assert a.recovered == b.recovered == [7]
    assert a.revisits[0]["fragment"] == "object_004"
    assert sorted(a.observations) == [0, 1, 2, 7, 8, 9]
    assert len(run([*detections[:7], [], [], detections[-1]])) == 4
    assert len(run([[r[0], r[0]] if i < 3 else r for i, r in enumerate(detections)])) == 4
    with pytest.raises(ValueError, match="registered depth"):
        associate(views, detections, revisit=True)

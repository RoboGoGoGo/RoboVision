"""Metric panel sweeps with known projection, including camera offsets."""

import numpy as np
import pytest
import roboassets as ra

from robovision.face_capture import FaceCapture


def housing():
    return ra.Asset(
        "case",
        (
            ra.Part(
                "shell", (0, 0, 0.2), (0.5, 0.3, 0.4), ra.Finish((160, 165, 170)), "body", mass=5
            ),
        ),
    )


K = [[400, 0, 160], [0, 400, 120], [0, 0, 1]]
POSE = [[1, 0, 0, 0.08], [0, 0, 1, -1.15], [0, -1, 0, 0.2], [0, 0, 0, 1]]


def sample(frames, **options):
    return FaceCapture.sample(housing(), frames, intrinsics=K, world_from_camera=POSE, **options)


def test_metric_registration():
    v, u = np.indices((240, 320))

    def images():
        for d in np.linspace(0, 0.16, 9):
            # Off-center perspective, with ground truth defined in physical coordinates.
            x = 0.08 + (u - 160) * (1 - d) / 400
            z = 0.2 - (v - 120) * (1 - d) / 400
            panel = (abs(x - 0.02) < 0.1) & (abs(z - 0.31) < 0.06)
            depth = np.where(panel, 1 - d, 1.0)
            depth[0, 0] = np.inf
            rgb = np.zeros((*depth.shape, 3), np.uint8)
            rgb[panel, 1] = 250
            yield rgb, depth

    sequence = sample(images(), resolution=160)
    face = sequence.face
    assert face.name == "-y"
    assert face.shape == (128, 160)
    np.testing.assert_allclose(face.point(-0.5, -0.5), [-0.25, -0.15, 0.4])
    for i, mask in enumerate(sequence.colors[:, :, :, 1] > 0):
        measured = face.rectangle(mask)
        np.testing.assert_allclose(
            measured[:, face.side], [[-0.08, 0.25], [0.12, 0.37]], atol=0.005
        )
        assert np.median(sequence.heights[i, mask]) == pytest.approx(i * 0.02, abs=1e-6)


def test_holes_and_bad_camera():
    d = np.ones((240, 320), np.float32)
    d[100:140, 120:160] = np.nan
    seq = sample([(None, d)] * 6)
    assert seq.colors is None
    assert np.isnan(seq.heights[0]).sum() > 300
    assert np.nanmax(abs(seq.heights[0])) < 1e-6
    with pytest.raises(ValueError, match="fully visible"):
        sample([(None, d)] * 6, face="+y")
    with pytest.raises(ValueError, match="Insufficient depth"):
        sample([(None, d)] * 5 + [(None, d * 1000)])
    with pytest.raises(ValueError, match="equally sized"):
        sample([(None, d)] * 5 + [(None, d[:-1])])
    with pytest.raises(ValueError, match="at least five"):
        sample([(None, d)] * 4)
    with pytest.raises(ValueError, match="rigid"):
        FaceCapture.sample(
            housing(), [(None, d)] * 5, intrinsics=K, world_from_camera=np.zeros((4, 4))
        )


def multi_frames():
    v, u = np.indices((240, 320))
    stroke = np.r_[np.linspace(0, 1, 8), np.linspace(1, 0, 8), np.zeros(8)]
    for slide, press in zip(0.12 * stroke, -0.007 * np.roll(stroke, 8), strict=True):
        d = np.ones(v.shape)
        for offset, xc, zc, width, height in [
            (slide, 0, 0.29, 0.39, 0.15),
            (press, 0.03, 0.09, 0.06, 0.04),
        ]:
            x = 0.08 + (u - 160) * (1 - offset) / 400
            z = 0.2 - (v - 120) * (1 - offset) / 400
            mask = (abs(x - xc) < width / 2) & (abs(z - zc) < height / 2)
            d[mask] = 1 - offset
        yield None, d


def test_multi_depth_camera():
    from robovision.part_motion import depth_motions

    capture = sample(multi_frames(), resolution=128)
    motions, _ = depth_motions(capture)
    assert [m.kind for m in motions] == ["slide", "push"]
    for candidate, travel in zip(motions, [0.12, 0.007], strict=True):
        assert candidate.travel == pytest.approx(travel, abs=1e-5)
        assert len(list(candidate.events())) == 2

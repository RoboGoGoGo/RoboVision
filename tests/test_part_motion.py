"""Movement histories in a calibrated object-local frame."""

import numpy as np
import pytest

from robovision.face_capture import Face, FaceCapture
from robovision.part_motion import depth_motions


def scene(*moves, noise=0.0):
    rng = np.random.default_rng(0)
    face = Face(np.array([[-0.16, -0.1, 0], [0.16, 0.1, 0.24]]), "-y", (60, 80))
    heights = rng.normal(0, noise, (len(moves[0][1]), *face.shape)).astype(np.float32)
    for region, q in moves:
        heights[:, region[0], region[1]] += np.array(q)[:, None, None]
    return FaceCapture(face, heights, None)


TOP = (slice(4, 27), slice(4, 76))
BOTTOM = (slice(27, 55), slice(4, 76))
SWITCH = (slice(44, 54), slice(4, 14))
CYCLE = np.r_[np.linspace(0, 1, 9), np.linspace(1, 0, 9), np.zeros(8)]


def test_different_traces_separate_touching_drawers():
    a = CYCLE * 0.08
    b = np.roll(CYCLE, 7) * 0.1
    field = scene((TOP, a), (BOTTOM, b), noise=0.00025)
    motions, rejected = depth_motions(field)
    assert not rejected
    assert len(motions) == 2
    top, bottom = sorted(motions, key=lambda m: m.travel)
    assert top.axis == (0, -1, 0)
    for region, motion, expected in [(TOP, top, a), (BOTTOM, bottom, b)]:
        assert motion.kind == "slide"
        assert motion.mask[region].all()
        assert motion.mask.sum() == motion.mask[region].size
        np.testing.assert_allclose(motion.positions, expected, atol=0.0001)
        assert motion.residual_m < 0.0005 and motion.coverage > 0.99
    assert list(top.events()) == [
        {"start_frame": 1, "end_frame": 7, "direction": "out"},
        {"start_frame": 10, "end_frame": 16, "direction": "back"},
    ]


def test_press_and_repeated_slide():
    a = np.tile(CYCLE, 2)
    b = np.r_[np.zeros_like(CYCLE), np.roll(CYCLE, 5)]
    field = scene((TOP, a * 0.07), (SWITCH, -b * 0.005), noise=0.0001)
    motions, rejected = depth_motions(field, tolerance=0.0005)
    assert not rejected
    slide, press = motions
    assert len(list(slide.events())) == 4
    assert press.kind == "push" and press.axis == (0, 1, 0)
    assert press.travel == pytest.approx(0.005, abs=0.0001)
    assert len(list(press.events())) == 2


def test_abstains_on_coupled_shapes_and_global_motion():
    masks = scene((TOP, CYCLE * 0.09), (SWITCH, CYCLE * 0.03))
    motions, rejected = depth_motions(masks)
    assert not motions
    assert [r["reason"] for r in rejected] == ["synchronized_motion"] * 2
    with pytest.raises(ValueError, match="stable"):
        depth_motions(scene(((slice(None), slice(None)), CYCLE * 0.04)))
    assert depth_motions(scene((TOP, CYCLE * 0))) == ([], [])
    jump = scene((TOP, np.r_[np.zeros(5), np.ones(5) * 0.04]))
    motions, rejected = depth_motions(jump)
    assert not motions and rejected[0]["reason"] == "no_intermediate_motion"


def test_missing_frame_breaks_events():
    sample = scene((TOP, CYCLE * 0.07))
    sample.heights[4, TOP[0], TOP[1]] = np.nan
    motions, _ = depth_motions(sample)
    assert np.isnan(motions[0].positions[4])
    assert [e["direction"] for e in motions[0].events()] == ["back"]


@pytest.mark.parametrize("sigma", [0.00025, 0.0005, 0.001])
def test_noisy_short_strokes(sigma):
    first = -np.tile(CYCLE, 2) * 0.002
    second = np.r_[np.zeros_like(CYCLE), np.roll(CYCLE, 4)] * -0.002
    neighbor = (slice(44, 54), slice(18, 28))
    capture = scene((SWITCH, first), (neighbor, second), noise=sigma)
    rng = np.random.default_rng(8)
    capture.heights[rng.random(capture.heights.shape) < 0.02] = np.nan
    found, rejected = depth_motions(capture, tolerance=3 * sigma)
    assert len(found) == 2 and not rejected
    for motion, ref, region in zip(
        sorted(found, key=lambda m: np.nonzero(m.mask)[1].mean()),
        (-first, -second),
        (SWITCH, neighbor),
        strict=True,
    ):
        assert motion.kind == "push"
        assert motion.estimator == "pooled_depth"
        assert np.sqrt(np.mean((motion.positions - ref) ** 2)) < 0.00025
        assert motion.mask[region].sum() > 70
        assert motion.mask.sum() < 124


def test_noisy_surface_and_common_motion():
    for seed in range(7):
        field = scene((TOP, np.tile(CYCLE, 2) * 0.0))
        field.heights[:] = np.random.default_rng(seed).normal(0, 0.0006, field.heights.shape)
        assert depth_motions(field, tolerance=0.0018)[0] == []
    field = scene(((slice(None), slice(None)), CYCLE * 0.0016), noise=0.0005)
    assert depth_motions(field, tolerance=0.0015)[0] == []
    # An abrupt return to a surface can smear into a stroke after pooling.
    field = scene((SWITCH, np.r_[np.zeros(9), np.ones(8) * 0.002, np.zeros(9)]), noise=0.0005)
    assert depth_motions(field, tolerance=0.0015)[0] == []

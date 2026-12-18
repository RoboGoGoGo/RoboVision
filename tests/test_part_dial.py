"""Locate a marked rotating cap. Refuse inconsistent motion on a flat panel."""

import numpy as np
import pytest

from robovision.face_capture import Face, FaceCapture
from robovision.part_dial import dial_motions


def rotary(name="-y", sign=1, *, raised=False, noise=0, missing=None, mode="turn"):
    bounds = np.array([[-0.09, -0.09, 0.0], [0.09, 0.09, 0.18]])
    face = Face(bounds, name, (180, 180))
    rows, cols = np.indices(face.shape)
    center = face.point(65, 76, -0.003)
    radius = 0.024
    z = (cols - 65 + 1j * (76 - rows)) * 0.001
    cap = abs(z) < radius
    t = np.linspace(0, np.pi, 39)
    angle = 3.95 * np.sin(t) ** 2
    heights, colors = [], []
    rng = np.random.default_rng(22)
    for i, a in enumerate(angle):
        point = 0.014 * np.exp(1j * (sign * a - 0.47))
        if mode == "linear":
            point = 0.006 * a - 0.012 + 0.007j
        if mode == "flashing":
            point = 0.014 if a > 0.5 else -0.014
        index = abs(z - point) < 0.0035
        if mode == "blank" or i == missing:
            index[:] = False
        h = np.where(cap, -0.003, -0.016)
        if mode == "flat":
            h[:] = -0.003
        if raised:
            h[index] = 0.0
        heights.append(h + rng.normal(0, noise, h.shape))
        color = np.full((*h.shape, 3), 76, dtype=np.uint8)
        color[cap] = [150, 144, 156]
        color[index] = [14, 29, 44] if mode == "gray" else [26, 204, 192]
        colors.append(color)
    return (
        FaceCapture(
            face, np.array(heights, dtype=np.float32), None if raised else np.array(colors)
        ),
        angle,
        center,
    )


@pytest.mark.parametrize(
    ("face", "sign", "embossed", "mode"),
    [
        ("-x", 1, True, "turn"),
        ("+x", -1, False, "turn"),
        ("-y", 1, False, "gray"),
        ("+y", -1, True, "turn"),
        ("-z", -1, False, "turn"),
        ("+z", 1, True, "turn"),
    ],
)
def test_rotating_index(face, sign, embossed, mode):
    cap, q, center = rotary(face, sign, raised=embossed, noise=0.00012, mode=mode)
    (motion,) = dial_motions(cap, tolerance=0.0005)
    a, b = cap.face.side
    expected = sign * np.cross(np.eye(3)[a], np.eye(3)[b])
    assert motion.estimator == ("depth_index" if embossed else "rgb_index")
    np.testing.assert_allclose(motion.axis, expected)
    np.testing.assert_allclose(motion.positions, q, atol=0.055)
    np.testing.assert_allclose(motion.pivot, center, atol=0.0003)
    assert motion.dial["radius_m"] == pytest.approx(0.024, abs=0.001)
    assert motion.dial["thickness_m"] == pytest.approx(0.013, abs=0.001)
    assert [e["direction"] for e in motion.events()] == ["out", "back"]


def test_hidden_index_is_unknown():
    capture, _, _ = rotary(missing=9)
    (motion,) = dial_motions(capture, tolerance=0.001)
    assert np.isnan(motion.positions[9])
    assert [e["direction"] for e in motion.events()] == ["back"]


@pytest.mark.parametrize("mode", ["blank", "flat", "flashing", "linear"])
def test_unobservable_or_confound(mode):
    capture, _, _ = rotary(mode=mode)
    assert list(dial_motions(capture, tolerance=0.001)) == []

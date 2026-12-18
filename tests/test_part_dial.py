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


def dial_plan():
    import roboassets as ra

    from robovision.discover_parts import _entry
    from robovision.part_geometry import compile_controls

    cap, _, _ = rotary()
    face = cap.face
    shell = ra.Part(
        "body",
        tuple(face.bounds.mean(axis=0)),
        tuple(face.span),
        ra.Finish((100, 110, 120)),
        "body",
        mass=2,
    )
    model = ra.Asset("scan", (shell,))
    motion = next(dial_motions(cap, tolerance=0.001))
    spec = {
        "face": face.name,
        "asset_sha256": "f" * 64,
        "controls": {"spin": _entry(cap, motion, tray=False, hollow=False)},
    }
    return model, spec, compile_controls


def test_assemble_dial():
    import roboassets as ra

    import robovision as rv

    model, spec, compile_controls = dial_plan()
    asset, report = compile_controls(model, spec)
    assert report["motion"]["spin"]["moving_boxes"] == 9
    asset = ra.ggg.loads(ra.ggg.dumps(asset, inline=True))
    joint = asset.joints[0]
    cap, marker = [p for p in asset.parts if p.visible and p.link == "spin"]
    assert cap.round_axis == "y"
    assert marker.finish.rgb == (26, 204, 192)
    np.testing.assert_allclose(
        joint.handle, cap.center + np.asarray(asset.sites[0].offset) * cap.half
    )
    assert "turn" in asset.sites[0].actions
    assert np.linalg.norm(np.subtract(joint.handle, joint.pivot)) == pytest.approx(
        0.014, abs=0.0005
    )
    pytest.importorskip("robophysics")
    stats = rv.exercise(asset, "spin")
    assert stats["opened"] == pytest.approx(joint.travel)
    assert stats["closed"] == pytest.approx(0)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("axis", [1, 0, 0]),
        ("center_m", [0, 0, 1]),
        ("index_m", [0.4, 1.0]),
        ("radius_m", 0.1),
        ("thickness_m", -0.11),
        ("index_rgb", [0, 256, 4]),
    ],
)
def test_invalid_dial_parameters(key, value):
    model, spec, compile_controls = dial_plan()
    spec["controls"]["spin"]["dial"][key] = value
    with pytest.raises(ValueError, match="dial|Dial"):
        compile_controls(model, spec)


def test_marker_against_flickering_edges():
    capture, q, _ = rotary()
    rows, cols = np.indices(capture.face.shape)
    # Alternating brightness in the background makes one connected region
    # in a raw change mask. The pointer has its own chromatic signature.
    flicker = (cols >= 65) & (abs(rows - 76) < 3)
    colors = capture.colors.astype(int)
    colors[::2, flicker] += 65
    noisy = FaceCapture(capture.face, capture.heights, colors.clip(0, 255).astype(np.uint8))
    (motion,) = dial_motions(noisy, tolerance=0.001)
    np.testing.assert_allclose(motion.positions, q, atol=0.06)


def test_discover_dial_and_button(tmp_path):
    import json

    import roboassets as ra

    import robovision as rv
    from robovision.parts import bind_parts

    capture, q, _ = rotary(sign=-1)
    model, _, _ = dial_plan()
    node = rv.Node("controller", "object", ra.ggg.dumps(model, inline=True), (0, 0, 0))
    act = np.roll(q, 12) * 0.001
    act[:12] = 0
    capture.heights[:, 72:95, 128:152] = -act[:, None, None]
    samples = zip(capture.colors, 1 - capture.heights, strict=True)
    result = rv.discover_parts(
        node,
        samples,
        intrinsics=[[980, 0, 89.5], [0, 980, 89.5], [0, 0, 1]],
        world_from_camera=[[1, 0, 0, 0], [0, 0, 1, -1.09], [0, -1, 0, 0.09], [0, 0, 0, 1]],
        tolerance_m=0.0004,
    )
    assert {r["kind"] for r in result.report["controls"].values()} == {"dial", "push"}
    result.save(tmp_path / "discovery")
    doc = json.loads((tmp_path / "discovery/parts.json").read_bytes())
    (compiled,) = bind_parts([node], doc)
    assert compiled.record == result.node.record
    joint = next(j for j in compiled.place.asset.joints if j.pivot)
    assert joint.axis == (0, 1, 0)
    assert joint.travel == pytest.approx(q.max(), abs=0.08)


def test_raised_pointer_not_a_second_control():
    from robovision.part_motion import PartMotion, _part_of_dial

    cap, angles, _ = rotary(raised=True)
    (dial,) = dial_motions(cap, tolerance=0.00025)
    pointer = cap.heights[0] > -0.001
    stroke = np.where(angles > 0.25, 0.003, 0.0)
    motion = PartMotion("push", pointer, stroke, (0, 1, 0), 0.0001, 1.0)
    assert _part_of_dial(motion, dial)
    stroke[-1] = 0.003
    assert not _part_of_dial(motion, dial)

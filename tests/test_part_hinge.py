"""Recover a pivot from measured planes while the opening exposes a fixed back."""

import numpy as np
import pytest

from robovision.face_capture import Face, FaceCapture
from robovision.part_motion import depth_motions


def cabinet(*, column=0, side=1, shift=False):
    face = Face(np.array([[-0.25, -0.18, 0], [0.25, 0.18, 0.48]]), "-y", (144, 150))
    rows, cols = np.indices(face.shape)
    x = (cols + 0.5) * face.pitch[0] - 0.25
    z = 0.48 - (rows + 0.5) * face.pitch[1]
    along = side * (x if column == 0 else z - 0.24)
    other = z - 0.24 if column == 0 else x
    pivot = -0.20
    region = (abs(other) < 0.195) & (abs(along) < 0.20)
    q = np.sin(np.linspace(0, np.pi, 23)) ** 2 * 1.1
    depth = []
    for a in q:
        x0 = pivot + (0.09 * a if shift else 0)
        height = (along - x0) * np.tan(a) - 0.055 + 0.008 / np.cos(a)
        projected = (along - x0 + 0.008 * np.sin(a)) / np.cos(a)
        visible = (projected >= 0) & (projected < 0.40)
        depth.append(np.where(region, np.where(visible, height, -0.12), -0.045))
    return FaceCapture(face, np.asarray(depth, dtype=np.float32), None), q


@pytest.mark.parametrize("column,side", [(0, 1), (0, -1), (1, 1), (1, -1)])
def test_hinge_planes(column, side):
    capture, q = cabinet(column=column, side=side)
    motions, _ = depth_motions(capture, tolerance=0.0006)
    (hinge,) = [m for m in motions if m.kind == "hinge"]
    expected = side * np.array([0, 0, -1] if column == 0 else [1, 0, 0])
    np.testing.assert_allclose(hinge.axis, expected)
    np.testing.assert_allclose(hinge.positions, q, atol=0.03)
    assert hinge.pivot[1] == pytest.approx(-0.125, abs=0.003)
    assert hinge.pivot[column * 2] == pytest.approx(0.24 * column - 0.2 * side, abs=0.003)
    assert hinge.residual_m < 0.002
    bounds = capture.face.rectangle(hinge.mask)
    assert np.ptp(bounds[:, column * 2]) == pytest.approx(0.40, abs=0.01)


def test_reject_drifting_axis():
    capture, _ = cabinet(shift=True)
    motions, _ = depth_motions(capture, tolerance=0.0006)
    assert all(m.kind != "hinge" for m in motions)


@pytest.mark.parametrize(
    "column,side,hollow", [(0, 1, True), (0, -1, False), (1, 1, False), (1, -1, True)]
)
def test_exported_door(column, side, hollow):
    import json

    import roboassets as ra

    import robovision as rv
    from robovision.discover_parts import _entry
    from robovision.part_geometry import compile_controls

    sequence, q = cabinet(column=column, side=side)
    face = sequence.face
    rest = sequence.heights[0]
    row, col = np.indices(face.shape)
    near_latch = col if column == 0 else 143 - row
    other = row if column == 0 else col
    handle = (abs(near_latch - (74 + side * 45)) < 4) & (abs(other - 72) < 17)
    rest[handle] = 0.0
    motions, _ = depth_motions(sequence, tolerance=0.0006)
    (door,) = [m for m in motions if m.kind == "hinge"]
    entry = _entry(sequence, door, tray=False, hollow=hollow)
    case = ra.Asset(
        "case",
        (
            ra.Part(
                "case",
                tuple(face.bounds.mean(0)),
                tuple(face.span),
                ra.Finish((160, 180, 150)),
                "body",
                mass=15,
            ),
        ),
    )
    plan = {"asset_sha256": "0" * 64, "face": face.name, "controls": {"door": entry}}
    assert "grip_bounds_m" in entry["hinge"]
    asset, report = compile_controls(case, json.loads(json.dumps(plan)))
    assert report["motion"]["door"]["moving_boxes"] == 4
    joint = asset.joints[0]
    assert joint.travel == pytest.approx(max(q), abs=0.02)
    np.testing.assert_allclose(joint.handle, np.mean(entry["hinge"]["grip_bounds_m"], axis=0))
    assert asset.sites[0].actions == ("grasp", "pull", "close")
    assert (
        any(np.all(abs(np.subtract(p.center, [0, 0, 0.24])) < p.half) for p in asset.parts)
        != hollow
    )
    with pytest.raises(ValueError, match="Invalid hinge"):
        entry["hinge"]["axis"] = [0, -1, 0]
        compile_controls(case, plan)
    pytest.importorskip("robophysics")
    stats = rv.exercise(ra.ggg.loads(ra.ggg.dumps(asset, inline=True)), "door")
    assert stats["opened"] == pytest.approx(joint.travel)
    assert stats["closed"] == pytest.approx(0)

import json

import numpy as np
import pytest
import roboassets as ra

import robovision as rv
from robovision.__main__ import main


def test_unproject_slide():
    views = []
    for i in range(7):
        frame = np.zeros((80, 80, 4), np.uint8)
        frame[35:45, 10 + 5 * i : 20 + 5 * i] = 255
        projection = [[500, 0, 39.5, 0], [0, 500, 39.5, 0], [0, 0, 1, 0]]
        views.append(rv.View.capture(frame, projection, depth=np.ones((80, 80))))
    motion = rv.fit_joint(rv.marker_path(views))
    assert motion.joint.pivot is None
    assert motion.joint.travel == pytest.approx(0.06)
    np.testing.assert_allclose(motion.joint.axis, [1, 0, 0], atol=1e-10)


def test_noisy_hinge_and_reversal():
    angle = np.linspace(0, 1.6, 24)
    path = np.stack((0.15 * np.cos(angle), np.zeros_like(angle), 0.15 * np.sin(angle)), axis=1) + [
        0.1,
        0.2,
        0.3,
    ]
    path += np.random.default_rng(4).normal(0, 0.00005, path.shape)
    motion = rv.fit_joint(path)
    np.testing.assert_allclose(motion.joint.pivot, [0.1, 0.2, 0.3], atol=0.0005)
    np.testing.assert_allclose(motion.joint.axis, [0, -1, 0], atol=0.001)
    assert motion.joint.travel == pytest.approx(1.6, abs=0.003)
    assert motion.rms_m < 0.0003
    with pytest.raises(ValueError, match="reversals"):
        rv.fit_joint(np.vstack([path, path[-2:-6:-1]]))
    with pytest.raises(ValueError):
        rv.fit_joint(np.zeros((10, 3)))
    with pytest.raises(ValueError):
        rv.fit_joint(np.random.default_rng(5).random((10, 3)))


@pytest.mark.parametrize("kind", ["slide", "hinge"])
def test_driven_capture(kind, tmp_path):
    pytest.importorskip("skimage")
    pytest.importorskip("trimesh")
    pytest.importorskip("robophysics")
    from pathlib import Path

    base = Path(__file__).parents[1] / "examples" / "images" / "fixture"
    doc = json.loads((base / "stroke.json").read_text())
    if kind == "slide":
        doc["trace_m"] = [[0.41, 0.24 - t, 0.25] for t in np.linspace(0, 0.08, 12)]
    for key in ("fixed", "moving"):
        doc[key] = str(base / doc[key])
    path = tmp_path / "track.json"
    path.write_text(json.dumps(doc))
    out = tmp_path / "result"
    main(["articulate", str(path), "-o", str(out)])
    report = json.loads((out / "motion.json").read_text())
    assert report["joints"][0]["kind"] == kind
    asset = ra.import_asset(out / "mechanism.ggg")
    unit = ra.Place("unit", asset)
    world = ra.make_world([unit])
    q = world.key("unit.motion", "q")
    effort = world.key("unit.motion", "effort")
    opened = world.step({effort: 3.0}, steps=240)[q]
    assert opened == pytest.approx(asset.joints[0].travel)
    np.testing.assert_allclose(unit.handle("motion", opened), doc["trace_m"][-1], atol=0.0001)
    assert world.step({effort: -3.0}, steps=240)[q] == pytest.approx(0)

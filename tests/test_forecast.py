import numpy as np
import pytest

from robovision.forecast import ToolMotion, carry, correct_grasp, slide
from robovision.world import World


def test_lag_is_causal_and_translation_invariant():
    commands = np.random.default_rng(5).normal(size=(15, 3))
    start = np.zeros(3)
    observed = np.vstack([start, start, commands[:-1]])
    model = ToolMotion.fit([(commands, observed)])
    np.testing.assert_allclose(model.predict(start + 2, commands + 2), observed + 2, atol=1e-7)
    with pytest.raises(ValueError):
        ToolMotion.fit([(commands, observed[:-1])])
    with pytest.raises(ValueError):
        ToolMotion((-1, 2))


def test_free_fall_and_landing():
    tcp = np.zeros((15, 3))
    tcp[2:, 2] = 0.1
    tcp[3:, 0] = 0.01
    grip = np.full(14, -1.0)
    grip[1:3] = 5
    d = carry(tcp, grip)
    assert d[3, 2] == 0.1
    assert d[4, 2] == pytest.approx(0.1 - 4.905 / 25**2)
    assert d[-1, 0] > d[3, 0]
    np.testing.assert_allclose(d[-3:, 2], 0, atol=1e-8)
    np.testing.assert_allclose(d[-1], d[-2])
    np.testing.assert_allclose(carry(tcp, np.zeros(14)), 0)


def test_drawer_pull_takes_up_gap_stops_and_releases():
    tcp = np.zeros((5, 3))
    tcp[:, 1] = [0, -0.005, -0.10, -0.27, -0.12]
    offset = slide(tcp, [0, -1, 0], 0.01, 0.24)
    np.testing.assert_allclose(offset[:, 1], [0, 0, -0.09, -0.24, -0.24])
    with pytest.raises(ValueError):
        slide(tcp, [0, 0, 0], 0, 1)


def test_correction_cannot_rewrite_history_or_invent_missing_evidence():
    motion = np.zeros((6, 3))
    motion[1:, 0] = 0.1
    k = np.diag([100, 100, 1])

    def update(pixel):
        return correct_grasp(motion, 2, [0, 0], pixel, k, np.eye(4), height=1)

    for p, status in [(None, "unobserved"), ([10, 0], "retained")]:
        predicted, outcome = update(p)
        assert outcome == status
        np.testing.assert_array_equal(predicted, motion)
    predicted, outcome = update([0, 0])
    assert outcome == "lost_grasp"
    np.testing.assert_array_equal(predicted[:3], motion[:3])
    np.testing.assert_array_equal(predicted[3:], 0)
    assert motion[-1, 0] == 0.1


def test_action_branches_do_not_change_observed_map():
    world = World()
    k = (10, 10, 2, 2)
    z = np.zeros((5, 5))
    z[2, 2] = 1
    z[2, 4] = 2
    world.update(np.zeros((5, 5, 3), np.uint8), z, k, np.eye(4), masks={"item": z == 1})
    prediction = world.render(k, np.eye(4), z.shape, radius=0, offsets={"item": [0.1, 0, 0]})
    assert prediction[2, 3] == 1
    assert prediction[2, 4] == 2
    assert np.isinf(prediction[2, 2])
    observed = world.render(k, np.eye(4), z.shape, radius=0)
    assert observed[2, 2] == 1
    assert world.frames == 1
    with pytest.raises(ValueError):
        world.render(k, np.eye(4), z.shape, offsets={"unknown": [0, 0, 0]})


@pytest.mark.parametrize("aperture", [0.0, 0.08])
def test_empty_gripper_overrides_visual_lift_and_missing_image(aperture):
    motion = np.zeros((7, 3))
    motion[3:] = [0.1, 0, 0.08]
    k = np.diag([100, 100, 1])
    for observed in ([9, 0], None):
        d, status = correct_grasp(
            motion, 3, [0, 0], observed, k, np.eye(4), height=1, aperture=aperture
        )
        assert status == "empty_gripper"
        np.testing.assert_array_equal(d[:4], motion[:4])
        assert d[-1, 2] == 0
        assert d[-1, 0] == pytest.approx(0.09 if observed else 0)
    d, status = correct_grasp(motion, 3, [0, 0], [9, 0], k, np.eye(4), height=1, aperture=0.03)
    assert status == "retained"
    np.testing.assert_array_equal(d, motion)
    with pytest.raises(ValueError, match="finger gap"):
        correct_grasp(motion, 3, None, None, k, np.eye(4), height=1, aperture=-1)


def test_render_scores_penalize_distractor_geometry(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import evaluate_forecast as bench

    class Camera:
        def description(self, size):
            return {"K": [[10, 0, 8], [0, 10, 8], [0, 0, 1]]}

    monkeypatch.setattr(bench, "views", lambda size: [Camera(), Camera()])
    depth = np.zeros((93, 2, 16, 16))
    depth[:, :, :, 6:10] = 1
    sensor = {
        "depth_m": depth,
        "instance": 10 * depth,
        "camera_to_world_cv": np.tile(np.eye(4), (93, 2, 1, 1)),
        "rgb": np.zeros((*depth.shape, 3), np.uint8),
    }
    scores = bench.render_scores(
        sensor, {"still": np.zeros((93, 3)), "moved": np.tile([0.6, 0, 0], (93, 1))}
    )
    assert 0 < scores["still"] < 1
    assert scores["moved"] == 0

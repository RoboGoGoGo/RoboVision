"""Contact regression with the catalog shell and a fitted synthetic stroke."""

from pathlib import Path

import numpy as np
import pytest
import roboassets as ra

import robovision as rv


def test_simulated_pick_and_close(monkeypatch, tmp_path):
    pytest.importorskip("robophysics")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from drawer_episode import Log, verify
    from drawer_task import rollout
    from PIL import Image

    log = Log(tmp_path, "drawer_1")
    # Exercise recording and replay without requiring a graphics device.
    monkeypatch.setattr(log.camera, "render", lambda *args: Image.new("RGB", (16, 16)))

    cabinet = ra.storage(width=0.36, depth=0.38, height=0.46, drawers=2)
    joint = cabinet.joints[-1]
    track = np.array(joint.handle) + np.linspace(0, 0.24, 12)[:, None] * joint.axis
    fixture, _ = rv.transfer(rv.fit_joint(track), cabinet, joint.name)
    result = rollout(
        ra.ggg.loads(ra.ggg.dumps(fixture, inline=True)),
        joint.name,
        mass=0.07,
        offset=0.06,
        log=log,
    )
    assert result["success"], result
    assert result["opened_m"] == pytest.approx(0.24, abs=0.002)
    assert result["closed_m"] < 0.001
    assert result["placement_error_m"] < 0.025
    controls = log.finish("synthetic")
    rv.export_demonstration(
        tmp_path, tmp_path / "episode", instruction="Retrieve the block", controls=controls
    )
    episode = rv.Episode(tmp_path / "episode")
    assert len(episode.steps) == 313
    assert verify(episode, log.world) == result["steps"] == 3120
    assert next(episode.training_windows(2))["actions"].shape == (20, 5)

import json

import numpy as np
import pytest
import roboassets as ra

import robovision as rv
from robovision.__main__ import main


def trace(joint, fraction=1):
    return rv.fit_joint(
        [
            (joint.transform(q) @ np.r_[joint.handle, 1])[:3] + [0.6, 0, 0]
            for q in np.linspace(0, joint.travel * fraction, 12)
        ],
        tolerance=0.0001,
    )


def test_hinge_and_switch():
    pytest.importorskip("robophysics")
    for a, action in [(ra.storage(), "rotate"), (ra.reference("cooling_fan"), "press")]:
        joint = a.joints[0]
        b, alignment = rv.transfer(trace(joint), a, joint.name)
        np.testing.assert_allclose(alignment["origin_m"], [0.6, 0, 0], atol=1e-8)
        assert b.behavior == a.behavior and action in b.sites[0].actions
        reloaded = ra.ggg.loads(ra.ggg.dumps(b, inline=True))
        assert rv.exercise(reloaded, joint.name)["closed"] == pytest.approx(0)
    with pytest.raises(ValueError, match="full stroke"):
        rv.transfer(trace(joint, 0.7), a, joint.name)


def test_incompatible_transfer():
    slide = ra.storage(drawers=1)
    with pytest.raises(ValueError, match="type"):
        rv.transfer(trace(ra.storage().joints[0]), slide, "drawer_0")
    with pytest.raises(ValueError, match="path"):
        rv.transfer(trace(ra.storage(width=0.5).joints[0]), ra.storage(), "door")
    with pytest.raises(ValueError, match="range"):
        rv.transfer(trace(slide.joints[0]), ra.storage(depth=0.35, drawers=1), "drawer_0")


@pytest.mark.parametrize("drawers", [0, 1])
def test_inertia_and_drag(drawers):
    a = ra.storage(drawers=drawers)
    j = a.joints[0]
    rows = [
        {
            "trial": str(i),
            "split": "fit" if i < 3 else "check",
            "velocity": v,
            "acceleration": acc,
            "effort": 1.7 * acc + 3 * v + 0.2 * np.sign(v),
        }
        for i, (v, acc) in enumerate([(0.1, 1), (0.3, -1), (-0.2, 2), (-0.45, -0.3)])
    ]

    def fit():
        return rv.calibrate_drive(
            a, j.name, rows=rows, reference="synthetic trials", max_rmse=0.001
        )

    b, report = fit()
    assert report["inertia"] == pytest.approx(1.7)
    assert b.joints[0].damping == pytest.approx(3)
    assert b.joints[0].resistance == pytest.approx(0.2)
    assert report["effort_rmse"] < 1e-8
    loaded = ra.ggg.loads(ra.ggg.dumps(b, inline=True))
    assert all(p.mass_source.source == "calibrated" for p in loaded.parts if p.mass)
    rows[-1]["effort"] += 0.3
    with pytest.raises(ValueError, match="Held-out"):
        fit()
    for row in rows:
        row["acceleration"] = 0
    with pytest.raises(ValueError, match="independently"):
        fit()
    for row in rows:
        del row["acceleration"]
        row["effort"] = row["velocity"] * 3 + np.sign(row["velocity"]) * 0.2
    assert fit()[0].joints[0].damping == pytest.approx(3)


def test_mechanism_command(tmp_path):
    cv = pytest.importorskip("cv2")
    pytest.importorskip("robophysics")
    path = tmp_path / "clip.avi"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 15, (220, 180))
    tile = np.random.default_rng(22).integers(80, 255, (60, 60, 3), dtype=np.uint8)
    for i in range(16):
        frame = np.zeros((180, 220, 3), np.uint8)
        frame[20 + i * 4 : 80 + i * 4, 80:140] = tile
        writer.write(frame)
    writer.release()
    manifest = tmp_path / "input.json"
    manifest.write_text(
        json.dumps(
            {
                "video": path.name,
                "roi_xywh": [98, 38, 24, 24],
                "plane": {
                    "pixels": [[0, 0], [200, 0], [0, 150], [200, 150]],
                    "xyz_m": [[0, 0, 0], [0.4, 0, 0], [0, -0.3, 0], [0.4, -0.3, 0]],
                },
                "template": {"storage": {}},
            }
        )
    )
    out = tmp_path / "out"
    main(["mechanism", str(manifest), "-o", str(out), "--validate", "--record"])
    report = json.loads((out / "motion.json").read_text())
    assert report["validation"]["opened"] == pytest.approx(0.12, abs=0.002)
    assert report["link"] == "drawer_0"
    assert (out / "moving.png").is_file()
    assert "pull" in ra.ggg.loads((out / "mechanism.ggg").read_bytes()).sites[0].actions
    take = rv.Recording.load(out)
    assert len(take.data["frames"]) == 16
    assert take.data["frames"][-1]["objects"]["fixture"]["q"] == pytest.approx(0.12, abs=0.002)
    assert take.read("mechanism.ggg") == (out / "mechanism.ggg").read_bytes()
    result = tmp_path / "scenario"
    rv.export_scenario(out, result, steps=10)
    scene = rv.Scenario.load(result)
    (goal,) = scene.goals
    world = scene.world()
    state = world.step({world.key(goal["component"], "effort"): 12}, steps=240)
    assert state[world.key(goal["component"], "q")] >= goal["goal"]
    main(["asset", str(manifest), "-o", str(tmp_path / "direct.ggg")])
    assert (tmp_path / "direct.ggg").read_bytes() == take.read("mechanism.ggg")
    # An aligned depth clip should stay usable after the source arrays are moved.
    spec = json.loads(manifest.read_text())
    del spec["plane"]
    spec.update(
        depth=["map.npy"] * 16,
        intrinsics=[[500, 0, 110], [0, 500, 50], [0, 0, 1]],
        world_from_camera=np.diag([1, -1, -1, 1]).tolist(),
    )
    np.save(tmp_path / "map.npy", np.ones((180, 220)))
    manifest.write_text(json.dumps(spec))
    depth_take = tmp_path / "depth"
    rv.export_mechanism(manifest, depth_take, record=True)
    rv.export_demonstration(depth_take, tmp_path / "dataset", instruction="Pull the drawer")
    episode = rv.Episode(tmp_path / "dataset")
    np.testing.assert_array_equal(episode.read(episode.steps[-1]["depth_m"]), np.ones((180, 220)))

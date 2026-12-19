"""A recorded scene never supplies actions. The robot and controller supply them here."""

import json
from itertools import islice
from pathlib import Path

import numpy as np
import pytest

import robovision as rv
from robovision.__main__ import main
from robovision.panda_bench import Payload

pytest.importorskip("cv2")
pytest.importorskip("trimesh")
vla = pytest.importorskip("roboscenario.vla")
pytest.importorskip("robophysics.panda")
IMAGES = Path(__file__).resolve().parents[1] / "examples" / "images"


def test_metric_grasp_checks(tmp_path):
    from roboscenario import panda_physics as pp

    from robovision.panda_data import _commands

    result = tmp_path / "milk"
    rv.export_twin(sorted((IMAGES / "twin").glob("view-*.png")), result)
    payload = Payload.load(result)
    assert payload.size == pytest.approx([0.086, 0.086, 0.256])
    assert payload.mass == pytest.approx(1.1)
    assert payload.closure.diameter == pytest.approx(0.053246, abs=0.0001)
    assert payload.description()["grasp"]["part"] == "cap"
    env = payload.robot()
    scene, start = payload.reset(env, pp.layout(51))
    assert env.floor == pytest.approx(0.2)
    assert start["object"][2] == pytest.approx(env.floor + payload.solid.center[2])
    poses = {"control": False, "goal": "blue"}
    strong, weak = (
        _commands(scene, {**poses, "control": control}, start, env.floor, payload.closure)
        for control in (False, True)
    )
    np.testing.assert_array_equal(strong[:, :3], weak[:, :3])
    assert 10 < strong[:, 3].max() <= 20 and weak[:, 3].max() == 0.01
    trace = pp.execute(env, None, strong)
    scores = payload.measure(trace, scene, "blue", env.floor)
    assert scores["success"] and scores["supported_frames"] > 10
    assert scores["nonpad_contact_N"] < 0.05
    assert scores["final_tilt_deg"] < 2 and scores["release_clearance_m"] > 0.02
    # A wide unslotted box still exceeds the 80 mm opening.
    box = IMAGES / "box"
    oversized = tmp_path / "wide"
    rv.export_box(
        box / "sugar.png",
        oversized,
        mask=box / "mask.png",
        longest=0.45,
        intrinsics=(1066.778, 1067.487, 312.9869, 241.3109),
    )
    with pytest.raises(ValueError, match="80 mm"):
        rv.export_panda(oversized, tmp_path / "data")
    heavy = tmp_path / "heavy"
    rv.export_twin(sorted((IMAGES / "twin").glob("view-*.png")), heavy, mass=4)
    with pytest.raises(ValueError, match="friction"):
        rv.export_panda(heavy, tmp_path / "data")
    assert not (tmp_path / "data").exists()


def test_causal_transfer_and_physical_replay(tmp_path, capsys):
    package = tmp_path / "sugar"
    box = IMAGES / "box"
    rv.export_twin(
        box / "sugar.png",
        package,
        mask=box / "mask.png",
        longest=0.176,
        intrinsics=(1066.778, 1067.487, 312.9869, 241.3109),
        label="sugar box",
        mark="SUGAR",
    )
    payload = Payload.load(package)
    assert payload.size == pytest.approx([0.176, 0.0362, 0.0873], abs=0.001)
    assert np.linalg.det(payload.body_from_asset[:3, :3]) == pytest.approx(1)
    root = tmp_path / "data"
    with pytest.raises(ValueError, match="64"):
        rv.export_panda(package, root, size=12)
    main(
        [
            "panda",
            str(package),
            "-o",
            str(root),
            "--train",
            "1",
            "--development",
            "0",
            "--test",
            "1",
            "--size",
            "64",
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["episodes"] == 8 and result["successful_transfers"] == 4
    assert result["weak_controls"] == result["failure"] == 2
    doc = vla.manifest(root)
    row = doc["episodes"]["layout-51-blue"]
    assert row["measurements"]["supported_frames"] >= 4
    assert row["measurements"]["settled"] and row["measurements"]["peak_lift_m"] > 0.045
    assert doc["source_sha256"] == payload.node.evidence["scan_sha256"]
    assert doc["payload"]["mass_kg"] == payload.mass
    recorded = vla.TrainingSet(root)
    assert len(recorded) == 3
    assert set(recorded.summary()["sources"][0]["episodes"]) == {
        "layout-51-" + goal for goal in ("blue", "orange", "still")
    }
    sample = recorded[0]
    assert set(sample["inputs"]) == {"rgb", "instruction", "q", "v", "tcp"}
    with np.load(root / "physics/layout-51-blue.npz") as trace:
        assert trace["effort"].shape == (92, 20, 9)
        np.testing.assert_allclose(sample["action"], trace["action"], atol=1e-6)
        np.testing.assert_allclose(sample["inputs"]["q"], trace["q"][:-1], atol=1e-6)
    end = next(islice(recorded.samples(chunk_size=4), 91, None))
    assert end["action_mask"].tolist() == [True, False, False, False]
    front = sample["inputs"]["rgb"]["front"]
    assert front.shape == (92, 64, 64, 3)
    side = root / "evaluation/layout-51-blue.npz"
    with np.load(side) as cameras:
        assert cameras["depth_m"].shape == (93, 2, 64, 64)
        assert not np.allclose(
            cameras["camera_to_world_cv"][0, 1], cameras["camera_to_world_cv"][16, 1]
        )
        # Most visible product pixels in the first frame are the yellow of the GLB.
        colors = front[0][cameras["instance"][0, 0] == 10]
        assert len(colors) > 100 and np.median(colors[:, 0]) > np.median(colors[:, 2]) + 80
    assert rv.audit_panda(root)["replayed"]
    side.write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        rv.audit_panda(root)

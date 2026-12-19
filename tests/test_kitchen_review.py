from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from robovision import Camera, Instance, Node, Scene, kitchen_review
from robovision.capture import _proxy
from robovision.spatial import box

pytest.importorskip("cv2")


def example():
    camera = Camera((400, 400, 150, 60), (0, -1, 0), 1.25)
    table = Node.aligned(
        "table",
        "table",
        _proxy((1.4, 1, 0.85), (90, 90, 90), True),
        (0, 2, 0),
        role="support",
    )
    skip = {"name": "object_000", "label": "apple", "reason": "unverified_support"}
    scene = Scene(camera, (table,), {"skipped": [skip], "placement": "kitchen"})
    mask = np.zeros((200, 300), bool)
    mask[124:141, 142:159] = True
    return scene, Image.new("RGB", (300, 200), "red"), {"object_000": Instance("apple", 0.8, mask)}


def test_review_only_accepts_verified_placement(monkeypatch):
    scene, image, objects = example()
    checks = []

    def probe(trial, *, steps):
        checks.append((steps, len(trial.nodes)))
        return {"ok": True, "issues": []}

    monkeypatch.setattr(kitchen_review, "validate", probe)
    result, _, rows = kitchen_review.review(scene, image, objects, lambda *_: 1)
    assert checks == [(100, 1), (100, 2)]
    assert rows[0]["status"] == "added"
    assert scene.evidence["skipped"] and not result.evidence["skipped"]
    apple = result.nodes[1]
    assert apple.name == "object_000"
    assert apple.evidence["support"] == "table"
    assert box(apple.place).bottom == pytest.approx(0.85)
    assert apple.evidence["mask_iou"] > 0.4

    wrong = replace(apple, translation=(0.45, 2, apple.translation[2]))
    original = replace(result, nodes=(scene.nodes[0], wrong))
    updated, _, rows = kitchen_review.review(original, image, objects, lambda *_: 1)
    assert rows[0]["status"] == "moved"
    assert updated.nodes[1].record == wrong.record
    assert updated.nodes[1].translation != wrong.translation
    assert rows[0]["mask_before"] == 0


@pytest.mark.parametrize("choice", [0, -1, True, 2, "1", 1])
def test_abstention_bad_choice_and_failed_physics_leave_scene_intact(monkeypatch, choice):
    scene, image, objects = example()

    def probe(trial, *, steps):
        passed = len(trial.nodes) == 1
        return {"ok": passed, "issues": [] if passed else [{"kind": "unstable"}]}

    monkeypatch.setattr(kitchen_review, "validate", probe)
    result, report, rows = kitchen_review.review(scene, image, objects, lambda *_: choice)
    assert result == scene and report["ok"]
    assert rows[0]["status"] == ("rejected" if type(choice) is int and choice == 1 else "declined")


def test_review_requires_baseline_and_keeps_duplicates_out(monkeypatch):
    scene, image, objects = example()
    with pytest.raises(ValueError, match="positive"):
        kitchen_review.review(scene, image, objects, None, steps=0)
    monkeypatch.setattr(kitchen_review, "validate", lambda *args, **kwargs: {"ok": False})
    with pytest.raises(ValueError, match="baseline"):
        kitchen_review.review(scene, image, objects, None)
    monkeypatch.setattr(kitchen_review, "validate", lambda *args, **kwargs: {"ok": True})
    scene.evidence["skipped"][0]["reason"] = "duplicate"
    assert kitchen_review.review(scene, image, objects, None)[2] == []


def test_local_reviewer_reads_images_and_fails_closed(monkeypatch):
    from robovision import kitchen_agent

    scene, image, objects = example()
    item = objects["object_000"]
    options = kitchen_review.candidates(scene, "object_000", item, np.asarray(image))
    agent = kitchen_agent.LocalReviewer.__new__(kitchen_agent.LocalReviewer)
    agent.calls = []
    inputs = []
    answers = iter(("1", "1 and remove cabinet", "2", "0"))

    def answer(content):
        inputs.extend(part["image"] for part in content if part["type"] == "image")
        return next(answers)

    monkeypatch.setattr(agent, "_answer", answer)
    monkeypatch.setattr(kitchen_agent, "render", lambda scene: image)
    assert [agent(image, scene, item, options, []) for _ in range(4)] == [1, 0, 0, 0]
    assert [call["valid"] for call in agent.calls] == [True, False, False, True]
    assert len(inputs) == 16
    assert inputs[1].size == inputs[2].size == inputs[3].size


def test_review_command_keeps_recording_and_depth(tmp_path, monkeypatch):
    pytest.importorskip("trimesh")
    from robovision.__main__ import main
    from robovision.scene_cli import save_result

    scene, image, objects = example()
    source = tmp_path / "source"
    output = tmp_path / "review"
    depth = np.ones((image.height, image.width), dtype=np.float32)
    save_result(
        source, scene, {"ok": True}, image, list(objects.values()), record=True, depth=depth
    )
    baseline = kitchen_review.load_photo(source)[0]
    monkeypatch.setattr(
        kitchen_review, "validate", lambda *args, **kwargs: {"ok": True, "issues": []}
    )
    args = ["kitchen-review", str(source), "--geometry-only", "-o", str(output)]
    main(args)
    digest, result, _, masks, measured = kitchen_review.load_photo(output / "source")
    assert digest != baseline == kitchen_review.load_photo(source)[0]
    assert np.array_equal(masks["object_000"].mask, objects["object_000"].mask)
    assert np.array_equal(depth, measured)
    audit = result.evidence["kitchen_review"]
    assert audit["source_recording"] == baseline
    assert audit["counts"] == {"added": 1}
    assert audit["calls"] == []
    with pytest.raises(SystemExit):
        main(args)
    (source / "frames/00000000.png").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        kitchen_review.load_photo(source)


def test_refit_recovers_an_open_shelf_and_checks_headroom():
    from robovision.kitchen import _blocks

    scene, image, objects = example()
    item = objects["object_000"]

    def cabinet(clearance):
        levels = (0.45, 0.45 + clearance)
        host = Node.aligned(
            "cupboard",
            "cabinet",
            _blocks("cabinet", 0.8, 0.4, 1.3, (110, 95, 80), levels),
            (0, 2, 0.4),
            role="support",
            evidence={"shelf_tops_m": [*levels, 1.3]},
        )
        return replace(scene, nodes=(host,))

    args = ("object_000", item, np.asarray(image))
    assert not kitchen_review.candidates(cabinet(0.25), *args)
    options = kitchen_review.candidates(cabinet(0.25), *args, refit=True)
    assert options and options[0].evidence["support_height_m"] == pytest.approx(0.85)
    assert box(options[0].place).bottom == pytest.approx(0.85)
    higher = kitchen_review.candidates(cabinet(0.05), *args, refit=True)
    assert higher and all(box(n.place).bottom >= 0.90 - 1e-6 for n in higher)


def test_refit_turns_a_long_object_without_replacing_the_custom_model():
    scene, image, _ = example()
    # A broad, low silhouette from an asset initially pointing away from the camera.
    mask = np.zeros((200, 300), bool)
    mask[132:143, 100:201] = True
    item = Instance("cutting board", 0.9, mask)
    current = Node.aligned(
        "board",
        item.label,
        _proxy((0.11, 0.50, 0.04), (120, 100, 90), False),
        (0.35, 2, 0.85),
        evidence={"mask_xyxy": list(item.box), "geometry": "custom"},
    )
    scene = replace(scene, nodes=(*scene.nodes, current))
    args = (scene, "board", item, np.asarray(image), current)
    assert not kitchen_review.candidates(*args)
    best = kitchen_review.candidates(*args, refit=True)[0]
    assert best.record == current.record
    assert best.yaw == pytest.approx(np.pi / 2)
    assert best.evidence["mask_iou"] > 0.6
    assert current.evidence.get("support_height_m") is None

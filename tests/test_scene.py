import json
from dataclasses import replace

import numpy as np
import pytest
import roboassets as ra

import robovision as rv

CAM = rv.Camera((400, 400, 160, 120), (0, -0.8, -0.6), 1.0)


def block(name, point, size=(0.1, 0.1, 0.1), *, role="object", yaw=0.0, mass=0.3):
    part = ra.Part(
        "brick",
        (0, 0, size[2] / 2),
        size,
        ra.Finish((90, 80, 140)),
        "body" if mass else "fixed",
        mass,
    )
    ggg = ra.ggg.dumps(ra.Asset("block", (part,)), inline=True)
    return rv.Node.aligned(name, "block", ggg, point, yaw, role=role)


def test_scene_roundtrip_and_edited_pose(tmp_path):
    desk = block("table", (0, 1, 0), (0.8, 0.5, 0.4), mass=0, role="support")
    cube = block("one", (0.1, 1, 0.4), yaw=0.7)
    scene = rv.Scene(CAM, (desk, cube, replace(cube, name="two", translation=(-0.1, 1, 0.4))))
    out = tmp_path / "scene"
    doc = scene.save(out)
    assert len(list((out / "assets").glob("*"))) == 2
    assert rv.Scene.load(out) == scene
    assert len(scene.relations()) == 3
    doc["objects"][1]["translation_m"][2] = 0.6
    (out / "scene.json").write_text(json.dumps(doc))
    assert len(rv.Scene.load(out).relations()) == 2
    with pytest.raises(FileExistsError):
        scene.save(out)
    next((out / "assets").glob("*")).write_bytes(b"broken")
    with pytest.raises(ValueError, match="digest"):
        rv.Scene.load(out)


def test_mug_and_wall():
    mug = rv.Node.aligned("cup", "mug", ra.ggg.recipe(reference="mug"), (0, 1, 0), np.pi / 2)
    np.testing.assert_allclose(mug.place.bounds.mean(axis=0), [0, 1, 0.053], atol=1e-8)
    bead = block("bead", (0, 0.978, 0.004), (0.01,) * 3)
    wall = block("wall", (0, 2, 0), (4, 0.1, 2), role="wall", mass=0)
    clock = block("clock", (0, 1.9, 1), mass=0)
    scene = rv.Scene(CAM, (mug, bead, clock, wall))
    edges = [tuple(row.values()) for row in scene.relations()]
    assert ("bead", "inside", "cup") in edges
    assert ("clock", "mounted_candidate", "wall") in edges
    with pytest.raises(ValueError):
        rv.Scene(CAM, (clock, clock))


def test_overlap_and_support():
    desk = block("table", (0, 0, 0), (0.8, 0.5, 0.4), mass=0, role="support")
    stable = block("stable", (0, 0, 0.4), yaw=0.7)
    assert rv.validate(rv.Scene(CAM, (desk, stable)))["ok"]
    edge = block("edge", (0.41, 0, 0.4))
    below = block("below", (1, 0, -0.05))
    conflict = block("other", (0, 0.01, 0.4))
    report = rv.validate(rv.Scene(CAM, (desk, edge, stable, below, conflict)))
    assert {e["kind"] for e in report["issues"]} == {"overhang", "below_ground", "intersection"}
    parallel = [
        block(f"part{i}", (i * 0.1, -i * 0.1, 0), (0.6, 0.05, 0.05), yaw=0.785) for i in range(2)
    ]
    assert rv.validate(rv.Scene(CAM, parallel))["ok"]


def test_physics_probe():
    pytest.importorskip("robophysics")
    cube = block("cube", (0, 1, 0))
    tower = rv.Scene(CAM, (cube, block("upper", (0, 1, 0.1))))
    report = rv.validate(tower, steps=80)
    assert report["ok"] and report["simulation"]["status"] == "simulated"
    falling = rv.Scene(CAM, (replace(cube, translation=(0, 1, 0.08)),))
    report = rv.validate(falling, steps=80)
    assert {e["kind"] for e in report["issues"]} == {"unsupported", "unstable"}
    assert report["simulation"]["peak_displacement_m"]["cube"] > 0.07
    assert falling.nodes[0].translation[2] == 0.08


def test_bounded_refinement():
    left = block("a", (0, 0, 0))
    right = block("b", (0.09, 0, 0))
    top = block("c", (0, 0, 0.11))
    scene = rv.Scene(CAM, (left, right, top))
    assert rv.refine(scene, limit=0.002) == scene
    fixed = rv.refine(scene, limit=0.02)
    assert rv.validate(fixed)["ok"]
    assert all(np.linalg.norm(n.evidence["adjustment_m"]) <= 0.02 for n in fixed.nodes)
    assert not rv.validate(scene)["ok"]
    assert rv.refine(fixed) == fixed


def test_joint_push_separates_a_tight_row():
    row = rv.Scene(
        CAM, tuple(block(f"part{i}", (x, 0, 0)) for i, x in enumerate((0, 0.1, 0.18, 0.28)))
    )
    assert not rv.validate(rv.refine(row))["ok"]
    result = rv.refine(row, joint=True, limit=0.015)
    assert rv.validate(result)["ok"]
    for a, b in zip(row.nodes, result.nodes, strict=True):
        assert a.record == b.record and a.yaw == b.yaw
        assert np.linalg.norm(np.array(b.translation) - a.translation) <= 0.015
    assert rv.refine(row, joint=True, limit=0.002) == row
    constrained = rv.Scene(CAM, (block("fixed", (0, 0, 0), mass=0), *row.nodes[1:]))
    changed = rv.refine(constrained, joint=True)
    assert changed.nodes[0] == constrained.nodes[0]


def test_compound_gap_can_be_cleared_inside_outer_bounds():
    # Two rails leave an opening wide enough for a small block.
    finish = ra.Finish((64, 90, 140))
    body = ra.Part("body_box", (0, 0, 0.05), (0.30, 0.20, 0.10), finish, "body", 0.4, visible=False)
    rails = tuple(
        ra.Part(f"rail_{i}", (x, 0, 0.05), (0.08, 0.20, 0.10), finish, "body", collision=False)
        for i, x in enumerate([-0.11, 0.11])
    )
    asset = ra.Asset("rails", (body, *rails), compound=True)
    rails_node = rv.Node.aligned("rails", "rails", ra.ggg.dumps(asset, inline=True), (0, 0, 0))
    inner = block("inner", (0.04, 0, 0), (0.08, 0.08, 0.08))
    scene = rv.Scene(CAM, (rails_node, inner))
    assert not rv.validate(scene)["ok"]
    assert rv.refine(scene, limit=0.002) == scene
    repaired = rv.refine(scene, limit=0.008)
    assert rv.validate(repaired)["ok"]
    assert all(np.linalg.norm(n.evidence["adjustment_m"]) <= 0.008 for n in repaired.nodes)


def test_bridge_supported_by_disjoint_contacts():
    legs = [
        block(f"leg{i}", (x, 0, 0), (0.04, 0.15, 0.1), role="support", mass=0)
        for i, x in enumerate([-0.11, 0.11])
    ]
    plank = block("plank", (0, 0, 0.1), (0.30, 0.1, 0.03))
    assert rv.validate(rv.Scene(CAM, (*legs, plank)))["ok"]
    one = rv.validate(rv.Scene(CAM, (legs[0], plank)))
    assert [x["kind"] for x in one["issues"]] == ["overhang"]


def test_oriented_refusion_keeps_group_and_budget(monkeypatch):
    from robovision import movie

    initial = rv.Scene(
        CAM,
        tuple(
            replace(block(f"parcel_{i}", (0, y, 0)), evidence={"support_candidate": "ground"})
            for i, y in enumerate((0.1, 0.155, 0.21, 0.5))
        ),
    )

    def rescan(track, views, registration, camera, options):
        assert options["orient"]
        return block(track.name, (shift, track.translation[1], 0), size=(0.11, 0.05, 0.09))

    monkeypatch.setattr(movie, "_scan", rescan)

    def retry():
        return movie._retry_contacts(initial, initial, (), initial.nodes, None, {}, 0.01)

    shift = 0.002
    improved = retry()
    assert rv.validate(improved)["ok"]
    assert improved.evidence["oriented_refit"] == ["parcel_0", "parcel_1", "parcel_2"]
    assert improved.nodes[-1] is initial.nodes[-1]
    shift = 0.02
    assert retry() is initial
    assert movie._retry_contacts(initial, improved, (), (), None, {}, 0.01) is improved


def test_rebalance_overhang_within_displacement_budget():
    base = block("base", (0, 0, 0), (0.24, 0.18, 0.10), role="support", mass=0)
    upper = block("parcel", (0.132, 0, 0.10), (0.09, 0.08, 0.05), yaw=0.2)
    scene = rv.Scene(CAM, (base, upper))
    assert [i["kind"] for i in rv.validate(scene)["issues"]] == ["overhang"]
    assert rv.refine(scene, limit=0.009) == scene
    fixed = rv.refine(scene, limit=0.02)
    assert rv.validate(fixed)["ok"]
    assert fixed.nodes[0] == base and fixed.nodes[1].record == upper.record
    adjustment = fixed.nodes[1].evidence["adjustment_m"]
    assert -0.02 < adjustment[0] < -0.012 and adjustment[-1] == 0
    assert rv.refine(fixed) == fixed
    fixed_upper = block("static", (0.132, 0, 0.10), (0.09, 0.08, 0.05), mass=0)
    frozen = rv.Scene(CAM, (base, fixed_upper))
    assert rv.refine(frozen) == frozen
    pytest.importorskip("robophysics")
    assert rv.validate(fixed, steps=100)["ok"]

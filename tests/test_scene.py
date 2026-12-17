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

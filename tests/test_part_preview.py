"""GLB geometry and motion agree with GGG in the local scan frame."""

import io
import json
import struct

import numpy as np
import pytest
import roboassets as ra
from scipy.spatial.transform import Rotation

import robovision as rv
from robovision.parts import bind_parts
from robovision.scene import _check_visual


def proposal():
    part = ra.Part(
        "shell", (0.12, 0.07, 0.08), (0.24, 0.14, 0.16), ra.Finish((132, 155, 161)), "body", mass=2
    )
    node = rv.Node(
        "console", "device", ra.ggg.dumps(ra.Asset("scan", (part,)), inline=True), (0, 0, 0)
    )
    from hashlib import sha256

    ctrl = {
        "kind": "push",
        "positions": [0.0, 0.001, 0.003, 0.004, 0.002, 0.0],
        "footprint_m": [[[0.02, 0.02], [0.06, 0.04]]],
        "fit": {"residual_m": 0.0002, "coverage": 1.0, "outline_iou": 0.98, "cells": 96},
    }
    dial = {
        **ctrl,
        "kind": "dial",
        "positions": [0, 0.4, 1.3, 3.6, 2.0, 0.0],
        "footprint_m": [[[0.13, 0.05], [0.19, 0.11]]],
        "dial": {
            "center_m": [0.16, 0.0, 0.08],
            "index_m": [0.018, 0.001],
            "axis": [0.0, -1.0, 0.0],
            "radius_m": 0.03,
            "thickness_m": 0.02,
        },
    }
    spec = {
        "face": "-y",
        "asset_sha256": sha256(node.record).hexdigest(),
        "controls": {"key": ctrl, "spin": dial},
    }
    plan = {"schema": "robovision/parts/2", "objects": {"console": spec}}
    (bound,) = bind_parts([node], plan)
    report = {"bounds_m": node.place.asset.bounds.tolist(), "frames": 6, "face_grid_hw": [80, 120]}
    return rv.PartDiscovery(bound, plan, report)


def read(data):
    _check_visual(data)
    json_size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + json_size])

    def values(i):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        return np.frombuffer(
            data, dtype="<f4", offset=28 + json_size + v["byteOffset"], count=v["byteLength"] // 4
        ).reshape(a["count"], -1)

    return doc, values


def test_link_transforms(tmp_path):
    d = proposal()
    d.report["time_s"] = [0.4, 0.5, 0.55, 0.8, 1.1, 1.5]
    report = d.save(tmp_path / "demo", preview=True)
    assert report["preview"]["timing"] == "recorded"
    raw = (tmp_path / "demo" / "preview.glb").read_bytes()
    doc, data = read(raw)
    (animation,) = doc["animations"]
    asset = d.node.place.asset
    rotation = Rotation.from_quat(doc["nodes"][0]["rotation"])
    np.testing.assert_allclose(rotation.apply([0.4, 0.5, 0.6]), [0.4, 0.6, -0.5])
    for channel in animation["channels"]:
        sampler = animation["samplers"][channel["sampler"]]
        np.testing.assert_allclose(
            data(sampler["input"])[:, 0], np.subtract(d.report["time_s"], 0.4)
        )
        group = doc["nodes"][channel["target"]["node"]]
        j = next(j for j in asset.joints if j.name == group["extras"]["joint"])
        poses = data(sampler["output"])
        for i, q in enumerate(d.plan["objects"]["console"]["controls"][j.name]["positions"]):
            matrix = j.transform(q)
            for k in group["children"]:
                node = doc["nodes"][k]
                p = next(p for p in asset.parts if p.name == node["name"])
                if j.pivot:
                    xyz = (
                        Rotation.from_quat(poses[i]).apply(node["translation"])
                        + group["translation"]
                    )
                else:
                    xyz = poses[i] + node["translation"]
                np.testing.assert_allclose(
                    xyz, matrix[:3, :3] @ p.center + matrix[:3, 3], atol=1e-7
                )
    tm = pytest.importorskip("trimesh")
    scene = tm.load(io.BytesIO(raw), file_type="glb", process=False)
    np.testing.assert_allclose(scene.bounds, [[0, 0, -0.14], [0.24, 0.16, 0.0003]], atol=0.0005)


def test_gaps_do_not_interpolate_hidden_controls(tmp_path):
    d = proposal()
    d.plan["objects"]["console"]["controls"]["spin"]["positions"][3] = None
    info = d.save(tmp_path / "demo", preview=True, fps=25)
    assert info["preview"]["static_joints"] == ["spin"]
    doc, data = read((tmp_path / "demo" / "preview.glb").read_bytes())
    (sampler,) = doc["animations"][0]["samplers"]
    np.testing.assert_allclose(data(sampler["input"])[:, 0], np.arange(6) / 25)
    with pytest.raises(ValueError, match="rate"):
        d.save(tmp_path / "bad", preview=True, fps=0)
    assert not (tmp_path / "bad").exists()


def test_single_texture_with_per_link_uv(tmp_path):
    from dataclasses import replace

    from PIL import Image

    proposal0 = proposal()
    proposal0.save(tmp_path / "plain", preview=True)
    plain, _ = read((tmp_path / "plain/preview.glb").read_bytes())
    assert "images" not in plain
    original = np.random.default_rng(22).integers(0, 255, (54, 81, 3), dtype=np.uint8)
    textured = replace(proposal0, texture=original)
    info = textured.save(tmp_path / "color")
    assert info["preview"]["appearance"]
    assert (tmp_path / "plain/model.ggg").read_bytes() == (
        tmp_path / "color/model.ggg"
    ).read_bytes()
    raw = (tmp_path / "color/preview.glb").read_bytes()
    doc, array = read(raw)
    (image,) = doc["images"]
    assert image["mimeType"] == "image/png"
    offset = 28 + struct.unpack_from("<I", raw, 12)[0]
    view = doc["bufferViews"][image["bufferView"]]
    start = offset + view["byteOffset"]
    pixels = Image.open(io.BytesIO(raw[start : start + view["byteLength"]]))
    np.testing.assert_array_equal(pixels, original)
    key = next(n for n in doc["nodes"] if n["name"] == "key_0")
    primitives = doc["meshes"][key["mesh"]]["primitives"]
    (uv,) = [
        array(p["attributes"]["TEXCOORD_0"]) for p in primitives if "TEXCOORD_0" in p["attributes"]
    ]
    np.testing.assert_allclose(uv.min(axis=0), [0.02 / 0.24, 0.75])
    np.testing.assert_allclose(uv.max(axis=0), [0.06 / 0.24, 0.875])


def test_surface_tracks_physics_and_checks_digest(tmp_path):
    from dataclasses import replace

    pytest.importorskip("robographics")
    d = replace(proposal(), texture=np.full((80, 120, 3), [40, 129, 185], np.uint8))
    d.report.update(schema="robovision/discovery/1", object=d.node.name)
    d.save(tmp_path / "surface")
    skin = rv.PartSkin.load(tmp_path / "surface")
    np.testing.assert_array_equal(skin.image, d.texture)
    vis = ra.Visuals([d.node.place])
    labels = vis.labels.copy()
    display = skin.attach(vis, d.node)
    assert vis.labels == labels
    assert len(display._moving) == 1
    joint, pose = display._moving[0]
    display.update({"key": 0.003})
    np.testing.assert_allclose(pose, d.node.place.root @ joint.transform(0.003))
    model = replace(d.node.place.asset, name="other")
    different = replace(d.node, record=ra.ggg.dumps(model, inline=True))
    with pytest.raises(ValueError, match="match"):
        skin.attach(vis, different)
    (tmp_path / "surface/preview.glb").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum"):
        rv.PartSkin.load(tmp_path / "surface")


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_preview_excludes_only_shared_link_walls(axis):
    from dataclasses import replace

    from robovision.part_preview import _neighbors, _surface

    large = ra.Part("large", (0, 0, 0), (1, 1, 1), ra.Finish((132, 155, 161)), "fixed")
    pos = np.zeros(3)
    pos[axis] = 0.75
    small = replace(large, name="small", size=(0.5, 0.5, 0.5), center=tuple(pos))

    def areas(parts):
        faces = _neighbors(parts)
        result = []
        for part in parts:
            area = 0
            for points, normals, _ in _surface(part, faces):
                a, b, c = points.reshape(-1, 3, 3).transpose(1, 0, 2)
                crossed = np.cross(b - a, c - a)
                signed = (crossed * normals[::3]).sum(axis=1) / 2
                assert np.all(signed > 0)
                area += signed.sum()
            result.append(area)
        return result

    np.testing.assert_allclose(areas([large, small]), [5.75, 1.25])
    np.testing.assert_allclose(areas([large, replace(small, link="button", mass=0.1)]), [6, 1.5])
    np.testing.assert_allclose(areas([large, replace(small, collision=False)]), [6, 1.5])
    np.testing.assert_allclose(areas([large, replace(small, center=tuple(pos * 1.01))]), [6, 1.5])

import json
from hashlib import sha256

import numpy as np
import pytest
from PIL import Image

import robovision as rv
from robovision import scene_cli
from robovision.kitchen import recover_fixtures
from robovision.spatial import box

K = (200, 200, 120, 80)
UP = (0, -1, 0)


def example():
    rgb = np.full((200, 240, 3), 155, np.uint8)
    depth = np.full(rgb.shape[:2], 2.0)

    def rect(label, x, y, w, h):
        mask = np.zeros(depth.shape, bool)
        mask[y : y + h, x : x + w] = True
        return rv.Instance(label, 0.92, mask)

    counter = rect("countertop", 90, 98, 135, 5)
    fridge = rect("refrigerator", 8, 12, 56, 168)
    bottle = rect("bottle", 120, 75, 8, 22)
    unknown = rect("unknown", 185, 86, 16, 12)
    missing = rect("apple", 95, 85, 8, 10)
    depth[missing.mask] = 0
    return rgb, depth, [counter, fridge, bottle, unknown, missing, fridge]


def test_room_detections_keep_identity_geometry_and_support():
    rgb, depth, items = example()
    scene = rv.capture(
        rgb, kitchen=True, depth=depth, instances=items, intrinsics=K, up=UP, height=1
    )
    by_name = {node.name: node for node in scene.nodes}
    assert scene.evidence["detections"] == 6
    assert scene.evidence["scale_source"] == "sensor"
    assert {i["name"]: i["reason"] for i in scene.evidence["skipped"]} == {
        "object_004": "insufficient_depth",
        "object_005": "duplicate",
    }
    assert by_name["object_001"].place.asset.joints
    assert by_name["object_002"].evidence["design"] == "bottle"
    assert by_name["object_003"].evidence["geometry"] == "box_proxy"
    for key in ["object_002", "object_003"]:
        assert by_name[key].evidence["support"] == "object_000"
        assert box(by_name[key].place).bottom == pytest.approx(box(by_name["object_000"].place).top)
    assert rv.validate(scene)["ok"]


def test_scene_command_keeps_all_masks_and_closed_pose_previews(tmp_path):
    pytest.importorskip("trimesh")
    rgb, depth, items = example()
    Image.fromarray(rgb).save(tmp_path / "source.png")
    np.save(tmp_path / "depth.npy", depth)
    rows = []
    for i, item in enumerate(items):
        path = tmp_path / f"{i}.png"
        Image.fromarray(item.mask).save(path)
        rows.append({"label": item.label, "mask": path.name})
    manifest = tmp_path / "instances.json"
    manifest.write_text(json.dumps(rows))
    dest = tmp_path / "scene"
    scene_cli.run(
        tmp_path / "source.png",
        dest,
        kitchen=True,
        instances=manifest,
        depth=tmp_path / "depth.npy",
        up=UP,
        height=1,
        intrinsics=K,
    )
    take = json.loads((dest / "recording.json").read_text())
    frame = take["frames"][0]
    assert len(frame["objects"]) == len(items)
    for obs in frame["objects"].values():
        assert sha256((dest / obs["mask"]).read_bytes()).hexdigest() == take["sha256"][obs["mask"]]
    models = json.loads((dest / "studio-models.json").read_text())
    for node in rv.Scene.load(dest).nodes:
        assert node.visual is None
        key = models[sha256(node.record).hexdigest()]
        raw = (dest / "assets" / (key + ".glb")).read_bytes()
        assert raw[:4] == b"glTF" and sha256(raw).hexdigest() == key


def test_recovery_respects_threshold_and_existing_masks():
    rgb, _, items = example()

    def model(rgb, alpha, threshold, min_area, *, labels):
        assert threshold == 0.43 and "dishwasher" in labels
        return [
            rv.Instance("dishwasher", 0.65, items[1].mask),
            rv.Instance("faucet", 0.5, items[2].mask),
            items[3],
        ]

    recovered = recover_fixtures(model, Image.fromarray(rgb), items[:2], 0.43)
    assert [i.label for i in recovered] == ["countertop", "refrigerator", "faucet"]


def test_kitchen_needs_valid_scale_and_supported_placements():
    rgb, depth, items = example()
    for opts in ({"tabletop": True}, {"mesh": True}, {"allow_unanchored": True}):
        with pytest.raises(ValueError, match="ground frame"):
            rv.capture(rgb, kitchen=True, instances=items, depth=depth, **opts)
    with pytest.raises(ValueError, match="No supported placements"):
        rv.capture(
            rgb, kitchen=True, instances=items[2:3], depth=depth, intrinsics=K, up=UP, height=1
        )


def test_fixed_faucet_is_supported_at_mount_not_spout():
    from dataclasses import replace

    import roboassets as ra

    from robovision.capture import _proxy

    camera = rv.Camera(K, UP, 1.0)
    top = rv.Node.aligned(
        "worktop", "countertop", _proxy((1, 0.6, 0.8), (120, 130, 140), True), (0, 0, 0)
    )
    # The spout projects beyond this single bolted foot.
    tap = rv.Node("tap", "faucet", ra.ggg.recipe(reference="faucet"), (0, 0, 0.8), yaw=0.2)
    assert rv.validate(rv.Scene(camera, (top, tap)))["ok"]
    off = replace(tap, translation=(0, 0.33, 0.8))
    assert "overhang" in [
        issue["kind"] for issue in rv.validate(rv.Scene(camera, (top, off)))["issues"]
    ]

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


def test_worker_stream_keeps_models_and_continues_after_error(tmp_path, monkeypatch, capsys):
    from io import StringIO

    from robovision import kitchen_worker

    calls = []

    class Worker:
        def __init__(self, **options):
            calls.append("load")

        def warm_physics(self):
            calls.append("warm")

        def process(self, image, output, *, steps):
            calls.append((image.name, output, steps))
            if image.name == "bad.png":
                raise ValueError("No support")
            return {"output": str(output)}

    monkeypatch.setattr(kitchen_worker, "KitchenWorker", Worker)
    monkeypatch.setattr(kitchen_worker.sys, "stdin", StringIO("bad.png\nok.png\n"))
    with pytest.raises(SystemExit) as result:
        kitchen_worker.run(["-"], tmp_path, device="cuda", steps=100, threads=1)
    assert result.value.code == 1
    assert calls == [
        "load",
        "warm",
        ("bad.png", tmp_path / "bad", 100),
        ("ok.png", tmp_path / "ok", 100),
    ]
    load, bad, ok = map(json.loads, capsys.readouterr().out.splitlines())
    assert (
        "load_seconds" in load
        and bad["error"] == "No support"
        and ok["output"] == str(tmp_path / "ok")
    )


def test_worker_uses_new_masks_and_records_time(tmp_path, monkeypatch):
    pytest.importorskip("trimesh")
    from robovision import kitchen_worker

    rgb, depth, items = example()
    calls = []

    def detector(frame, *, threshold):
        calls.append(frame.getpixel((0, 0)))
        return items

    def capture(frame, **options):
        return rv.capture(frame, intrinsics=K, up=UP, height=1, **options)

    monkeypatch.setattr(kitchen_worker, "capture", capture)
    monkeypatch.setattr(kitchen_worker, "Segmenter", lambda *args, **kw: detector)
    monkeypatch.setattr(kitchen_worker, "IndoorDepth", lambda **kw: lambda frame: depth)
    monkeypatch.setattr(detector, "model", lambda *a, **kw: [], raising=False)
    monkeypatch.setattr(kitchen_worker, "_compact", lambda model: None)
    worker = kitchen_worker.KitchenWorker()
    for i in (0, 1):
        rgb[0, 0] = i
        output = tmp_path / str(i)
        result = worker.process(rgb, output, steps=0)
        assert result["steps"] == 0 and result["placed"] == 4
        assert rv.Scene.load(output).evidence["pipeline"] == "fitted"
        assert json.loads((output / "timing.json").read_text())["seconds"] > 0
        with pytest.raises(ValueError, match="new scene"):
            worker.process(rgb, output)
    assert calls == [(0, 0, 0), (1, 1, 1)]


def test_island_top_and_interpenetrating_cabinets_are_not_placed_twice():
    rgb, depth, items = example()
    mask = np.zeros_like(depth, bool)
    mask[98:180, 90:225] = True
    shelves = np.zeros_like(mask)
    shelves[5:36, 50:130] = True
    nested = np.zeros_like(mask)
    nested[6:35, 100:155] = True
    scene = rv.capture(
        rgb,
        depth=depth,
        intrinsics=K,
        up=UP,
        height=1.2,
        kitchen=True,
        instances=[
            items[0],
            rv.Instance("kitchen island", 0.9, mask),
            rv.Instance("cabinet", 0.9, shelves),
            rv.Instance("cabinet", 0.8, nested),
        ],
    )
    assert {row["reason"] for row in scene.evidence["skipped"]} == {
        "duplicate",
        "overlapping_cabinet",
    }


def test_floor_fallback_ignores_wall_and_respects_mask():
    from robovision.kitchen import floor_candidates

    y, x = np.indices((100, 140))
    # A front-facing wall with a horizontal floor in the lower rows.
    d = np.where(y < 60, 3.0, 100 / np.maximum(1, y - 20))
    region = x > 20
    floor = floor_candidates(d, region, (100, 100, 70, 20))
    assert not floor[:59].any()
    assert not floor[~region].any()
    assert floor[65:95, 25:125].all()


def test_cabinets_support_nearby_worktops_at_different_heights():
    rgb, depth, _ = example()
    items = []
    for x, y in [(10, 80), (140, 100)]:
        for label, first, last in [("countertop", y, y + 5), ("cabinet", y + 5, 180)]:
            mask = np.zeros_like(depth, bool)
            mask[first:last, x : x + 80] = True
            items.append(rv.Instance(label, 0.95, mask))
    scene = rv.capture(
        rgb, kitchen=True, instances=items, depth=depth, intrinsics=K, up=UP, height=1
    )
    assert rv.validate(scene)["ok"]
    bounds = {node.name: box(node.place) for node in scene.nodes}
    assert bounds["object_001"].top == pytest.approx(bounds["object_000"].bottom)
    assert bounds["object_003"].top == pytest.approx(bounds["object_002"].bottom)
    assert bounds["object_001"].top - bounds["object_003"].top == pytest.approx(0.2)


def test_live_preview_pairs_boxes_and_meshes_without_recording(tmp_path, monkeypatch):
    from base64 import b64decode
    from io import BytesIO

    from robovision.camera_worker import preview

    pytest.importorskip("trimesh")
    monkeypatch.chdir(tmp_path)
    rgb, depth, items = example()

    class Worker:
        def reconstruct(self, frame):
            assert frame.size == (240, 200)
            scene = rv.capture(
                frame, kitchen=True, depth=depth, instances=items, intrinsics=K, up=UP, height=1
            )
            return items, scene, 0.0

    image = BytesIO()
    rgb[:25] = 80
    Image.fromarray(rgb).save(image, "JPEG")
    result = json.loads(json.dumps(preview(Worker(), image.getvalue())))
    assert not result["issues"]
    assert result["detections"][2]["box"] == [120, 75, 128, 97]
    parts = {o["name"]: o for o in result["objects"]}
    assert parts[result["detections"][2]["name"]]["design"] == "bottle"
    assert result["detections"][4]["name"] not in parts
    for part in parts.values():
        assert b64decode(result["models"][part["model"]])[:4] == b"glTF"
    assert not list(tmp_path.iterdir())


def test_live_preview_rejects_invalid_input_and_recovers():
    from io import BytesIO

    from robovision.camera_worker import preview

    class Missing:
        def reconstruct(self, frame):
            raise ValueError("private detail")

    def encode(size, fmt="JPEG"):
        stream = BytesIO()
        Image.new("RGB", size).save(stream, fmt)
        return stream.getvalue()

    worker = Missing()
    for image in (b"bad", encode((1281, 64)), encode((200, 200), "PNG")):
        assert preview(worker, image)["status"] == 400
    blank = preview(None, encode((640, 480)))
    assert blank["status"] == 422 and "lighting" in blank["error"]
    image = BytesIO()
    Image.linear_gradient("L").save(image, "JPEG")
    error = preview(worker, image.getvalue())
    assert error["status"] == 422
    assert "private" not in error["error"]


def test_cabinet_anchor_allows_front_overhang_but_clears_back_and_upper_shelf():
    from types import SimpleNamespace

    from robovision.kitchen import _seat
    from robovision.spatial import Box

    bounds = Box(np.array([0, 0, 1.5]), np.array([0.5, 0.16, 0.5]), np.eye(2))
    surfaces = [("cupboard", bounds, top, False) for top in (1.3, 1.5, 2.0)]
    obs = SimpleNamespace(label="plate", low=1.3, info={})
    center, z = _seat(obs, np.array([0, 0.08]), 0, surfaces, (0.315, 0.315, 0.05), {}, 0.1)
    assert obs.info["support"] == "cupboard" and z == 1.3
    assert center[1] + 0.315 / 2 <= 0.16 - 0.018
    obs = SimpleNamespace(label="bottle", low=1.3, info={})
    _seat(obs, np.array([0, 0]), 0, surfaces, (0.1, 0.1, 0.19), {}, 0.1)
    assert "review" in obs.info


def test_furniture_pass_disambiguates_floor_table_and_wall_storage():
    from robovision.room_fit import merge_structure

    mask = np.zeros((80, 120), bool)
    mask[40:] = True
    table = np.zeros_like(mask)
    table[20:50, 20:95] = True
    primary = [rv.Instance("countertop", 0.45, mask), rv.Instance("kitchen island", 0.48, table)]
    room = [
        rv.Instance("floor", 0.56, mask),
        rv.Instance("table", 0.65, table),
        rv.Instance("upper cabinet", 0.59, ~mask),
    ]
    merged = merge_structure(primary, room)
    assert [o.label for o in merged] == ["dining table", "cabinet"]
    np.testing.assert_array_equal(merged[0].mask, table)


def test_fitted_cabinet_native_joints_and_wall_contacts():
    import roboassets as ra

    from robovision.room_fit import storage

    case = storage(1.08, 0.32, 0.72, (150, 122, 90))
    decoded = ra.ggg.loads(ra.ggg.dumps(case, inline=True))
    np.testing.assert_allclose(np.ptp(decoded.bounds, axis=0), [1.08, 0.32, 0.72])
    assert len(decoded.joints) == 2
    assert decoded.joints[0].pivot[0] != decoded.joints[1].pivot[0]
    rgb, depth, _ = example()
    mask = np.zeros_like(depth, bool)
    mask[5:60, 65:169] = True
    scene = rv.capture(
        rgb,
        kitchen=True,
        depth=depth,
        intrinsics=K,
        up=UP,
        height=1.4,
        instances=[rv.Instance("cabinet", 0.95, mask)],
    )
    cupboard = next(n for n in scene.nodes if n.label == "cabinet")
    assert cupboard.evidence["support"] == "inferred_wall"
    assert cupboard.evidence["projection_iou"] > 0.80
    assert box(cupboard.place).bottom > 1.5
    assert rv.validate(scene)["ok"]


def test_counter_prior_only_applies_to_unscaled_monocular_depth():
    from robovision.camera import Camera
    from robovision.room_fit import room_scale

    _, depth, items = example()
    camera = Camera(K, UP, 1.4)
    prior = {"depth": "monocular", "height": "support_plane"}
    for override in [
        {"height": "supplied"},
        {"depth": "provided"},
        {"depth_anchors": []},
        {"measured_distances": []},
    ]:
        cam, metric = room_scale(camera, depth, items, {**prior, **override})
        assert cam is camera and metric is depth
    cam, scaled = room_scale(camera, depth, items, prior)
    assert cam.height_m == pytest.approx(1.4 * prior["worktop_scale"])
    np.testing.assert_allclose(scaled, depth * prior["worktop_scale"])


def test_slab_follows_visible_band_after_wall_snap():
    from robovision.camera import Camera
    from robovision.kitchen import _observe
    from robovision.room_fit import slab_height

    rgb, depth, _ = example()
    camera = Camera(K, UP, 1.5)
    mask = np.zeros_like(depth, bool)
    mask[120:135, 85:155] = True
    top = _observe("top", rv.Instance("countertop", 0.8, mask), rgb, depth, camera)
    top.high = 1.02
    assert slab_height(top, camera, np.eye(2), None) == top.high
    assert slab_height(top, camera, np.eye(2), 2.99) == pytest.approx(0.9, abs=0.02)


def test_undercounter_front_needs_depth_evidence_between_bases():
    from robovision.camera import Camera
    from robovision.capture import _proxy
    from robovision.room_fit import undercounter_bays

    camera = Camera(K, UP, 1.3)
    rgb, depth, _ = example()

    def block(name, label, x, z, width, height):
        return rv.Node.aligned(
            name,
            label,
            _proxy((width, 0.6, height), (120, 120, 120), True),
            (x, 2.3, z),
            role="support",
        )

    fixtures = [
        block("left", "cabinet", -0.6, 0, 0.6, 0.86),
        block("right", "cabinet", 0.6, 0, 0.6, 0.86),
        block("top", "countertop", 0, 0.86, 1.8, 0.04),
    ]
    (unit,) = undercounter_bays(fixtures, camera, depth, rgb)
    assert unit.evidence["geometry"] == "inferred"
    assert box(unit.place).top == pytest.approx(0.86)
    depth[:, 92:148] = 3
    assert not list(undercounter_bays(fixtures, camera, depth, rgb))


def test_island_and_cabinet_need_nearly_identical_masks_to_merge():
    from robovision.kitchen import _duplicate, _observe

    rgb, depth, _ = example()
    camera = rv.Camera(K, UP, 1.3)
    region = np.zeros_like(depth, bool)
    region[70:170, 50:180] = True

    def detect(label, mask):
        return _observe("target", rv.Instance(label, 0.8, mask), rgb, depth, camera)

    island = detect("kitchen island", region)
    assert _duplicate(island, detect("cabinet", region.copy()))
    front = region.copy()
    front[:105] = False
    assert not _duplicate(island, detect("cabinet", front))


def test_detected_tabletop_requires_shared_pixels_and_matching_height():
    from robovision.kitchen import _duplicate, _observe

    rgb, depth, _ = example()
    camera = rv.Camera(K, UP, 1.3)
    region = np.zeros_like(depth, bool)
    region[90:110, 50:180] = True
    top = _observe("slab", rv.Instance("countertop", 0.7, region), rgb, depth, camera)
    legs = region.copy()
    legs[110:170, 50:54] = True
    legs[110:170, 176:180] = True
    table = _observe("table", rv.Instance("dining table", 0.8, legs), rgb, depth, camera)
    assert _duplicate(table, top) and _duplicate(top, table)
    top.high += 0.3
    assert not _duplicate(table, top)

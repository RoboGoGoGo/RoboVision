"""Library selection, native contacts, and failure cases for the asset export path."""

import json
from pathlib import Path

import numpy as np
import pytest
import roboassets as ra
from PIL import Image

import robovision as rv
from robovision.__main__ import main
from robovision.preview import _mesh
from robovision.recording import Writer
from robovision.segment import Instance

cv = pytest.importorskip("cv2")
pytest.importorskip("trimesh")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "images"
VIEWS = sorted((EXAMPLES / "twin").glob("view-*.png"))
CAMERAS = [(224 / np.tan(np.deg2rad(f / 2)),) * 2 + (223.5, 223.5) for f in (36, 34, 24)]
BOX = EXAMPLES / "box"
K_BOX = (1066.778, 1067.487, 312.9869, 241.3109)


def test_shape_and_color_are_both_evidence():
    observed = rv.isolate(VIEWS[0])
    rows = rv.rank_products(observed)
    assert rows[0]["reference"] == "milk_bottle"
    assert rows[0]["profile_iou"] > 0.96
    assert rv.rank_products(VIEWS, family="bottles")[0]["reference"] == "milk_bottle"
    assert rv.rank_products(VIEWS[0], limit=1) == rows[:1]
    changed = rv.Subject(np.full_like(observed.rgb, (208, 42, 39)), observed.mask, observed.method)
    recolored = rv.rank_products(changed, limit=300)
    milk = next(r for r in recolored if r["reference"] == "milk_bottle")
    assert milk["color_agreement"] < rows[0]["color_agreement"] - 0.25
    assert recolored[0]["reference"] != "milk_bottle"


def test_blind_product_retrieval_native_roundtrip(tmp_path):
    target = tmp_path / "result"
    stock = ra.ggg.dumps(ra.load("milk_bottle"), inline=True)
    result = rv.export_twin(VIEWS, target, intrinsics=CAMERAS, preview=True)
    assert result["reference"] == "milk_bottle"
    assert result["selection"] == "appearance"
    assert result["identity_verified"] is False
    assert {"catalog_scale", "radial_axis_clearance", "fixed_closure"} <= set(result["warnings"])
    assert result["label"] == "product" and result["scale_source"] == "catalog"
    assert min(result["metrics"]["per_view_iou"]) > 0.975
    node = rv.Node.from_scan(target)
    asset = node.place.asset
    assert asset.radial and asset.name == "milk_bottle"
    assert result["collision"] == "radial_profile"
    assert result["radial"]["sections_m"] == [list(s) for s in asset.radial.sections]
    assert asset.radial.capacity < 3e-9
    z, radius, _ = np.asarray(asset.radial.sections).T
    # The rolled lip sits above the shoulder and below the seal in RoboAssets 0.21.
    np.testing.assert_allclose(
        np.interp([0.08, 0.216, 0.221, 0.25], z, radius),
        [0.043, 0.029504, 0.024, 0.026623],
        atol=0.0005,
    )
    assert ra.load("milk_bottle").markings and not asset.markings
    assert {p.name for p in asset.parts if p.visible} >= {"cap", "label", "body", "seal"}
    mesh = _mesh(node.visual)
    np.testing.assert_allclose(mesh.bounds, asset.bounds, atol=1e-6)
    # No melted neck, no photo plane, no background colors in the texture.
    v = mesh.vertices
    assert np.max(np.linalg.norm(v[v[:, 2] > 0.23, :2], axis=1)) < 0.028
    assert np.max(np.linalg.norm(v[v[:, 2] < 0.15, :2], axis=1)) == pytest.approx(0.043)
    assert mesh.visual.material.baseColorTexture.size == (64, 8)
    pbr = np.asarray(mesh.visual.material.metallicRoughnessTexture)
    for i, part in enumerate(p for p in asset.parts if p.visible):
        expected = np.rint(np.array([part.finish.roughness, part.finish.metal]) * 255)
        np.testing.assert_array_equal(pbr[4, 8 * i + 4, 1:3], expected)
    assert np.isfinite(mesh.vertex_normals).all()
    assert ra.ggg.dumps(ra.load("milk_bottle"), inline=True) == stock
    report = node.evidence["scan"]
    assert report["preview"]["input_iou"] > 0.97
    assert report["fusion"]["twin"]["heading"] == "unobserved"
    assert "world_from_asset" not in report["fusion"]
    assert json.loads((target / "twin.json").read_bytes()) == result
    rv.export_assets(target, tmp_path / "library")
    (row,) = json.loads((tmp_path / "library" / "library.json").read_bytes())["occurrences"]
    with ra.ObservationLibrary(tmp_path / "library") as lib:
        item = lib.get(row["recording"], "object")
        assert item.record() == node.record
        data = item.data["evidence"]
        assert data["reference_sha256"] == result["reference_sha256"]
        assert data["geometry"] == "library"
        assert "catalog_scale" in data["warnings"]
        assert "intrinsics" not in data
    (target / "model.glb").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        rv.Node.from_scan(target)


def test_scale_contact_print_and_cli(tmp_path, capsys):
    out = tmp_path / "product"
    main(
        [
            "twin",
            str(VIEWS[0]),
            "--reference",
            "milk_bottle",
            "--height",
            "0.24",
            "--diameter",
            "0.081",
            "--friction",
            "0.6",
            "--mass",
            "0.65",
            "--mark",
            "MILK",
            "--label",
            "test bottle",
            "--palette",
            "observed",
            "-o",
            str(out),
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["scale_source"] == "supplied_dimensions"
    assert result["mass_source"] == result["friction_source"] == "supplied"
    assert result["palette"] == "observed_parts"
    assert "catalog_scale" not in result["warnings"]
    assert not (out / "source.webp").exists() and not (out / "preview.webp").exists()
    node = rv.Node.from_scan(out)
    assert node.label == "test bottle"
    asset = node.place.asset
    np.testing.assert_allclose(np.ptp(asset.bounds, axis=0), [0.081, 0.081, 0.24])
    assert asset.markings[0].text == "MILK"
    (proxy,) = [p for p in asset.parts if p.collision]
    assert proxy.mass == 0.65 and proxy.friction == 0.6
    for p in asset.parts:
        if p.name in result["metrics"]["observed_srgb"]:
            assert list(p.finish.rgb) == result["metrics"]["observed_srgb"][p.name]
    report = node.evidence["scan"]
    assert 0.75 < report["volume_m3"] / (0.24 * np.pi * 0.0405**2) < 0.9
    assert report["physics"]["center_of_mass_m"][2] < 0.11


def test_profile_collider_and_mass_from_reloaded_asset(tmp_path):
    pytest.importorskip("robophysics")
    from roboassets.solids import body_frame

    out = tmp_path / "bottle"
    rv.export_twin(VIEWS, out, intrinsics=CAMERAS)
    node = rv.Node.from_scan(out)
    report = node.evidence["scan"]
    frame, solid = body_frame(node.place.asset)
    assert solid.volume == pytest.approx(report["volume_m3"], rel=1e-8)
    np.testing.assert_allclose(frame[:3, 3], report["physics"]["center_of_mass_m"], atol=1e-9)

    # The same probe clears the neck, intersects the body and touches the cap.
    def distance(x, z):
        point = (np.array([x, 0, z]) - frame[:3, 3]) @ frame[:3, :3]
        return solid.distance(point)[0]

    assert distance(0.032, 0.216) == pytest.approx(0.032 - 0.029504, abs=0.0001)
    assert distance(0.032, 0.09) <= 0
    assert abs(distance(0.026623, 0.248)) < 0.0001
    scene = rv.Scene(rv.Camera((500, 500, 223, 223), (0, -1, 0), 0.7), (node,))
    assert rv.validate(scene, steps=100)["ok"]


def test_real_flask_is_a_shape_donor(tmp_path):
    photos = sorted((EXAMPLES / "twin").glob("flask-*.png"))
    out = tmp_path / "flask"
    r = rv.export_twin(
        photos,
        out,
        family="flasks",
        label="water bottle",
        palette="library",
        intrinsics=(620.65, 620.65, 320, 180),
    )
    assert r["selection"] == "shape_substitute" and not r["identity_verified"]
    assert r["metrics"]["mask_iou"] > 0.92
    assert r["reference"] in {c.name for c in ra.search(family="flasks")}
    node = rv.Node.from_scan(out)
    assert node.label == "water bottle"
    assert node.place.asset.name != r["reference"]


def test_track_clip_with_first_mask_only(tmp_path):
    clip = tmp_path / "movie.avi"
    first = tmp_path / "start.png"
    video = cv.VideoWriter(str(clip), cv.VideoWriter_fourcc(*"MJPG"), 10, (448, 448))
    assert video.isOpened()
    image = np.asarray(Image.open(VIEWS[0]))
    try:
        for i in range(21):
            rgb = np.roll(image, i * 5 - 50, axis=1)
            area = rgb[:, :, 3] > 0
            if not i:
                Image.fromarray(area).save(first)
            video.write(np.where(area[:, :, None], rgb[:, :, 2::-1], 25))
    finally:
        video.release()
    out = tmp_path / "product"
    result = rv.export_twin(clip, out, mask=first, intrinsics=CAMERAS[0])
    assert result["reference"] == "milk_bottle"
    assert min(result["metrics"]["per_view_iou"]) > 0.92
    ids = [r["frame"] for r in result["tracking"]["keyframes"]]
    assert ids[0] == 0 and len(ids) >= 4
    assert ids == rv.Node.from_scan(out).evidence["scan"]["fusion"]["sweep"]["video_frames"]
    from robovision.product_detection import _image, image_digest

    assert result["tracking"]["first_frame_sha256"] == image_digest(_image(clip))
    with pytest.raises(ValueError, match="first video frame"):
        rv.export_twin(clip, tmp_path / "no-mask")


@pytest.mark.parametrize(
    "photos,options",
    [
        # The cleaner bottle is close to milk at this size and viewing angle.
        ([VIEWS[0]], {"height": 0.24, "diameter": 0.081}),
        ([VIEWS[2]], {}),
        ([VIEWS[2]] * 3, {}),
        (VIEWS, {"reference": "milk_bottle", "height": 0.06}),
        ([VIEWS[0]], {"reference": "tuna_tin"}),
    ],
)
def test_refuse_ambiguous_or_incompatible_design(tmp_path, photos, options):
    dest = tmp_path / "review"
    result = rv.export_twin(photos, dest, **options)
    assert result["status"] == "review" and result["reason"] and result["candidates"]
    assert {p.name for p in dest.iterdir()} == {"twin.json"}
    with pytest.raises(ValueError, match="review"):
        rv.export_assets(dest, tmp_path / "library")


def test_package_keeps_measured_dimensions_in_a_canonical_frame(tmp_path):
    source = tmp_path / "source"
    rv.export_box(
        BOX / "sugar.png",
        source,
        mask=BOX / "mask.png",
        label="sugar box",
        intrinsics=K_BOX,
        longest=0.176,
        mass=0.55,
        friction=0.36,
        record=True,
    )
    dest = tmp_path / "one"
    r = rv.export_twin(source, dest, mark="SUGAR", preview=True, method="blocks")
    assert r["geometry"] == "blocks" and r["selection"] == "box_fit"
    bands = r["metrics"]["bands"]
    assert 0.63 < bands["fraction_from_bottom"] < 0.8
    assert bands["top_srgb"][2] > 200 and bands["bottom_srgb"][2] < 30
    assert r["reference"] is None and r["metrics"]["mask_iou"] > 0.93
    assert r["mass_source"] == "supplied" and r["friction_source"] == "supplied"
    np.testing.assert_allclose(r["size_m"], [0.087, 0.036, 0.176], atol=0.002)
    node = rv.Node.from_scan(dest)
    assert node.label == "sugar box"
    assert any(p.name == "color_band" and not p.collision for p in node.place.asset.parts)
    scan = node.evidence["scan"]
    assert scan["proxy_boxes"] == 1
    recording = rv.Recording.load(source)
    assert scan["fusion"]["source_recording"] == recording.id
    frame = recording.data["frames"][0]
    actual = np.linalg.inv(frame["world_from_camera"]) @ scan["fusion"]["world_from_asset"]
    np.testing.assert_allclose(actual, scan["fusion"]["first_camera_from_asset"], atol=1e-8)
    for method in ("auto", "library"):
        matched = rv.export_twin(source, tmp_path / method, method=method)
        assert matched["geometry"] == "library" and matched["selection"] == "dimensions"
        assert matched["reference"] == "sugar_box"
        assert matched["size_m"] == pytest.approx(scan["size_m"])
        assert matched["metrics"]["mask_iou"] > 0.90
    mismatch = rv.export_twin(
        source, tmp_path / "mismatch", method="library", reference="jelly_box"
    )
    assert mismatch["status"] == "review"
    r = rv.export_twin(
        BOX / "sugar.png",
        tmp_path / "direct",
        longest=0.176,
        mask=BOX / "mask.png",
        intrinsics=K_BOX,
        method="blocks",
    )
    assert r["size_m"] == pytest.approx(scan["size_m"])
    assert r["collision"] == "box"


def _recording(path, shape, *, sideways=False):
    """Independent ray intersections for a can, carton and L-shaped object."""
    width, height = 240, 200
    v, u = np.indices((height, width))
    k = (380.0, 380.0, 119.5, 99.5)
    ray = np.stack([(u - k[2]) / k[0], (v - k[3]) / k[1], np.ones_like(u)], axis=2)
    items = {
        "elbow": [((0, 0, 0.02), (0.12, 0.06, 0.04)), ((-0.04, 0, 0.085), (0.04, 0.06, 0.09))],
        "package": [((0, 0, 0.10), (0.14, 0.06, 0.20))],
    }
    center = np.array([0.0, 0.0, 0.1 if shape == "package" else 0.065])
    writer = Writer(path, "scan")
    for i, a in enumerate(np.arange(8) * np.pi / 4):
        eye = center + [0.62 * np.cos(a), 0.62 * np.sin(a), 0.28]
        forward = center - eye
        forward /= np.linalg.norm(forward)
        side = np.cross(forward, [0, 0, 1])
        side /= np.linalg.norm(side)
        rot = np.stack([side, np.cross(forward, side), forward])
        world = np.eye(4)
        world[:3, :3] = rot.T
        world[:3, 3] = eye
        if sideways:
            world = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0.038], [0, 0, 0, 1]]) @ world
        dirs = ray @ rot
        if shape == "can":
            # Cylinder axis Z, diameter 76 mm, height 111 mm.
            a = (dirs[:, :, :2] ** 2).sum(2)
            b = dirs[:, :, :2] @ eye[:2]
            c = eye[:2] @ eye[:2] - 0.038**2
            root = np.sqrt(np.maximum(b * b - a * c, 0))
            t = np.maximum((-b - root) / a, (0.111 - eye[2]) / dirs[:, :, 2])
            hit = (b * b >= a * c) & (t <= (-b + root) / a) & (t <= -eye[2] / dirs[:, :, 2])
            depth = np.where(hit, t, np.inf)
        else:
            depth = np.full((height, width), np.inf)
            for pos, size in items[shape]:
                a, b = ((np.array(pos) + s * np.array(size) / 2 - eye) / dirs for s in (-1, 1))
                t = np.minimum(a, b).max(2)
                depth = np.minimum(depth, np.where(t <= np.maximum(a, b).min(2), t, np.inf))
        mask = np.isfinite(depth)
        rgb = np.zeros((height, width, 3), np.uint8)
        rgb[mask] = (185, 52, 29)
        row = writer.frame(i, rgb, depth=np.where(mask, depth, 2.0), pose=world)
        writer.observe(row, "obj", Instance("item", 0.98, mask))
    writer.finish(
        entities={"obj": {"label": "item"}},
        calibration={"intrinsics": k, "scale_source": "depth"},
        fps=10,
    )


def test_sideways_can_detected_without_family(tmp_path):
    _recording(tmp_path, "can", sideways=True)
    out = tmp_path / "instance"
    report = rv.export_twin(tmp_path, out, label="soup can")
    assert report["selection"] == "metric_profile"
    assert report["metrics"]["mask_iou"] > 0.96
    pose = np.asarray(rv.Node.from_scan(out).evidence["scan"]["fusion"]["world_from_asset"])
    assert abs(pose[0, 2]) > 0.99


def test_native_contact_support(tmp_path):
    pytest.importorskip("robophysics")
    _recording(tmp_path, "elbow")
    out = tmp_path / "parts"
    result = rv.export_twin(tmp_path, out, method="blocks")
    assert result["collision"] == "compound_boxes"
    node = rv.Node.from_scan(out)
    from roboassets.solids import body_frame

    pose, solid = body_frame(node.place.asset)
    report = node.evidence["scan"]
    np.testing.assert_allclose(pose[:3, 3], report["physics"]["center_of_mass_m"], atol=1e-6)
    assert solid.volume == pytest.approx(report["volume_m3"], rel=1e-6)
    scene = rv.Scene(rv.Camera(CAMERAS[0], (0, -1, 0), 0.7), (node,))
    assert rv.validate(scene, steps=100)["ok"]


@pytest.mark.parametrize("shape", ["can", "package", "elbow"])
def test_calibrated_solids(tmp_path, shape):
    _recording(tmp_path, shape)
    dest = tmp_path / "twin"
    options = {
        "can": {"label": "soup can", "family": "tins", "mark": "SOUP"},
        "package": {"label": "cracker box", "family": "pantry_boxes", "mark": "CRACKERS"},
        "elbow": {"method": "blocks", "limit": 4},
    }[shape]
    result = rv.export_twin(tmp_path, dest, **options)
    assert result["status"] == "built"
    assert result["scale_source"] == "depth"
    assert result["metrics"]["mask_iou"] > 0.9
    node = rv.Node.from_scan(dest)
    report = node.evidence["scan"]
    physical = node.place.asset
    if shape == "elbow":
        assert physical.compound and 2 <= report["proxy_boxes"] <= 4
        assert report["volume_m3"] < 0.8 * np.prod(result["size_m"])
        assert report["physics"]["center_of_mass_m"][2] < 0.06
    elif shape == "package":
        assert result["reference"] and not physical.compound
        assert [mark.text for mark in physical.markings] == ["CRACKERS"]
        assert node.label == "cracker box"
        np.testing.assert_allclose(result["size_m"], [0.14, 0.06, 0.2], atol=0.002)
    else:
        assert result["reference"] == "soup_tin"
        assert physical.radial and physical.markings[0].text == "SOUP"
        assert {"rim", "lid", "tab", "tongue"} <= {p.name for p in physical.parts}
        assert result["collision"] == "cylinder_envelope"
        np.testing.assert_allclose(result["size_m"], [0.076, 0.076, 0.111], atol=0.002)
    np.testing.assert_allclose(_mesh(node.visual).bounds, physical.bounds, atol=1e-6)
    if shape == "elbow":
        data = tmp_path / "frames/00000000.png"
        data.write_bytes(b"bad")
        with pytest.raises(ValueError, match="checksum"):
            rv.export_twin(tmp_path, tmp_path / "corrupt", method="blocks")


@pytest.mark.parametrize(
    "opts",
    [
        {"method": "blocks", "reference": "milk_bottle"},
        {"family": "tins", "reference": "milk_bottle"},
        {"family": "unknown"},
        {"mass": -1},
        {"diameter": np.inf},
        {"height": 0},
        {"limit": 0},
        {"mark": "\n"},
        {"friction": np.nan},
        {"mask": VIEWS},
    ],
)
def test_invalid_input_publishes_nothing(tmp_path, opts):
    with pytest.raises(ValueError):
        rv.export_twin(VIEWS[0], tmp_path / "bad", **opts)
    assert not (tmp_path / "bad").exists()

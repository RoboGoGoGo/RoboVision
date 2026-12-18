"""Photo to physical box, including texture and geometry after serialization."""

import json
from pathlib import Path

import numpy as np
import pytest
import roboassets as ra
from PIL import Image
from scipy import ndimage

import robovision as rv
from robovision.__main__ import main
from robovision.appearance import project_base_color
from robovision.preview import _mesh

pytest.importorskip("trimesh")
pytest.importorskip("cv2")

K = (710, 690, 245, 184)
SIZE = np.array([0.16, 0.09, 0.105])


def photo(eye, *, depth=False):
    # Intersect independent pinhole rays with six planes. Facets have different
    # colors and narrow stripes so orientation errors and smearing are visible.
    forward = -eye / np.linalg.norm(eye)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    y, x = np.indices((384, 512))
    rays = np.stack([(x - K[2]) / K[0], (y - K[3]) / K[1], np.ones_like(x)], -1) @ rotation
    with np.errstate(divide="ignore"):
        a, b = ((sign * SIZE / 2 - eye) / rays for sign in (-1, 1))
    enter = np.minimum(a, b)
    mask = enter.max(2) <= np.maximum(a, b).min(2)
    rgb = np.full((*mask.shape, 3), [255, 0, 255], np.uint8)
    rgb[mask] = np.eye(3, dtype=np.uint8)[enter[mask].argmax(1)] * 200
    rgb[mask & (x % 10 < 4)] //= 5
    if depth:
        return rgb, mask, enter.max(2)
    return rgb, mask


@pytest.mark.parametrize("side", [1, -1])
def test_estimated_box(tmp_path, side):
    rgb, mask = photo(np.array([side * 0.31, -0.5, 0.34]))
    scan = rv.fit_box(rgb, longest=0.16, intrinsics=K, mass=0.3, friction=0.33)
    np.testing.assert_allclose(scan.size[:2], [0.09, 0.16], atol=0.002)
    assert scan.size[2] == pytest.approx(0.105, abs=0.002)
    assert scan.mesh.is_watertight
    path = tmp_path / "package"
    report = scan.save(path, preview=True)
    assert report["projected_area_fraction"] == pytest.approx(0.5)
    assert report["preview"]["input_iou"] > 0.98
    node = rv.Node.from_scan(path)
    mesh = _mesh(node.visual)
    assert len(mesh.faces) == 12
    assert len(np.unique(mesh.vertex_normals.round(5), axis=0)) == 6
    assert np.allclose(mesh.bounds, node.place.asset.bounds, atol=1e-6)
    (body,) = [part for part in node.place.asset.parts if part.collision]
    assert body.mass == 0.3 and body.friction == 0.33
    assert np.allclose(body.size, scan.size)
    assert np.allclose(body.center, [0, 0, scan.size[2] / 2])
    pose = report["fusion"]["first_camera_from_asset"]
    pred, _ = project_base_color(mesh, pose, K, mask.shape)
    inner = ndimage.binary_erosion(mask, iterations=4)
    assert np.mean(np.abs(pred[inner].astype(float) - rgb[inner])) < 7
    atlas = np.asarray(mesh.visual.material.baseColorTexture)
    assert not ((atlas[:, :, 0] > 230) & (atlas[:, :, 2] > 230)).any()


def test_front_needs_measured_depth():
    rgb, mask = photo(np.array([0.0, -0.6, 0.0]))
    with pytest.raises(ValueError, match="three clear faces"):
        rv.fit_box(rgb, mask=mask, longest=0.16, intrinsics=K)
    scan = rv.fit_box(rgb, mask=mask, size=SIZE, intrinsics=K)
    np.testing.assert_allclose(scan.size, SIZE)
    assert scan.fusion["scale_source"] == "supplied_dimensions"
    assert scan.asset.parts[0].mass_source.uncertainty > 0


def test_reject_invalid_evidence():
    rgb, mask = photo(np.array([0.3, -0.5, 0.34]))
    for params in (
        {},
        {"longest": np.nan},
        {"size": [0.1, 0, 0.1]},
        {"size": SIZE, "longest": 0.16},
    ):
        with pytest.raises(ValueError):
            rv.fit_box(rgb, **params)
    with pytest.raises(ValueError, match="margin"):
        rv.fit_box(rgb[:, 240:], mask=mask[:, 240:], longest=0.16, intrinsics=K)
    y, x = np.indices(mask.shape)
    with pytest.raises(ValueError, match="Poor box fit"):
        rv.fit_box(rgb, mask=(x - 250) ** 2 + (y - 190) ** 2 < 100**2, longest=0.16, intrinsics=K)


def test_real_box_cli(tmp_path, capsys):
    source = Path(__file__).resolve().parents[1] / "examples/images/box"
    out = tmp_path / "box"
    main(
        [
            "box",
            str(source / "sugar.png"),
            "--mask",
            str(source / "mask.png"),
            "--intrinsics",
            "1066.778",
            "1067.487",
            "312.9869",
            "241.3109",
            "--longest",
            ".176",
            "--preview",
            "-o",
            str(out),
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["fusion"]["box"]["edge_refinements"] > 0
    assert report["preview"]["input_iou"] > 0.92
    assert report["size_m"] == pytest.approx([0.087, 0.176, 0.036], abs=0.005)
    with Image.open(out / "preview.webp") as preview:
        assert preview.size == (384, 384)
    pytest.importorskip("robophysics")
    scene = rv.Scene(rv.Camera(K, (0, -1, 0), 0.5), (rv.Node.from_scan(out),))
    result = rv.validate(scene, steps=100)
    assert result["ok"] and result["simulation"]["steps"] == 100
    elevated = rv.Node.from_scan(out, bottom=(0, 0, 0.08))
    world = ra.make_world([elevated.place])
    center = world.key("object.body", "position")
    assert world.step(steps=200)[center][2] == pytest.approx(report["size_m"][2] / 2, abs=1e-4)


def sweep(eyes=None):
    eyes = eyes or [
        [0.31, -0.5, 0.34],
        [-0.37, -0.46, 0.3],
        [-0.35, 0.48, 0.25],
        [0.30, 0.45, 0.28],
    ]
    frames, poses = [], []
    for eye in np.asarray(eyes):
        rgb, mask = photo(eye)
        frames.append(rv.Frame(rgb, K, mask))
        forward = -eye / np.linalg.norm(eye)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3, :3] = np.stack([right, np.cross(forward, right), forward])
        pose[:3, 3] = -pose[:3, :3] @ eye
        poses.append(pose)
    return frames, np.array(poses)


def test_sweep_textures_and_scale(tmp_path):
    frames, poses = sweep()
    relative = poses @ np.linalg.inv(poses[0])
    registration = rv.Registration(tuple(relative), (), "depth")
    up = poses[0, :3, 2]
    scan = rv.fit_box_views(frames, alignment=registration, up=up)
    assert scan.size == pytest.approx(SIZE[[1, 0, 2]], abs=0.001)
    assert scan.fusion["box"]["mask_iou"] > 0.97
    path = tmp_path / "multi"
    report = scan.save(path)
    assert 0.75 < report["projected_area_fraction"] < 1
    texture = report["texture"]
    assert set(texture["observed_faces"]) == {"-x", "+x", "-y", "+y", "+z"}
    assert len({row["view"] for row in texture["face_sources"].values()}) >= 2
    node = rv.Node.from_scan(path)
    assert len(_mesh(node.visual).faces) == 12
    assert len([p for p in node.place.asset.parts if p.collision]) == 1
    measured = rv.fit_box_views(frames, alignment=registration, up=up, size=SIZE)
    assert measured.size == pytest.approx(SIZE)
    calibrated = rv.fit_box_views(frames, alignment=registration, up=up, longest=0.161)
    assert max(calibrated.size) == pytest.approx(0.161)
    np.testing.assert_allclose(calibrated.fusion["camera_from_first"], relative, atol=1e-8)
    relative[:, :3, 3] *= 5
    rgb = rv.fit_box_views(
        frames, alignment=rv.Registration(tuple(relative), (), "arbitrary"), longest=max(SIZE)
    )
    assert rgb.size == pytest.approx(SIZE[[1, 0, 2]], abs=0.001)
    assert rgb.fusion["meters_per_unit"] == pytest.approx(0.2, abs=0.001)


def test_sparse_depth_checks_first_mask_with_correlated_tracking_errors():
    frames, poses = sweep()
    samples = []
    relative = poses @ np.linalg.inv(poses[0])
    relative[:, :3, 3] *= 5
    for i, pose in enumerate(poses):
        eye = -pose[:3, 3] @ pose[:3, :3]
        rgb, mask, depth = photo(eye, depth=True)
        v, u = np.nonzero(mask)
        samples.append(np.column_stack([u, v, 5 * depth[v, u]])[::100])
        if i:
            # Simulate drifting silhouettes without a strong RGB edge to snap to.
            frames[i] = rv.Frame(np.zeros_like(rgb), K, np.roll(mask, i * 3, axis=1))
    alignment = rv.Registration(tuple(relative), (), "arbitrary")
    options = {"alignment": alignment, "longest": SIZE.max()}
    scan = rv.fit_box_views(frames, samples=samples, **options)
    check = scan.fusion["box"]["first_view_check"]
    assert check["selected"] and check["landmark_observations"] > 100
    assert check["first_iou"] > check["previous_first_iou"]
    assert check["median_surface_error_fraction"] < 0.001
    assert scan.fusion["meters_per_unit"] == pytest.approx(0.2, abs=0.001)
    assert scan.size == pytest.approx(SIZE[[1, 0, 2]], abs=0.001)
    # Inconsistent depths cannot overrule the multiview solution.
    bad = [s * [1, 1, 3] for s in samples]
    fallback = rv.fit_box_views(frames, samples=bad, **options)
    assert not fallback.fusion["box"]["first_view_check"]["selected"]
    np.testing.assert_allclose(fallback.size, rv.fit_box_views(frames, **options).size)
    with pytest.raises(ValueError, match="sparse"):
        rv.fit_box_views(frames, samples=[s[:, :2] for s in samples], **options)
    with pytest.raises(ValueError, match="corresponding"):
        rv.fit_box_views(frames, samples=samples, longest=0.16)


def test_recording_reuse_and_catalog(tmp_path):
    from robovision.recording import Writer
    from robovision.segment import Instance

    frames, poses = sweep()
    writer = Writer(tmp_path, "scan")
    writer.timing = {}
    for i, (frame, pose) in enumerate(zip(frames, poses, strict=True)):
        index = i * 7 + 3
        writer.timing[index] = (0.04 * index, None)
        row = writer.frame(
            index, frame.rgb, depth=frame.mask.astype(float) * 0.59, pose=np.linalg.inv(pose)
        )
        writer.observe(row, "object_002", Instance("book", 0.7, frame.mask))
    writer.finish(
        entities={"object_002": {"label": "book"}},
        calibration={"intrinsics": K, "scale_source": "depth"},
        clock="supplied_fps",
    )
    out = tmp_path / "box"
    source = rv.Recording.load(tmp_path)
    rv.export_box(
        tmp_path, out, select="object_002", label="tea carton", mass=0.2, record=True, preview=True
    )
    take = rv.Recording.load(out)
    assert take.data["clock"] == source.data["clock"]
    assert take.data["entities"]["object_002"]["label"] == "tea carton"
    (node,) = take.scene().nodes
    assert node.record == (out / "model.ggg").read_bytes()
    assert node.visual == (out / "model.glb").read_bytes()
    for a, b in zip(take.data["frames"], source.data["frames"], strict=True):
        assert a["frame"] == b["frame"] and a["time_s"] == b["time_s"]
        assert take.read(a["rgb"]) == source.read(b["rgb"])
        assert take.read(a["depth_m"]) == source.read(b["depth_m"])
        assert np.allclose(a["objects"][node.name]["world_from_asset"], node.place.root)
        p = np.linalg.inv(a["world_from_camera"]) @ node.place.root
        _, pred = project_base_color(_mesh(node.visual), p, K, frames[0].mask.shape)
        assert (pred ^ frames[a["frame"] // 7].mask).sum() < 200
    rv.export_assets(out, tmp_path / "library")
    with ra.ObservationLibrary(tmp_path / "library") as lib:
        item = lib.get(take.id, node.name)
        assert item.record() == node.record
        evidence = item.data["evidence"]
        assert evidence["geometry"] == "box" and evidence["source_recording"] == source.id
        assert evidence["source_label"] == "book" and evidence["mass_source"] != "estimated"
        assert len(evidence["observed_faces"]) == 5
        assert "unseen_faces_solid_color" in evidence["warnings"]
    rv.export_demonstration(out, tmp_path / "episode", instruction="Inspect the carton")
    episode = rv.Episode(tmp_path / "episode")
    assert not any(row["action_valid"] for row in episode.steps)
    with pytest.raises(ValueError, match="Observation-only"):
        next(episode.training_windows())
    (tmp_path / source.data["frames"][0]["rgb"]).write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        rv.export_box(tmp_path, tmp_path / "broken", select="object_002")
    assert not (tmp_path / "broken").exists()


def test_refuse_unreliable_sweep(tmp_path):
    frames, poses = sweep()
    candidates = poses @ np.linalg.inv(poses[0])
    with pytest.raises(ValueError, match="longest edge"):
        rv.fit_box_views(frames, alignment=rv.Registration(tuple(candidates), (), "estimated"))
    with pytest.raises(ValueError, match="rigid"):
        rv.fit_box_views(frames, alignment=rv.Registration(tuple(poses), (), "depth"))
    with pytest.raises(ValueError, match="3 to 64"):
        rv.fit_box_views(frames[:2], longest=0.16)
    with pytest.raises(ValueError, match="Move the camera"):
        rv.fit_box_views(frames, alignment=rv.Registration((np.eye(4),) * 4, (), "depth"))
    frames, poses = sweep([[0.31 + v, -0.5, 0.34] for v in [0, 0.005, 0.01]])
    with pytest.raises(ValueError, match="parallax"):
        rv.fit_box_views(
            frames,
            alignment=rv.Registration(tuple(poses @ np.linalg.inv(poses[0])), (), "depth"),
            up=poses[0, :3, 2],
            size=SIZE,
        )
    with pytest.raises(ValueError, match="3 to 16"):
        rv.export_box("anything.avi", tmp_path / "bad", mask="start.png", longest=0.2, limit=2)

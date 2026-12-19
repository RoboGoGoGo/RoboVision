"""Uncalibrated camera scale, end-to-end fitting and failure handling for an RGB orbit."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import roboassets as ra
from PIL import Image

import robovision as rv
from robovision import pose
from robovision.appearance import project_base_color
from robovision.product_orbit import Orbit, _taper
from robovision.twin_assets import catalog_asset
from robovision.twin_geometry import Shape, Track, cylinder, transform
from robovision.twin_skin import skin

pytest.importorskip("cv2")
pytest.importorskip("trimesh")
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "images" / "twin" / "view-0.png"
K = (510, 510, 159.5, 159.5)


def orbit(asset):
    mesh = skin(asset)
    center = asset.bounds.mean(0)
    frames, cameras = [], []
    for i, inclination in enumerate(np.deg2rad([5, 16, 29, 46, 63, 79])):
        ray = np.cos(inclination) * np.array([np.sin(0.33 * i), -np.cos(0.33 * i), 0])
        ray[2] = np.sin(inclination)
        eye = center + 0.52 * ray
        right = np.cross(-ray, [0, 0, 1])
        right /= np.linalg.norm(right)
        rotation = np.stack([right, np.cross(-ray, right), -ray])
        camera = transform(rotation, -rotation @ eye)
        rgb, mask = project_base_color(mesh, camera, K, (320, 320))
        frames.append(rv.Frame(rgb, K, mask))
        cameras.append(camera)
    return tuple(frames), np.stack(cameras)


@pytest.mark.parametrize("calibrated", [False, True])
def test_joint_pose_fits_one_axis_with_arbitrary_camera_scale(tmp_path, monkeypatch, calibrated):
    frames, cameras = orbit(ra.load("milk_bottle"))
    relative = cameras @ np.linalg.inv(cameras[0])
    relative[:, :3, 3] *= 2.75
    # A noisy intermediate center must not change the shared bottle axis.
    relative[2, 0, 3] += 0.015
    paths = []
    for i, f in enumerate(frames):
        path = tmp_path / f"{i}.png"
        Image.fromarray(np.dstack([f.rgb, f.mask.astype(np.uint8) * 255])).save(path)
        paths.append(path)

    class CameraMotion:
        def __init__(self, device, model_dir):
            assert device == "cpu" and model_dir == tmp_path

        def __call__(self, images):
            assert all(np.array_equal(f.rgb, im) for f, im in zip(frames, images, strict=True))
            k = (810, 810, 150, 150) if calibrated else K
            views = [rv.Frame(image, k) for image in images]
            return views, rv.Registration(tuple(relative), (), "arbitrary")

    monkeypatch.setattr(pose, "CameraMotion", CameraMotion)
    dest = tmp_path / "product"
    result = rv.export_twin(
        paths,
        dest,
        orbit=True,
        pose_dir=tmp_path,
        intrinsics=K if calibrated else None,
        reference="milk_bottle",
        height=0.256,
        preview=True,
    )
    assert result["status"] == "built" and result["pose_source"] == "joint_profile_da3"
    assert result["intrinsics_source"] == ("supplied" if calibrated else "da3")
    assert result["scale_source"] == "supplied_height"
    info = result["metrics"]["orbit"]
    assert info["parallax_deg"] > 65 and "profile_fit" not in info
    assert info["meters_per_camera_unit"] == pytest.approx(1 / 2.75, abs=0.01)
    assert 0.003 < max(info["camera_corrections_m"]) < 0.010
    assert min(result["metrics"]["per_view_iou"]) > 0.96
    scan = rv.Node.from_scan(dest).evidence["scan"]
    fusion = scan["fusion"]
    poses = np.asarray(fusion["camera_from_first"]) @ fusion["first_camera_from_asset"]
    np.testing.assert_allclose(poses[:, :3, 2], cameras[:, :3, 2], atol=0.012)
    np.testing.assert_allclose(poses[:, :3, 3], cameras[:, :3, 3], atol=0.005)
    assert json.loads((dest / "twin.json").read_text()) == result


def test_no_orbit_from_single_photo_or_duplicates(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="pose-dir"):
        rv.export_twin(EXAMPLE, tmp_path / "bad", pose_dir=tmp_path)
    with pytest.raises(ValueError, match="stationary round"):
        rv.export_twin(EXAMPLE, tmp_path / "bad", longest=0.2, orbit=True)
    result = rv.export_twin(EXAMPLE, tmp_path / "one", orbit=True)
    assert result["status"] == "review" and "three" in result["reason"]

    def constant(**kwargs):
        return lambda frames: (
            [rv.Frame(f, K) for f in frames],
            rv.Registration((np.eye(4),) * 3, (), "arbitrary"),
        )

    monkeypatch.setattr(pose, "CameraMotion", constant)
    result = rv.export_twin([EXAMPLE] * 3, tmp_path / "repeat", orbit=True)
    assert result["status"] == "review" and not (tmp_path / "repeat" / "model.glb").exists()


def test_flask_refinement_preserves_visible_grip_contrast():
    original = ra.load("thermal_carafe_56mm")
    size = np.ptp(original.bounds, axis=0)
    asset = catalog_asset(original.name, size)
    # The new stock finish is uniform. Give this fixture contrasting grips.
    asset = replace(
        asset,
        parts=tuple(
            replace(p, finish=replace(p.finish, rgb=(12, 24, 36)))
            if p.name.startswith("grip_")
            else p
            for p in asset.parts
        ),
    )
    frames, cameras = orbit(asset)
    track = Track(
        "", "object", "bottle", frames, tuple(range(6)), np.linalg.inv(cameras), "catalog"
    )
    colors = {p.name: p.finish.rgb for p in asset.parts if p.visible}
    assert _taper(asset, Shape("round", size, np.eye(4)), track, colors) is None
    fitted, _, _, metrics = Orbit(track, cylinder(track)).fit(asset, "catalog", adapt=True)
    assert "profile_fit" not in metrics["orbit"]
    assert {p.name for p in fitted.parts} == {p.name for p in asset.parts}
    assert metrics["mask_iou"] > 0.97


def test_smooth_taper_replaces_unsupported_grip_rings_and_narrows_cap():
    original = ra.load("thermal_carafe_56mm")
    size = np.ptp(original.bounds, axis=0)
    asset = catalog_asset(original.name, size)
    finish = next(p.finish for p in asset.parts if p.name == "shell")
    # An independent lathe with a long shoulder and a narrower 34 mm cap.
    profile = [
        (0, 0),
        (25, 0),
        (28, 7),
        (28, 50),
        (27, 90),
        (25, 125),
        (22, 154),
        (16, 171),
        (16, 176),
        (17, 176),
        (17, 204),
        (15, 207),
        (0, 207),
    ]
    shell = ra.Part.revolved("steel", np.asarray(profile) / 1000, finish, "body")
    source = replace(asset, parts=(*(p for p in asset.parts if p.collision), shell))
    frames, cameras = orbit(source)
    track = Track("", "object", "flask", frames, tuple(range(6)), np.linalg.inv(cameras), "catalog")
    solver = Orbit(track, cylinder(track))
    model, shape, fitted, metrics = solver.fit(asset, "catalog", adapt=True)
    assert {p.name for p in model.parts if p.visible} == {"shell", "seal", "stopper"}
    refinement = metrics["orbit"]["profile_fit"]
    assert refinement["stopper_diameter_m"] == pytest.approx(0.034, abs=0.002)
    assert refinement["original_iou"] + 0.02 < metrics["mask_iou"]
    assert metrics["mask_iou"] > 0.95
    # A global origin change is harmless. A single incompatible view is not.
    shifted = fitted.world_from_camera.copy()
    shifted[:, :3, 3] += (0.01, 0.02, -0.03)
    moved = replace(fitted, world_from_camera=shifted)
    before = solver.adjustments(shape, fitted)["camera_corrections_m"]
    np.testing.assert_allclose(solver.adjustments(shape, moved)["camera_corrections_m"], before)
    shifted[2, 1, 3] += 0.3
    with pytest.raises(ValueError, match="Camera motion"):
        solver.adjustments(shape, moved)

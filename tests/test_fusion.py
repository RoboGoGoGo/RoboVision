import json
import os
from pathlib import Path

import numpy as np
import pytest

import robovision as rv

pytest.importorskip("trimesh")
pytest.importorskip("skimage")


def sphere(metric=True):
    v, u = np.indices((144, 192))
    rays = np.stack(((u - 96) / 300, (v - 72) / 300, np.ones_like(u)), axis=-1)
    frames = []
    poses = []
    for offset in (0.0, -0.24, 0.24, -0.38, 0.38):
        r = np.hypot(offset, 1)
        right = np.array([1, 0, -offset]) / r
        forward = np.array([offset, 0, 1]) / r
        p = np.eye(4)
        p[:3, :3] = np.stack((right, [0, 1, 0], forward))
        p[:3, 3] = [0, 0, r] - p[:3, 2]
        b = -(rays @ np.array([0, 0, r]))
        a = (rays**2).sum(axis=2)
        disc = b * b - a * (r * r - 0.145**2)
        mask = disc > 0
        depth = np.where(mask, (-b - np.sqrt(disc.clip(0, None))) / a, 0)
        rgb = np.full(mask.shape + (3,), [60, 120, 190], np.uint8)
        frames.append(rv.Frame(rgb, (300, 300, 96, 72), mask, depth if metric else None))
        poses.append(p)
    return frames, rv.Registration(tuple(poses), (), "test")


@pytest.mark.parametrize("metric", [True, False])
def test_metric_fusion(tmp_path, metric):
    frames, alignment = sphere(metric)
    scan = rv.fuse(frames, alignment=alignment, resolution=48, mass=0.4)
    assert scan.mesh.is_watertight and scan.mesh.volume > 0
    transform = np.array(scan.fusion["first_camera_from_asset"])
    np.testing.assert_allclose(transform[:3, 3][[0, 1]], [0, 0.145], atol=0.02)
    np.testing.assert_allclose(scan.mesh.extents[[0, 2]], [0.29, 0.29], atol=0.025)
    report = scan.save(tmp_path / "scan")
    saved = json.loads((tmp_path / "scan" / "scan.json").read_text())
    assert report["projected_area_fraction"] > 0.1
    assert saved["fusion"]["depth_views"] == 5 * int(metric)
    assert saved["views"] == 5


def test_alignment_guardrails():
    frames, registration = sphere()
    with pytest.raises(ValueError, match="pose"):
        rv.fuse(frames[:-1], alignment=registration)
    with pytest.raises(ValueError, match="distinct"):
        rv.fuse(frames, alignment=rv.Registration((np.eye(4),) * 5, (), "test"))
    with pytest.raises(ValueError, match="Miss"):
        rv.fuse(frames, alignment=registration, max_misses=3)


@pytest.mark.skipif(os.getenv("ROBOVISION_DEVICE") != "cuda", reason="optional CUDA")
def test_gpu_fusion():
    frames, alignment = sphere()
    cpu = rv.fuse(frames, alignment=alignment, resolution=48)
    gpu = rv.fuse(frames, alignment=alignment, resolution=48, device="cuda")
    from robovision.visibility import select

    left = select(cpu, "cpu")
    right = select(cpu, "cuda")
    assert right[2] == "cuda" and np.mean(left[0] == right[0]) > 0.99
    assert cpu.volume == pytest.approx(gpu.volume, rel=0.001)
    np.testing.assert_allclose(cpu.mesh.extents, gpu.mesh.extents, atol=0.001)


def test_learned_hull_completion():
    torch = pytest.importorskip("torch")
    from robovision.completion import complete

    device = os.getenv("ROBOVISION_DEVICE", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    grid = np.zeros((26, 34, 28), bool)
    grid[2:22, 2:32, 3:23] = True
    locked = np.zeros_like(grid)
    locked[4:12, 8:23, 3:5] = True
    refined = complete(grid, locked, device)
    assert (refined <= grid).all() and refined[locked].all()
    assert 0 < refined.sum() < grid.sum()
    frames, alignment = sphere(False)
    result = rv.fuse(frames, alignment=alignment, device=device, completion=True, resolution=48)
    assert result.mesh.is_watertight
    assert result.fusion["completion"] == "synthetic_v1"
    detail = complete(grid, locked, device, detailed=True)
    assert (detail <= grid).all() and detail[locked].all() and not np.array_equal(detail, refined)
    assert result.fusion["prior_removed_voxels"] > 0


@pytest.mark.parametrize("manifest,source", [("views.json", "depth"), ("rgb.json", "baseline")])
def test_carton_cli(tmp_path, manifest, source):
    pytest.importorskip("cv2")
    from robovision.__main__ import main

    path = Path(__file__).parents[1] / "examples" / "images" / "carton" / manifest
    output = tmp_path / "scan"
    main(["fuse", str(path), "-o", str(output)])
    report = json.loads((output / "scan.json").read_text())
    assert report["fusion"]["scale_source"] == source
    assert report["views"] == 7
    assert (output / "model.glb").read_bytes().startswith(b"glTF")
    assert (output / "model.ggg").stat().st_size > 0
    if source == "depth":
        # Counting the floor as an occluder used to produce a wide slab under the carton.
        assert report["projected_area_fraction"] > 0.30
        width, _, height = report["size_m"]
        assert width == pytest.approx(0.072, abs=0.014)
        assert height == pytest.approx(0.222, abs=0.02)


def test_material_priors_and_override(tmp_path):
    import roboassets as ra

    frames, alignment = sphere()

    def classify(frames):
        return {"finish": "glass", "method": "test"}

    scan = rv.fuse(
        frames, alignment=alignment, label="cup", material_estimator=classify, resolution=36
    )
    report = scan.save(tmp_path / "glass")
    body = ra.ggg.loads((tmp_path / "glass" / "model.ggg").read_bytes()).parts[0]
    assert body.material.density.value == pytest.approx(450)
    assert body.mass_source.uncertainty == pytest.approx(body.mass * 0.75)
    assert body.friction == pytest.approx(0.35)
    assert not report["physics"]["restitution"]["applied_to_solver"]
    assert len(report["physics"]["center_of_mass_m"]) == 3
    fixed = rv.fuse(
        frames,
        alignment=alignment,
        material_estimator=classify,
        finish="wood",
        mass=0.35,
        friction=0.49,
        resolution=36,
    )
    p = fixed.asset.parts[0]
    assert p.mass == 0.35 and p.friction == 0.49 and p.material.name == "wood"
    assert p.mass_source.uncertainty is None and p.material.friction.uncertainty is None


def test_fusion_basis_for_oblique_thin_boxes():
    from robovision.fusion import _horizontal_basis

    rng = np.random.default_rng(73)
    angle = np.deg2rad(28)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    points = rng.uniform(-1, 1, (5000, 3)) * [0.08, 0.02, 0.1] @ rot
    points[:12] = 3
    basis = _horizontal_basis(points)
    np.testing.assert_allclose(basis, rot, atol=0.025)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-8)
    t = np.linspace(0, 2 * np.pi, 1000)
    np.testing.assert_allclose(_horizontal_basis(np.c_[np.cos(t), np.sin(t), t]), np.eye(3))


def test_unitless_sweep_with_measured_extent():
    frames, poses = sphere(False)
    unscaled = rv.Registration(poses.poses, (), "arbitrary")
    options = {"resolution": 40, "density": 400}
    base = rv.fuse(frames, alignment=poses, **options)
    measured = rv.fuse(frames, alignment=unscaled, extent=0.20, **options)
    assert measured.fusion["scale_source"] == "extent"
    assert measured.mesh.extents.max() == pytest.approx(0.20)
    factor = 0.20 / base.mesh.extents.max()
    assert measured.fusion["meters_per_unit"] == pytest.approx(factor)
    assert measured.volume == pytest.approx(base.volume * factor**3)
    assert measured.asset.parts[0].mass == pytest.approx(400.0 * measured.volume)
    assert np.allclose(measured.mesh.vertices, factor * base.mesh.vertices)
    assert np.allclose(measured.origin, factor * base.origin)
    for original, scaled in zip(base.views, measured.views, strict=True):
        assert np.allclose(scaled.projection, original.projection * [1, 1, 1, factor])
    for field in ("camera_from_first", "first_camera_from_asset"):
        a = np.array(base.fusion[field])
        a[..., :3, 3] *= factor
        assert np.allclose(a, measured.fusion[field])
    with pytest.raises(ValueError, match="unscaled"):
        rv.fuse(frames, alignment=poses, extent=0.4)
    with pytest.raises(ValueError, match="positive extent"):
        rv.fuse(frames, alignment=unscaled, extent=-1)
    with pytest.raises(ValueError, match="positive extent"):
        rv.fuse(frames, alignment=unscaled, extent=0.1, scale_predictor=lambda x: x)


def test_scale_by_visible_surface_depth():
    frames, poses = sphere(False)
    metric, _ = sphere(True)
    hints = iter([metric[i].depth * 0.5 for i in (0, 2, 4)])
    unscaled = rv.Registration(poses.poses, (), "arbitrary")
    scan = rv.fuse(frames, alignment=unscaled, scale_predictor=lambda _: next(hints), resolution=48)
    assert scan.fusion["scale_source"] == "estimated"
    assert scan.fusion["depth_model"] == "custom"
    assert len(scan.fusion["scale_samples"]) == 3
    assert scan.fusion["meters_per_unit"] == pytest.approx(0.5, abs=0.06)
    with pytest.raises(ValueError, match="valid depth samples"):
        rv.fuse(
            frames,
            alignment=unscaled,
            scale_predictor=lambda x: np.zeros(x.shape[:2]),
            resolution=32,
        )

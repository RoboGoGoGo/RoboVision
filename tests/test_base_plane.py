"""Check a known contact plane in camera coordinates, independent of mesh centering."""

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

import robovision as rv
from robovision.base_plane import trim_base

pytest.importorskip("trimesh")
pytest.importorskip("skimage")


def orbit_box(elev=43):
    corners = np.stack(np.meshgrid([-0.2, 0.2], [-0.16, 0.16], [0, 0.18]), -1).reshape(-1, 3)
    frames = []
    poses = []
    for t in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        angle = np.radians(elev)
        camera = np.eye(4)
        forward = -np.array([np.cos(t) * np.cos(angle), np.sin(t) * np.cos(angle), np.sin(angle)])
        right = np.array([-np.sin(t), np.cos(t), 0.0])
        camera[:3, :3] = np.stack([right, np.cross(forward, right), forward])
        camera[:3, 3] = [0, 0, 1] - camera[:3, 2] * 0.09
        poses.append(camera)
        q = corners @ camera[:3, :3].T + camera[:3, 3]
        xy = np.rint(q[:, :2] / q[:, 2:] * 245 + [96, 96]).astype(int)
        im = Image.new("L", (192, 192))
        ImageDraw.Draw(im).polygon([tuple(x) for x in xy[ConvexHull(xy).vertices]], fill=255)
        frames.append(
            rv.Frame(np.full((192, 192, 3), 150, np.uint8), (245, 245, 96, 96), np.asarray(im) > 0)
        )
    alignment = rv.Registration(tuple(np.array(poses) @ np.linalg.inv(poses[0])), (), "baseline")
    return frames, alignment, poses[0][:3, 2]


@pytest.mark.parametrize("elevation", [25, 43])
def test_flat_contact_and_registered_export(tmp_path, elevation):
    frames, path, up = orbit_box(elevation)
    scanner = rv.ObjectScanner()
    original = scanner.scan(frames, path, up=up, max_misses=0)
    scan = scanner.scan(frames, path, up=up, flat_base=True, max_misses=0, mass=0.45)

    def error(result):
        base = np.asarray(result.fusion["first_camera_from_asset"])[:3, 3]
        return float(up @ base + np.sin(np.radians(elevation)) + 0.09)

    assert error(original) < -0.08
    assert abs(error(scan)) < 0.012
    report = scan.fusion["flat_base"]
    assert report["applied"] and 0 <= report["max_support_loss"] <= 0.005
    assert report["trimmed_height_m"] == pytest.approx(error(scan) - error(original), abs=0.004)
    assert original.volume > scan.volume > 2 * original.volume / 3
    assert np.isclose(scan.asset.parts[0].mass, 0.45)
    scan.save(tmp_path / "box")
    reloaded = rv.Node.from_scan(tmp_path / "box")
    assert reloaded.evidence["scan"]["fusion"]["flat_base"] == report
    np.testing.assert_allclose(reloaded.place.asset.bounds, scan.mesh.bounds, atol=1e-6)


@pytest.mark.parametrize(
    "elevation,reason", [(3, "insufficient_overhead_views"), (65, "unsafe_cut")]
)
def test_flat_base_backs_off(elevation, reason):
    frames, path, up = orbit_box(elevation)
    scan = rv.fuse(frames, alignment=path, up=up, max_misses=0, flat_base=True)
    assert scan.fusion["flat_base"] == {"applied": False, "reason": reason}


def test_protects_observed_depth_and_narrow_feet(monkeypatch):
    from types import SimpleNamespace

    views = [SimpleNamespace(depth=None, projection=np.diag([1, 1, -1]))] * 6
    grid = np.zeros((24, 24, 24), bool)
    grid[2:22, 2:22, 10:17] = True
    grid[4:6, 4:6, 1:10] = True
    monkeypatch.setattr("robovision.base_plane._heights", lambda *args: np.full(64, 9))
    result, info = trim_base(grid, np.ones(3), views)
    assert result is grid and info["reason"] == "narrow_support"
    views[0].depth = np.ones((20, 20))
    result, info = trim_base(grid, np.ones(3), views)
    assert result is grid and info["reason"] == "depth_supplied"

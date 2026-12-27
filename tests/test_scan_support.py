"""Contact estimation from sensor geometry, independent of learned inference."""

import hashlib
import json
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robovision.scan_support import fit, refit


def fixture():
    # Two finite shelves at distinct heights, a much larger wall, and one floating object.
    labels = []
    triangles = []

    def grid(center, size, label, wall=False):
        x, y, z = center
        for u in np.arange(-size / 2, size / 2, 0.01):
            for v in np.arange(-size / 2, size / 2, 0.01):
                t = np.array([[u, 0, v], [u + 0.01, 0, v], [u, 0, v + 0.01]])
                triangles.append((t[:, [0, 2, 1]] if wall else t) + [x, y, z])
                labels.append(label)

    grid([0, 0, -0.5], 0.7, 0, True)
    for i, (x, y) in enumerate([(-0.25, 0), (0.25, 0.22)], 1):
        grid([x, y, 0], 0.23, 0)
        for dy in (0.01, 0.10):
            grid([x, y + dy, 0], 0.06, i)
    for dy in (0.13, 0.20):
        grid([-0.25, dy, 0], 0.06, 3)
    v = np.array(triangles).reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    doc = {
        "schema": "robovision/hybrid/1",
        "frame": "first_camera_gltf",
        "units": "m",
        "cell_m": 0.01,
        "input_frames": [0, 2, 6],
        "objects": [{"id": i} for i in range(1, 4)],
        "support": {"rotation": [[1, 0, 0], [0, 0, -1], [0, 1, 0]]},
    }
    views = [{"R": Rotation.from_euler("y", a).as_matrix().tolist()} for a in (0, 0.3, 0.6)]
    return doc, v, f, np.array(labels, dtype=np.uint8), views


def test_two_surfaces_and_an_unmatched_object():
    doc, v, f, ids, views = fixture()
    result = fit(doc, v, f, ids, views)
    assert result["matched"] == 2 and result["surfaces"] == 2
    assert result["up"] == pytest.approx([0, 1, 0])
    for i, level in enumerate([0, 0.22]):
        obj = doc["objects"][i]
        assert obj["contact"]["support"] == i
        assert obj["contact"]["gap_m"] == pytest.approx(0.01)
        b = obj["box"]
        assert b["center"][1] - b["half"][1] == pytest.approx(level)
        assert b["center"][1] + b["half"][1] == pytest.approx(level + 0.10)
        assert b["center"][0] == pytest.approx(-0.25 if i == 0 else 0.25, abs=0.005)
    assert doc["objects"][2]["contact"]["support"] is None


def test_no_horizontal_evidence_does_not_snap():
    doc, v, f, ids, views = fixture()
    keep = (ids != 0) | (v[f[:, 0], 2] < -0.4)
    assert fit(doc, v, f[keep], ids[keep], views)["matched"] == 0


def test_cpu_archive_preserves_other_layers_and_positions(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    doc, v, f, ids, views = fixture()
    doc["placements"] = [np.eye(4).ravel().tolist() for _ in doc["objects"]]
    doc["placements"][0][13] = 0.15
    files = {
        "review.json": json.dumps(
            {"schema": "robovision/video-survey/1", "views": views, "frames": doc["input_frames"]}
        ).encode(),
        "room.glb": trimesh.Trimesh(vertices=v, faces=f, process=False).export(file_type="glb"),
        "faces.u8": ids.tobytes(),
        "scene.ply": b"unchanged",
        "splats.u8": b"unchanged",
    }
    doc["sha256"] = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    src = tmp_path / "original.zip"
    out = tmp_path / "output.zip"

    def write():
        with ZipFile(src, "w") as z:
            z.writestr("scene.json", json.dumps(doc))
            for k, data in files.items():
                z.writestr(k, data)

    write()
    assert refit(src, out)["matched"] == 2
    with ZipFile(out) as z:
        updated = json.loads(z.read("scene.json"))
        assert updated["placements"] == doc["placements"]
        for k, v in files.items():
            assert z.read(k) == v
    with pytest.raises(ValueError, match="new"):
        refit(src, out)
    files["faces.u8"] = b"changed"
    write()
    with pytest.raises(ValueError, match="checksum"):
        refit(src, tmp_path / "bad.zip")


def test_measured_landing_rejects_holes_and_untracked_clutter():
    from robovision.scan_support import _landings

    patch = np.array([[0.18 + x, y] for x in (-0.02, -0.01, 0.01, 0.02) for y in (-0.02, 0.02)])
    surface = {"height": 0.0, "lo": np.array([-0.3, -0.3]), "hi": np.array([0.3, 0.3])}

    def directions(points, obstacles):
        return _landings(
            points,
            surface,
            np.array([0, 0.05, 0]),
            np.array([0.03, 0.05, 0.03]),
            np.eye(3),
            np.array([0.03, 0.03]),
            obstacles,
            0.01,
        )

    assert directions(patch, np.empty((0, 3))) == [0]
    assert directions(patch[:4], np.empty((0, 3))) == []
    assert directions(patch, np.array([[0.18, 0.06, 0]])) == []


def test_plane_fit_corrects_tilt_only_with_wide_evidence():
    from robovision.scan_support import _refine_basis

    x, z = np.mgrid[-0.3:0.3:0.01, -0.3:0.3:0.01]
    points = np.column_stack([x.ravel(), (x * 0.06).ravel(), z.ravel()])
    normals = np.tile([0.0, 1.0, 0.0], (len(points), 1))
    basis = _refine_basis(points, normals, np.eye(3), 0.004)
    np.testing.assert_allclose(points @ basis[:, 1], 0, atol=1e-8)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-8)
    np.testing.assert_array_equal(
        _refine_basis(points[:120], normals[:120], np.eye(3), 0.004), np.eye(3)
    )


def test_partial_bottom_requires_dense_nearby_evidence():
    from robovision.scan_support import _patch

    x, z = np.mgrid[-0.08:0.08:0.004, -0.08:0.08:0.004]
    points = np.column_stack([x.ravel(), np.zeros(x.size), z.ravel()])

    def match(samples, gap):
        return _patch(
            samples,
            np.array([0, 0.06 + gap, 0]),
            np.array([0.03, 0.06, 0.03]),
            0.004,
            np.array([0.03, 0.03]),
        )

    assert match(points, 0.009) is not None
    assert match(points[::20], 0.009) is None
    assert match(points, 0.016) is None

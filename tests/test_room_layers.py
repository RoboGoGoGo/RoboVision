import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from robovision import Camera, Instance, Recording, Scene
from robovision.recording import Writer, world_from_first
from robovision.room_layers import split, track_room


def capture(path, centers, *, masks=True):
    """Render two opaque boxes and a flat blue table analytically from moving cameras."""
    path.mkdir()
    writer = Writer(path, "scan")
    k = (156, 156, 64, 50)
    camera = Camera(k, (0, -0.6, -0.8), 0.8)
    v, u = np.indices((100, 128))
    rays = np.stack([(u - 64) / 156, (v - 50) / 156, np.ones_like(u)], axis=-1) @ camera.basis.T
    for frame, x in enumerate((0.0, -0.075, 0.065, 0.12)):
        pose = world_from_first(camera)
        pose[0, 3] = x
        z = -0.8 / rays[:, :, 2]
        rgb = np.full((100, 128, 3), [22, 65, 155], dtype=np.uint8)
        items = {}
        for name, (cx, cy), color in zip(
            ("left", "right"), centers, ((240, 20, 10), (15, 240, 10)), strict=True
        ):
            delta = np.array([cx, cy, 0.05]) - pose[:3, 3]
            with np.errstate(divide="ignore"):
                a = (delta - [0.06, 0.06, 0.05]) / rays
                b = (delta + [0.06, 0.06, 0.05]) / rays
            near = np.minimum(a, b).max(axis=2)
            far = np.maximum(a, b).min(axis=2)
            mask = (near < far) & (near < z)
            rgb[mask] = color
            z[mask] = near[mask]
            items[name] = Instance("box", 1.0, mask)
        row = writer.frame(3 * frame, rgb, depth=z, pose=pose)
        if masks:
            for key, item in items.items():
                writer.observe(row, key, item)
    writer.finish(
        entities={key: {"label": "box"} for key in items} if masks else {},
        calibration={"intrinsics": k, "scale_source": "depth"},
        fps=30,
    )
    return path


LAYOUTS = [((-0.13, 0.60), (0.12, 0.61)), ((-0.09, 0.72), (0.135, 0.48))]


@pytest.mark.parametrize("centers", LAYOUTS)
def test_remove_objects_and_reassemble(tmp_path, centers):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("skimage")
    take = capture(tmp_path / "take", centers)
    root = tmp_path / "split"
    result = split(take, root, select=["left", "right"], resolution=104, object_resolution=32)
    assert result == json.loads((root / "layers.json").read_bytes())
    assert result["recording"] == Recording.load(take).id
    assert result["layers"]["asset"] == sha256((root / "layers.glb").read_bytes()).hexdigest()
    assert result["simulation"] == "not_requested"
    assert not result["issues"]
    scene = Scene.load(root)
    model = trimesh.load_scene(root / "layers.glb", process=False)
    assert set(model.graph.nodes_geometry) == {"room_background", "left", "right"}

    def placed(name):
        matrix, key = model.graph[name]
        return model.geometry[key].copy().apply_transform(matrix)

    background = placed("room_background")
    # Empty reference is z=0 everywhere, including the occluded centers.
    assert abs(background.vertices[:, 1]).max() < 0.003
    atlas = np.asarray(background.visual.material.baseColorTexture)
    assert atlas[:, :, :2].max() < 100
    for node, center in zip(scene.nodes, centers, strict=True):
        assert node.place.asset.movable and node.visual
        visual = placed(node.name)
        xyz = visual.vertices[:, [0, 2, 1]] * [1, -1, 1]
        np.testing.assert_allclose([xyz.min(0), xyz.max(0)], node.place.bounds, atol=1e-5)
        np.testing.assert_allclose(node.translation[:2], center, atol=0.02)
        xy = background.vertices[:, [0, 2]] * [1, -1]
        assert np.linalg.norm(xy - center, axis=1).min() < 0.02
    assert all(e["plane_pixels"] > 200 for e in result["edits"])


def test_tracked_scan_retains_cameras_and_frame_ids(tmp_path):
    pytest.importorskip("cv2")
    path = capture(tmp_path / "scan", LAYOUTS[0], masks=False)

    class Boxes:
        def batch(self, images, threshold):
            return [[Instance("box", 1.0, im[:, :, 0] > 200)] for im in images]

    output = tmp_path / "tracks"
    report = track_room(path, output, detector=Boxes())
    before, after = Recording.load(path), Recording.load(output)
    assert after.data["source_recording"] == before.id
    assert report["tracks"] == {"object_001": {"label": "box", "views": 4}}
    for a, b in zip(before.data["frames"], after.data["frames"], strict=True):
        assert a == {**b, "objects": {}}
        assert after.read(b["depth_m"]) == before.read(a["depth_m"])
        assert after.read(b["rgb"]) == before.read(a["rgb"])
    with pytest.raises(ValueError, match="existing tracks"):
        track_room(output, tmp_path / "again", detector=Boxes())


def test_refuse_missing_or_broken_masks(tmp_path):
    take = capture(tmp_path / "take", LAYOUTS[0])
    out = tmp_path / "layers"
    with pytest.raises(ValueError, match="distinct track"):
        split(take, out, select=["left", "unknown"])
    row = Recording.load(take).data["frames"][0]
    (take / row["objects"]["left"]["mask"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        split(take, out, select=["left"])
    assert not out.exists()


def test_omitted_view_and_independent_motion(tmp_path, monkeypatch):
    pytest.importorskip("trimesh")
    pytest.importorskip("skimage")
    pytest.importorskip("robophysics")

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from probe_room import probe

    take = capture(tmp_path / "take", LAYOUTS[0])
    doc = Recording.load(take).data
    del doc["frames"][0]["objects"]["left"]
    (take / "recording.json").write_text(json.dumps(doc))
    out = tmp_path / "layers"
    result = split(take, out, select=["left", "right"], resolution=90, object_resolution=32)
    assert result["reference_frame"] == 3 and result["omitted_frames"] == [0]
    assert [e["frame"] for e in result["edits"]] == [3, 6, 9]
    for e in result["edits"]:
        assert sha256((out / e["mask"]).read_bytes()).hexdigest() == e["sha256"]
        assert (np.asarray(Image.open(out / e["mask"])) == 255).sum() == e["plane_pixels"]
    checks = probe(out)
    for name, other in (("left", "right"), ("right", "left")):
        assert checks["passive"]["peak_sampled_offset_m"][name] < 0.003
        assert checks["push"][name]["final_offset_m"][name][0] > 0.005
        assert checks["push"][name]["peak_sampled_offset_m"][other] < 0.003
        assert checks["drop"][name]["peak_sampled_offset_m"][name] > 0.08
        assert abs(checks["drop"][name]["final_offset_m"][name][2]) < 0.003
    (out / "layers.glb").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed layers.glb"):
        probe(out)


def test_plane_inference_respects_visible_extent_and_distance():
    from robovision.room_layers import _clear, _support

    camera = Camera((100, 100, 50, 50), (0, 0, -1), 1)
    pose = world_from_first(camera)
    mask = np.zeros((101, 101), bool)
    mask[:5] = True
    mask[30:71, 30:71] = True
    z = np.where(mask, 0.8, 1.0)
    view = np.array(camera.intrinsics), pose, z, Image.new("RGB", (101, 101), "blue")
    support = _support([view], [mask], [pose])
    (_, _, cleared, photo), edits = _clear(view, mask, pose, support)
    assert edits[0, 50] == edits[50, 50] == 127
    assert cleared[0, 50] == cleared[50, 50] == 0
    assert edits[32, 50] == 255 and cleared[32, 50] == 1
    assert photo.getpixel((50, 32)) == (0, 0, 255)
    assert photo.getpixel((50, 50)) == (0, 0, 0)
    assert edits[26, 50] == 0 and cleared[26, 50] == 1

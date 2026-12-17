import json

import numpy as np
import pytest
from PIL import Image

import robovision as rv
from robovision.__main__ import main
from robovision.movie import _support_height

cv = pytest.importorskip("cv2")
pytest.importorskip("trimesh")
pytest.importorskip("skimage")


def recording(tmp_path):
    rng = np.random.default_rng(25)
    rgb = np.full((240, 352, 3), 245, np.uint8)
    rgb[55:190, 30:125] = rng.integers(5, 185, (135, 95, 3), np.uint8)
    rgb[85:190, 188:278] = rng.integers(15, 180, (105, 90, 3), np.uint8)
    path = tmp_path / "source.avi"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 12, (352, 240))
    if not writer.isOpened():
        pytest.skip("MJPEG unavailable")
    try:
        for i in range(6):
            frame = np.roll(rgb, 10 * i, axis=1)
            writer.write(cv.cvtColor(frame, cv.COLOR_RGB2BGR))
            Image.fromarray(np.full((240, 352), 1000, np.uint16)).save(tmp_path / f"{i:06d}.png")
    finally:
        writer.release()
    return path


def test_video_to_scene(tmp_path):
    path = recording(tmp_path)
    out = tmp_path / "output"
    main(
        [
            "video",
            str(path),
            "-o",
            str(out),
            "--backend",
            "components",
            "--sensor-dir",
            str(tmp_path),
            "--intrinsics",
            "350",
            "350",
            "175",
            "119",
            "--up",
            "0",
            "-1",
            "0",
            "--camera-height",
            ".2",
            "--min-motion",
            ".02",
            "--tabletop",
            "--record",
            "--resolution",
            "40",
            "--cache",
            str(tmp_path / "cache"),
        ]
    )
    scene = rv.Scene.load(out)
    saved = rv.Recording.load(out)
    assert saved.scene() == scene
    assert [f["frame"] for f in saved.data["frames"]] == list(range(6))
    last = saved.data["frames"][-1]
    assert last["time_s"] == pytest.approx(5 / 12)
    assert saved.read(last["rgb"]).startswith(b"\x89PNG")
    assert len(scene.nodes) == 2
    assert all(n.visual and abs(n.translation[2]) < 0.001 for n in scene.nodes)
    np.testing.assert_allclose(
        sorted(n.translation[0] for n in scene.nodes), [-0.28, 0.165], atol=0.025
    )
    assert scene.evidence["scale_source"] == "depth"
    assert scene.evidence["tracking"] == "registered_surfaces"
    doc = json.loads((out / "cameras.json").read_text())
    assert doc["frame_indices"] == list(range(6))
    assert doc["world_from_first"][2][3] == 0.2
    assert len(list((out / "masks").glob("*.png"))) == 12
    assert json.loads((out / "validation.json").read_text())["ok"]
    assert (out / "preview.mp4").stat().st_size > 1024
    with pytest.raises(ValueError, match="new scene"):
        rv.video_scene(path, out)
    with pytest.raises(ValueError, match="baseline"):
        rv.video_scene(path, tmp_path / "bad", baseline=0.03, sensor_dir=tmp_path)


def test_support_plane_and_late_track():
    k = (320, 320, 159.5, 119.5)
    rgb = np.full((240, 320, 3), 100, np.uint8)
    depth = np.ones((240, 320))
    mask = np.zeros((240, 320), bool)
    mask[175:205, :] = True
    y = np.indices(mask.shape)[0]
    depth[mask] = 0.2 * 320 / (y[mask] - 119.5)
    surface = rv.Instance("table", 1, mask)
    first = rv.Frame(rgb, k, depth=depth)
    table = rv.Track("table", {0: surface, 1: surface, 2: surface})
    assert _support_height(first, [table], (0, -1, 0)) == pytest.approx(0.2)
    views = []
    poses = []
    a = rv.Track("early")
    b = rv.Track("late")
    for i in range(4):
        frame = rv.Frame(rgb, k, depth=np.ones((240, 320)))
        views.append(rv.Keyframe(i, frame, 0, 1))
        pose = np.eye(4)
        pose[0, 3] = i * 0.05
        poses.append(pose)
        m = np.zeros_like(mask)
        m[90:170, 65 + 16 * i : 135 + 16 * i] = True
        a.observations[i] = rv.Instance("box", 1, m)
        if i:
            b.observations[i] = a.observations[i]
    scene = rv.assemble(
        views,
        [table, a, b],
        rv.Registration(poses, (), "depth"),
        up=(0, -1, 0),
        budget=0,
        resolution=40,
    )
    assert scene.evidence["rejected_tracks"]["table"] == "reference_surface"
    assert len(scene.nodes) == 1
    assert scene.evidence["rejected_tracks"]["late"] == "duplicate_of_early"
    late = rv.assemble(
        views,
        [b],
        rv.Registration(poses, (), "depth"),
        up=(0, -1, 0),
        height=scene.camera.height_m,
        budget=0,
        resolution=40,
    )
    np.testing.assert_allclose(scene.nodes[0].translation, late.nodes[0].translation, atol=0.012)


def test_tabletop_stack_and_contact_evidence():
    import roboassets as ra

    from robovision.support import distinct, seat

    def node(name, z):
        part = ra.Part(
            "body", (0, 0, 0.04), (0.18, 0.16, 0.08), ra.Finish((120, 40, 80)), "body", 0.2
        )
        data = ra.ggg.dumps(ra.Asset(name, (part,)), inline=True)
        return rv.Node(name, name, data, (0, 0.6, z), evidence={"view_indices": [0]})

    top, base = node("top", 0.081), node("base", 0.001)
    camera = rv.Camera((300, 300, 160, 120), (0, -0.8, -0.6), 0.5)
    rejected = {}
    result = seat([top, base, node("outlier", 0.4)], [], camera, None, True, rejected)
    mask = np.ones((64, 64), bool)
    item = rv.Instance("cup", 0.9, mask)
    tracks = [rv.Track(n.name, {0: item, 1: item}) for n in (top, base)]
    assert len(distinct([top, base], tracks, {})) == 2
    assert result[0].translation[2] == pytest.approx(0.08)
    assert result[0].evidence["support_candidate"] == "base"
    assert rejected == {"outlier": "outside_support_height"}
    assert rv.validate(rv.Scene(camera, result))["ok"]


def test_direct_video_calibrates_all_frames(tmp_path, monkeypatch):
    import roboassets as ra

    from robovision import movie, photogrammetry

    source = recording(tmp_path)
    out = tmp_path / "library"
    take = tmp_path / "take"

    def bundle(frames, refine):
        assert refine
        poses = np.tile(np.eye(4), (len(frames), 1, 1))
        poses[:, 0, 3] = np.arange(len(frames)) * 10 / 350
        points = [(x, y, 1) for x in range(5, 352, 10) for y in range(5, 240, 10)]
        return poses, (350, 350, 175, 119), [points] * len(frames), {"landmarks": len(points)}

    def predictor(name, **options):
        assert name == "da3"
        return lambda rgb: np.full(rgb.shape[:2], 2.0)

    monkeypatch.setattr(photogrammetry, "_bundle", bundle)
    monkeypatch.setattr(movie, "load_depth", predictor)
    main(
        [
            "asset",
            str(source),
            "-o",
            str(out),
            "--keep-recording",
            str(take),
            "--registration",
            "colmap",
            "--backend",
            "components",
            "--depth-model",
            "da3",
            "--distance",
            "30",
            "90",
            "100",
            "90",
            ".20",
            "--up",
            "0",
            "-1",
            "0",
            "--camera-height",
            ".2",
            "--tabletop",
            "--resolution",
            "32",
        ]
    )
    rec = rv.Recording.load(take)
    assert rec.data["calibration"]["scale_source"] == "measured_distances"
    assert rec.data["calibration"]["depth"] == "monocular"
    assert rec.scene().evidence["depth_multiplier"] == pytest.approx(0.5)
    assert all("depth_m" in row for row in rec.data["frames"])
    with ra.ObservationLibrary(out) as lib:
        items = list(lib)
        assert len(items) == 2
        for row in items:
            evidence = row.data["evidence"]
            assert evidence["scale_source"] == "measured_distances"
            assert evidence["registration"] == "colmap"
            assert evidence["intrinsics"] == "bundle_adjusted"
            assert evidence["depth"] == "monocular"
            assert "samples" not in str(evidence)
            assert row.visual()


def test_conflicting_video_scale_inputs(tmp_path):
    for options in (
        {"registration": "colmap", "sensor_dir": "depth"},
        {"predictor": lambda _: 1, "depth_model": "da3"},
        {"baseline": 0.3, "anchors": [(1, 2, 1)]},
        {"registration": "bad"},
        {"sensor_dir": "depth", "depth_model": "indoor"},
    ):
        with pytest.raises(ValueError):
            rv.video_scene("missing", tmp_path / "output", **options)
    for args in (["--scan-all"], ["--depth", "sensor.npy"], ["--instances", "masks.json"]):
        path = tmp_path / "sample.avi"
        path.touch()
        with pytest.raises(SystemExit):
            main(["asset", str(path), "-o", str(tmp_path / "invalid"), *args])


def test_part_detected_intermittently_inside_whole_object():
    import roboassets as ra

    from robovision.support import distinct
    from robovision.validation import shared_volume

    def node(name, size, x=0, yaw=0):
        part = ra.Part("solid", (0, 0, 0.025), size, ra.Finish((120, 40, 80)), "body", 0.2)
        return rv.Node(
            name, name, ra.ggg.dumps(ra.Asset(name, (part,)), inline=True), (x, 0.6, 0), yaw
        )

    body = node("tool", (0.20, 0.10, 0.05))
    small = node("battery", (0.045, 0.05, 0.05), yaw=0.38)
    beside = node("battery", (0.045, 0.05, 0.05), x=0.105)
    assert shared_volume(body.place, small.place) == pytest.approx(1)
    assert 0 < shared_volume(body.place, beside.place) < 0.5
    assert shared_volume(beside.place, body.place) == pytest.approx(
        shared_volume(body.place, beside.place)
    )

    def observations(name, spans):
        return rv.Track(
            name,
            {
                i: rv.Instance(
                    name, 0.8, (np.indices((64, 64))[1] >= a) & (np.indices((64, 64))[1] < b)
                )
                for i, (a, b) in enumerate(spans)
            },
        )

    a = observations("tool", [(2, 42)] * 7)
    b = observations("battery", [(2, 12), (45, 55), (35, 45), (45, 55), (8, 18)])
    rejected = {}
    assert distinct([body, small], [a, b], rejected) == [body]
    assert rejected == {"battery": "duplicate_of_tool"}
    assert distinct([body, beside], [a, b], {}) == [body, beside]
    b = observations("battery", [(45, 55)] * 5)
    assert distinct([body, small], [a, b], {}) == [body, small]


def test_marking_vs_raised_object_on_tilted_plane():
    from robovision.support import _unresolved

    v, u = np.indices((160, 200))
    depth = 1 / (1 + 0.001 * u + 0.002 * v)
    patch = (u >= 60) & (u <= 78) & (v >= 80) & (v <= 94)
    host = (u >= 10) & (u <= 180) & (v >= 10) & (v <= 145)
    rgb = np.zeros((*host.shape, 3), np.uint8)

    def track(name, mask):
        return rv.Track(name, {i: rv.Instance(name, 0.8, mask) for i in range(4)})

    def views(z):
        return [rv.Keyframe(i, rv.Frame(rgb, (200, 200, 100, 80), depth=z), 0, 1) for i in range(4)]

    a = track("marking", patch)
    b = track("panel", host)
    assert _unresolved(views(depth), a, b)
    assert not _unresolved(views(depth - 0.012 * patch), a, b)
    assert not _unresolved(views(np.where(patch, 0, depth)), a, b)
    assert not _unresolved(views(None), a, b)
    assert not _unresolved(views(depth), a, track("panel", host & ~patch))
    assert not _unresolved(views(depth), b, a)


def test_native_rgb_revisits_use_depth_in_the_registered_frame(tmp_path):
    path = tmp_path / "two-depths.avi"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 12, (512, 256))
    if not writer.isOpened():
        pytest.skip("MJPEG unavailable")
    rng = np.random.default_rng(77)
    tiles = rng.integers(30, 185, (2, 166, 138, 3), dtype=np.uint8)
    for i in range(6):
        image = np.full((256, 512, 3), 245, np.uint8)
        for tile, x in zip(tiles, [20 + i * 16, 249 + i * 20], strict=True):
            image[40:206, x : x + 138] = tile
        writer.write(image)
    writer.release()
    calls = []

    def depth(image):
        calls.append(True)
        z = np.ones(image.shape[:2])
        z[:, 240:] = 0.8
        return z * (1.7 + len(calls) * 0.11)

    root = tmp_path / "guided"
    rv.video_scene(
        path,
        root,
        backend="components",
        intrinsics=(400, 400, 255.5, 127.5),
        baseline=16 / 400,
        up=(0, -1, 0),
        height=0.2,
        tracking="revisit",
        predictor=depth,
        min_motion=0.02,
        resolution=32,
        record=True,
        preview=None,
    )
    scene = rv.Scene.load(root)
    assert len(calls) == 6 and len(scene.nodes) == 2
    assert scene.evidence["scale_source"] == "baseline"
    assert scene.evidence["tracking"] == "revisit" and scene.evidence["depth"] == "monocular"
    assert min(d["samples"] for d in scene.evidence["depth_guidance"]) >= 12
    for f in rv.Recording.load(root).data["frames"]:
        z = np.load(root / f["depth_m"])
        np.testing.assert_allclose([z[124, 150], z[124, 370]], [1.0, 0.8], atol=0.05)

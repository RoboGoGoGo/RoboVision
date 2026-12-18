"""Metric panel sweeps with known projection, including camera offsets."""

import numpy as np
import pytest
import roboassets as ra

from robovision.face_capture import FaceCapture


def housing():
    return ra.Asset(
        "case",
        (
            ra.Part(
                "shell", (0, 0, 0.2), (0.5, 0.3, 0.4), ra.Finish((160, 165, 170)), "body", mass=5
            ),
        ),
    )


K = [[400, 0, 160], [0, 400, 120], [0, 0, 1]]
POSE = [[1, 0, 0, 0.08], [0, 0, 1, -1.15], [0, -1, 0, 0.2], [0, 0, 0, 1]]


def sample(frames, **options):
    return FaceCapture.sample(housing(), frames, intrinsics=K, world_from_camera=POSE, **options)


def test_metric_registration():
    v, u = np.indices((240, 320))

    def images():
        for d in np.linspace(0, 0.16, 9):
            # Off-center perspective, with ground truth defined in physical coordinates.
            x = 0.08 + (u - 160) * (1 - d) / 400
            z = 0.2 - (v - 120) * (1 - d) / 400
            panel = (abs(x - 0.02) < 0.1) & (abs(z - 0.31) < 0.06)
            depth = np.where(panel, 1 - d, 1.0)
            depth[0, 0] = np.inf
            rgb = np.zeros((*depth.shape, 3), np.uint8)
            rgb[panel, 1] = 250
            yield rgb, depth

    sequence = sample(images(), resolution=160)
    face = sequence.face
    assert face.name == "-y"
    assert face.shape == (128, 160)
    np.testing.assert_allclose(face.point(-0.5, -0.5), [-0.25, -0.15, 0.4])
    for i, mask in enumerate(sequence.colors[:, :, :, 1] > 0):
        measured = face.rectangle(mask)
        np.testing.assert_allclose(
            measured[:, face.side], [[-0.08, 0.25], [0.12, 0.37]], atol=0.005
        )
        assert np.median(sequence.heights[i, mask]) == pytest.approx(i * 0.02, abs=1e-6)


def test_holes_and_bad_camera():
    d = np.ones((240, 320), np.float32)
    d[100:140, 120:160] = np.nan
    seq = sample([(None, d)] * 6)
    assert seq.colors is None
    assert np.isnan(seq.heights[0]).sum() > 300
    assert np.nanmax(abs(seq.heights[0])) < 1e-6
    with pytest.raises(ValueError, match="fully visible"):
        sample([(None, d)] * 6, face="+y")
    with pytest.raises(ValueError, match="Insufficient depth"):
        sample([(None, d)] * 5 + [(None, d * 1000)])
    with pytest.raises(ValueError, match="equally sized"):
        sample([(None, d)] * 5 + [(None, d[:-1])])
    with pytest.raises(ValueError, match="at least five"):
        sample([(None, d)] * 4)
    with pytest.raises(ValueError, match="rigid"):
        FaceCapture.sample(
            housing(), [(None, d)] * 5, intrinsics=K, world_from_camera=np.zeros((4, 4))
        )


def multi_frames():
    v, u = np.indices((240, 320))
    stroke = np.r_[np.linspace(0, 1, 8), np.linspace(1, 0, 8), np.zeros(8)]
    for slide, press in zip(0.12 * stroke, -0.007 * np.roll(stroke, 8), strict=True):
        d = np.ones(v.shape)
        for offset, xc, zc, width, height in [
            (slide, 0, 0.29, 0.39, 0.15),
            (press, 0.03, 0.09, 0.06, 0.04),
        ]:
            x = 0.08 + (u - 160) * (1 - offset) / 400
            z = 0.2 - (v - 120) * (1 - offset) / 400
            mask = (abs(x - xc) < width / 2) & (abs(z - zc) < height / 2)
            d[mask] = 1 - offset
        yield None, d


def test_multi_depth_camera():
    from robovision.part_motion import depth_motions

    capture = sample(multi_frames(), resolution=128)
    motions, _ = depth_motions(capture)
    assert [m.kind for m in motions] == ["slide", "push"]
    for candidate, travel in zip(motions, [0.12, 0.007], strict=True):
        assert candidate.travel == pytest.approx(travel, abs=1e-5)
        assert len(list(candidate.events())) == 2


def recorded_take(root, *, moving=False):
    import robovision as rv
    from robovision.recording import Writer, entities_for

    obj = rv.Node(
        "cabinet", "fixture", ra.ggg.dumps(housing(), inline=True), (0.5, 0.7, 0), yaw=0.41
    )
    scene = rv.Scene(rv.Camera((400, 400, 160, 120), (0, -1, 0), 0.2), (obj,))
    scene.save(root)
    writer = Writer(root, "action")
    for index, (_, depth) in enumerate(multi_frames()):
        rgb = np.full((*depth.shape, 3), [46, 83, 140], np.uint8)
        pose = obj.place.root @ POSE
        if moving:
            pose[0, 3] += 0.01 * index
        writer.frame(index * 3, rgb, depth=depth, pose=pose)
    writer.finish(
        entities=entities_for(scene, []),
        calibration={"fixed_camera": True, "intrinsics": scene.camera.intrinsics},
        fps=30,
    )
    return obj


def test_recording_to_controls_and_scene(tmp_path):
    import json
    from hashlib import sha256

    import robovision as rv
    from robovision.__main__ import main

    take = tmp_path / "recording"
    original = recorded_take(take)
    output = tmp_path / "discovered"
    main(["discover", str(take), "--tray", "--face=-y", "-o", str(output)])
    report = json.loads((output / "discovery.json").read_text())
    plan = output / "parts.json"
    assert report["frame_indices"] == list(range(0, 72, 3))
    assert report["time_s"][-1] == pytest.approx(2.3)
    assert report["recording"] == rv.Recording.load(take).id
    assert len(report["events"]) == 4
    assert {t["kind"] for t in report["controls"].values()} == {"tray", "push"}
    assert not report["rejected"]
    for name, digest in report["sha256"].items():
        assert digest == sha256((output / name).read_bytes()).hexdigest()
    main(["scenario", str(take), "--parts", str(plan), "-o", str(tmp_path / "room")])
    result = rv.Scenario.load(tmp_path / "room")
    (node,) = result.scene.nodes
    assert node.translation == original.translation and node.yaw == original.yaw
    assert node.record == (output / "model.ggg").read_bytes()
    assert len(result.goals) == 2
    assert all(p.finish.rgb == (46, 83, 140) for p in node.place.asset.parts if p.link != "fixed")
    rv.export_assets(take, tmp_path / "out.ggg", parts=plan)
    assert (tmp_path / "out.ggg").read_bytes() == node.record
    assert rv.Recording.load(take).nodes()[0].record == original.record


def test_manifest_and_unmoved_case(tmp_path):
    import json

    from robovision.discover_parts import discover_source

    take = tmp_path / "take"
    recorded_take(take)
    depth = np.ones((240, 320))
    np.save(tmp_path / "depth.npy", depth)
    path = tmp_path / "input.json"
    path.write_text(
        json.dumps({"depth": ["depth.npy"] * 7, "intrinsics": K, "world_from_camera": POSE})
    )
    report = discover_source(take, tmp_path / "out", capture=path)
    assert report["status"] == "no_controls"
    assert [f.name for f in (tmp_path / "out").iterdir()] == ["discovery.json"]
    assert str(tmp_path) not in (tmp_path / "out/discovery.json").read_text()
    moving = tmp_path / "moving"
    recorded_take(moving, moving=True)
    with pytest.raises(ValueError, match="Camera moved"):
        discover_source(moving, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_appearance_requires_explicit_color_request(tmp_path):
    import robovision as rv

    node = rv.Node("unit", "object", ra.ggg.dumps(housing(), inline=True), (0, 0, 0))
    args = {"intrinsics": K, "world_from_camera": POSE, "face": "-y"}
    depths = [d for _, d in multi_frames()]
    with pytest.raises(ValueError, match="RGB"):
        rv.discover_parts(node, [(None, d) for d in depths], appearance=True, **args)

    def reused():
        frame = np.empty((240, 320, 3), np.uint8)
        for i, d in enumerate(depths):
            frame[:] = [35, 150, 184] if i == 0 else [255, 0, 0]
            yield frame, d

    assert rv.discover_parts(node, reused(), **args).texture is None
    result = rv.discover_parts(node, reused(), appearance=True, **args)
    assert result.texture.shape == (160, 200, 3)
    np.testing.assert_array_equal(result.texture[25, 120], [35, 150, 184])
    report = result.save(tmp_path / "demo")
    assert "preview.glb" in report["sha256"]

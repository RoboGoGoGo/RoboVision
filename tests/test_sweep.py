"""Central object segmentation and independent metric scan output."""

import json
from dataclasses import replace

import numpy as np
import pytest

import robovision as rv
from robovision.__main__ import main
from robovision.subject import _Candidates, _choose, _rank, _select

pytest.importorskip("skimage")
pytest.importorskip("trimesh")


@pytest.fixture
def orbit():
    v, u = np.indices((128, 165))
    mask = (u - 82) ** 2 + (v - 64) ** 2 <= 30**2
    frames = []
    poses = []
    for angle in np.linspace(0, 1.8, 8):
        rgb = np.zeros((*mask.shape, 3), np.uint8)
        rgb[mask] = [175, 115, 50]
        frames.append(rv.Frame(rgb, (180, 180, 82, 64), mask=mask))
        c, s = np.cos(angle), np.sin(angle)
        pose = np.eye(4)
        pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        pose[:3, 3] = [-s, 0, 1 - c]
        poses.append(pose)
    return tuple(frames), rv.Registration(tuple(poses), (), "arbitrary")


def test_center_masks_and_geometry(orbit):
    frames, alignment = orbit
    fg = frames[0].mask
    boxes = np.stack([fg, ~fg, np.zeros_like(fg)] * 15)
    scores = _rank(boxes, np.ones(len(boxes)))
    assert scores.argmax() == 0 and np.isfinite(scores).all()
    options = []
    for i in range(len(frames)):
        wrong = np.roll(fg, (-1) ** i * 55, axis=1)
        masks = np.stack([fg, wrong]) if i else np.stack([wrong, wrong])
        item = _Candidates(
            np.packbits(masks, axis=2), fg.shape[1], np.array([0.8, 0.85 if i == 3 else 0.2])
        )
        assert np.array_equal(masks[0], item.mask(0, fg.shape))
        options.append(item)
    result = _choose(frames, alignment, options)
    assert result.retained == tuple(range(1, 8))
    assert result.agreement[0] < 0.25 < min(result.agreement[1:])
    assert np.array_equal(result.masks[3], fg)
    scanner = rv.ObjectScanner()
    scan = scanner.scan(frames, alignment, foreground=result, extent=0.32)
    assert scan.fusion["sweep"]["retained"] == list(range(1, 8))
    assert scan.fusion["sweep"]["masks"] == "provided_selection"
    assert np.isclose(scan.mesh.extents.max(), 0.32)
    assert np.allclose(scan.fusion["camera_from_first"][0], np.eye(4))


def test_scan_without_model_or_download(orbit, tmp_path):
    frames, alignment = orbit
    scanner = rv.ObjectScanner()
    scan = scanner.scan(frames, alignment, extent=0.4, label="orb", mass=0.25)
    assert scanner.masker is scanner.motion is scanner.scale_predictor is None
    assert scan.fusion["sweep"]["masks"] == "supplied"
    assert np.allclose(scan.fusion["sweep"]["up_in_retained_camera"], [0, -1, 0])
    assert scan.mesh.is_watertight
    report = scan.save(tmp_path / "scan")
    assert "preview" not in report and not list((tmp_path / "scan").glob("*.webp"))
    assert rv.Node.from_scan(tmp_path / "scan").label == "orb"
    assert scan.asset.parts[0].mass == pytest.approx(0.25)
    with pytest.raises(ValueError, match="every view"):
        scanner.scan([replace(frames[0], mask=None), *frames[1:]], alignment)
    with pytest.raises(ValueError, match="3 to 32"):
        scanner.scan(frames[:1], alignment)
    with pytest.raises(ValueError, match="extent"):
        scanner(frames, extent=0.25, baseline=0.04)
    with pytest.raises(ValueError, match="up vector"):
        scanner.scan(frames, alignment, up=[0, 0, 0], extent=0.5)


def test_estimated_input_path(orbit):
    frames, alignment = orbit

    def motion(images, *, baseline):
        assert baseline is None
        return [replace(frame, mask=None) for frame in frames], alignment

    def masks(views, registration):
        assert len(views) == len(frames) and registration == alignment
        return rv.ObjectMasks(tuple(f.mask for f in frames), tuple(range(8)), (0.9,) * 8)

    scanner = rv.ObjectScanner(
        motion=motion, masker=masks, scale_predictor=lambda x: np.full(x.shape[:2], 0.44)
    )
    scan = scanner([f.rgb for f in frames])
    assert scan.fusion["scale_source"] == "estimated"
    assert scan.fusion["sweep"]["masks"] == "custom"
    assert 0.4 < scan.fusion["meters_per_unit"] < 0.6


def test_sweep_video_intervals_and_cli(orbit, tmp_path, monkeypatch, capsys):
    cv = pytest.importorskip("cv2")
    path = tmp_path / "short.avi"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 10.0, (256, 128))
    if not writer.isOpened():
        pytest.skip("Video encoder unavailable")
    for i in range(20):
        writer.write(np.full((128, 256, 3), [50, 21, i * 10], np.uint8))
    writer.release()
    images, ids = rv.sweep_frames(path, samples=4, long_edge=128, start=5, stop=18)
    assert ids == (5, 9, 13, 17)
    assert all(image.shape == (64, 128, 3) for image in images)
    for i, image in zip(ids, images, strict=True):
        assert np.allclose(image[12, 28], [i * 10, 21, 50], atol=5)
    with pytest.raises(ValueError, match="interval"):
        rv.sweep_frames(path, samples=8, start=14)
    with pytest.raises(ValueError, match="samples"):
        rv.sweep_frames(path, samples=34)
    frames, registration = orbit

    def predict(self, images, *, baseline):
        assert len(images) == len(frames) and baseline is None
        return frames, registration

    monkeypatch.setattr(rv.CameraMotion, "__init__", lambda self, **kw: None)
    monkeypatch.setattr(rv.CameraMotion, "__call__", predict)
    output = tmp_path / "out"
    main(
        [
            "object",
            str(path),
            "--extent",
            ".24",
            "--refine",
            "--preview",
            "--texture",
            "patches",
            "--samples",
            "8",
            "--label",
            "orb",
            "-o",
            str(output),
        ]
    )
    assert json.loads(capsys.readouterr().out)["views"] == 8
    report = json.loads((output / "scan.json").read_text())
    assert max(report["size_m"]) == pytest.approx(0.24)
    assert report["texture"]["selection"] == "patches"
    index = report["preview"]["input"]
    assert report["preview"]["frame"] == report["fusion"]["sweep"]["video_frames"][index]
    copy = tmp_path / "repeat.webp"
    main(["preview", str(output), "-o", str(copy)])
    assert copy.read_bytes() == (output / "preview.webp").read_bytes()
    with pytest.raises(SystemExit):
        main(["preview", str(output), "-o", str(copy)])
    main(["preview", str(output), "-o", str(tmp_path / "still.png")])
    assert (tmp_path / "still.png").read_bytes().startswith(b"\x89PNG")
    assert report["fusion"]["sweep"]["video_frames"] == np.linspace(0, 19, 8).round().tolist()
    assert report["fusion"]["registration"][-1]["method"] == "feature_refinement"
    assert not report["fusion"]["registration"][-1]["accepted"]
    assert rv.Node.from_scan(output).label == "orb"

    class FakeClip:
        def __init__(self, *, object_labels, model_dir, device):
            assert object_labels[:3] == ("tennis ball", "mug", "key")
            assert model_dir == tmp_path and device == "cpu"
            self.labels = object_labels[:3]

        def rank_batch(self, subjects, *, limit):
            assert len(subjects) == 8 and limit == 3
            return [
                [
                    rv.Prediction(name, None, score)
                    for name, score in zip(self.labels, [0.32, 0.21, 0.18], strict=True)
                ]
                for _ in subjects
            ]

    monkeypatch.setattr("robovision.sweep.Recognizer", FakeClip)
    names = tmp_path / "labels.txt"
    names.write_text("tennis ball\n   mug\n\nkey\n")
    second = tmp_path / "named"
    main(
        [
            "object",
            str(path),
            "--extent",
            ".24",
            "--samples",
            "8",
            "--clip-dir",
            str(tmp_path),
            "--labels",
            str(names),
            "-o",
            str(second),
        ]
    )
    info = json.loads(capsys.readouterr().out)
    assert info["object_label"] == "tennis ball" and info["label_source"] == "predicted"
    assert rv.Node.from_scan(second).label == "tennis ball"
    assert str(tmp_path) not in (second / "scan.json").read_text()


@pytest.mark.parametrize("shift", [20, 40])
def test_recover_visible_subject_from_inconsistent_alternatives(orbit, shift):
    frames, alignment = orbit
    target = frames[0].mask
    options = []
    for i in range(len(frames)):
        offset = (shift if i % 2 else -shift, shift if i % 3 else -shift)
        wrong = np.roll(target, offset, axis=(0, 1))
        masks = np.packbits([target, wrong], axis=2)
        options.append(_Candidates(masks, target.shape[1], np.array([0.45, 0.65])))
    if shift == 20:
        first = _select(frames, alignment, options, recover=False)
        assert np.mean(first.agreement) < 0.4
    else:
        with pytest.raises(ValueError):
            _select(frames, alignment, options, recover=False)
    result = _select(frames, alignment, options, recover=True)
    assert result.recovered and result.retained == tuple(range(len(frames)))
    assert all(np.array_equal(m, target) for m in result.masks)
    assert all(np.allclose(c.scores, [0.45, 0.65]) for c in options)
    scan = rv.ObjectScanner().scan(frames, alignment, foreground=result, extent=0.3)
    assert scan.fusion["sweep"]["edge_recovery"] is True


def test_mask_recovery_preserves_consistent_choices(orbit, monkeypatch):
    frames, alignment = orbit
    target = frames[0].mask
    candidate = _Candidates(np.packbits([target], axis=2), target.shape[1], np.array([1.0]))
    options = [candidate] * len(frames)

    def unexpected(*args):
        pytest.fail("Should not rescore consistent masks")

    monkeypatch.setattr("robovision.subject._edge_bonus", unexpected)
    result = _select(frames, alignment, options, recover=True)
    assert not result.recovered
    assert np.mean(result.agreement) > 0.7


def test_patch_export_preserves_observations_geometry_and_physics(orbit, tmp_path, monkeypatch):
    import trimesh

    from robovision import patches
    from robovision.visibility import select

    scan = rv.ObjectScanner().scan(*orbit, extent=0.3, mass=0.32)
    original = scan.save(tmp_path / "local")
    revised = scan.save(tmp_path / "patches", texture="patches")
    selection = revised["texture"]
    assert selection["selection"] == "patches"
    assert selection["seams"] < selection["initial_seams"] <= selection["observed_edges"]
    assert original["sha256"]["model.ggg"] == revised["sha256"]["model.ggg"]
    assert original["physics"] == revised["physics"]
    assert original["projected_area_fraction"] == revised["projected_area_fraction"]
    for k in ("exposure_gains", "color_gains", "extended_area_fraction"):
        assert original["texture"][k] == selection[k]

    def load(path):
        return trimesh.load(tmp_path / path / "model.glb", force="mesh", process=False)

    a, b = load("local"), load("patches")
    np.testing.assert_array_equal(a.triangles, b.triangles)
    assert len(b.vertices) < len(a.vertices)
    assert np.array_equal((select(scan, "cpu")[0] < 8), (select(scan, "cpu", patches=True)[0] < 8))
    assert rv.Node.from_scan(tmp_path / "patches").place.asset == scan.asset
    assert scan.node("orb", (0, 0, 0), texture="patches").evidence["scan"]["texture"] == selection
    monkeypatch.setattr(patches, "MAX_SAMPLES", 1)
    guarded = scan.save(tmp_path / "fallback", texture="patches")
    assert guarded["texture"]["fallback"] == "patch_memory_limit"
    assert guarded["texture"]["selection"] == "local"
    assert guarded["sha256"] == original["sha256"]
    with pytest.raises(ValueError, match="texture"):
        scan.save(tmp_path / "invalid", texture="patch")


@pytest.mark.parametrize("texture", ["local", "patches"])
def test_compact_glb_roundtrip(orbit, tmp_path, texture):
    import trimesh

    from robovision.appearance import project_base_color

    pytest.importorskip("cv2")
    frames, path = orbit
    rng = np.random.default_rng(42)
    frames = [replace(f, rgb=rng.integers(0, 256, f.rgb.shape, np.uint8)) for f in frames]
    scan = rv.ObjectScanner().scan(frames, path, extent=0.27, resolution=48)
    old = scan.save(tmp_path / "full", texture=texture, compact=False)
    small = scan.save(tmp_path / "small", texture=texture)
    assert old["sha256"]["model.ggg"] == small["sha256"]["model.ggg"]
    assert old["texture"]["simplified_pixels"] == 0
    assert small["texture"]["compact"] and small["texture"]["simplified_pixels"] > 0
    models = []
    for key in ("full", "small"):
        mesh = trimesh.load(tmp_path / key / "model.glb", force="mesh", process=False)
        mesh.apply_transform([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
        models.append(mesh)
    assert (tmp_path / "small" / "model.glb").stat().st_size < (
        tmp_path / "full" / "model.glb"
    ).stat().st_size
    np.testing.assert_array_equal(models[0].triangles, models[1].triangles)
    np.testing.assert_array_equal(models[0].visual.uv, models[1].visual.uv)
    first = scan.fusion["first_camera_from_asset"]
    for cam in scan.fusion["camera_from_first"][::3]:
        pose = np.asarray(cam) @ first
        (src, mask), (dst, other) = [
            project_base_color(m, pose, frames[0].intrinsics, frames[0].mask.shape) for m in models
        ]
        assert mask.sum() > 100
        np.testing.assert_array_equal(mask, other)
        np.testing.assert_array_equal(src, dst)


def test_camera_matched_preview(orbit, tmp_path):
    from hashlib import sha256

    from PIL import Image

    from robovision.preview import render_scan, save_pair

    pytest.importorskip("cv2")
    frames, registration = orbit
    fg = frames[0].mask
    frames = [
        replace(f, rgb=np.where(fg[..., None], f.rgb, np.array([0, 255, 0], np.uint8)))
        for f in frames
    ]
    chosen = rv.ObjectMasks(tuple(f.mask for f in frames), tuple(range(1, 8)), (0.9,) * 8)
    scan = rv.ObjectScanner().scan(
        frames, registration, extent=0.24, foreground=chosen, max_misses=0
    )
    out = tmp_path / "scan"
    report = scan.save(out, preview=True)
    assert report["sha256"] == scan.save(tmp_path / "same")["sha256"]
    info = report["preview"]
    assert info["input"] == 1 and info["view"] == 0 and "frame" not in info
    images = []
    for name in ("preview", "source"):
        path = out / (name + ".webp")
        assert info[name + "_sha256"] == sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as img:
            assert img.size == (384, 384)
            images.append(np.asarray(img.convert("RGBA")))
    a, b = [im[..., 3] >= 128 for im in images]
    assert (a & b).sum() / (a | b).sum() == pytest.approx(info["input_iou"])
    assert info["input_iou"] > 0.93
    # Changing every background pixel must not affect the masked input bytes.
    clean = [replace(v, rgb=np.where(v.mask[..., None], v.rgb, 0)) for v in scan.views]
    other = save_pair(tmp_path, replace(scan, views=clean), (out / "model.glb").read_bytes())
    assert other["source_sha256"] == info["source_sha256"]
    assert np.array_equal(a, np.asarray(render_scan(out))[..., 3] >= 128)
    with pytest.raises(ValueError, match="texture"):
        scan.save(tmp_path / "missing", texture=False, preview=True)
    with pytest.raises(ValueError, match="pinhole"):
        replace(scan, fusion=None).save(tmp_path / "missing", preview=True)
    assert not (tmp_path / "missing").exists()
    info["view"] = -1
    (out / "scan.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="camera"):
        render_scan(out)
    (out / "model.glb").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        render_scan(out)


def test_naming_scanned_objects_never_changes_physics(orbit, tmp_path):
    import roboassets as ra

    class Rank:
        labels = ("bottle", "book", "pillow")
        lead = 0.37

        def rank_batch(self, subjects, *, limit):
            assert limit == 3 and len(subjects) == 7
            assert all(s.method == "mask" and s.mask.shape == (61, 61) for s in subjects)
            return [
                [
                    rv.Prediction(k, None, v)
                    for k, v in zip(self.labels, [self.lead, 0.28, 0.2], strict=True)
                ]
                for _ in subjects
            ]

    frames, alignment = orbit
    chosen = rv.ObjectMasks(tuple(f.mask for f in frames), tuple(range(1, 8)), (0.9,) * 8)
    opts = {"extent": 0.24, "foreground": chosen, "resolution": 32}
    base = rv.ObjectScanner().scan(frames, alignment, **opts)
    assert "recognition" not in base.fusion
    sorter = Rank()
    scanner = rv.ObjectScanner(recognizer=sorter)
    scan = scanner.scan(frames, alignment, **opts)
    rec = scan.fusion["recognition"]
    assert rec["source"] == "predicted" and rec["label"] == "bottle" and rec["model"] == "custom"
    assert [v["input"] for v in rec["views"]] == list(range(1, 8))
    assert scan.node("item", (0, 0, 0)).label == "bottle"
    assert scan.node("item", (0, 0, 0), label="flask").label == "flask"
    assert scan.save(tmp_path / "auto")["sha256"] == base.save(tmp_path / "base")["sha256"]
    supplied = scanner.scan(frames, alignment, **opts, label="sphere", mass=0.81)
    assert supplied.fusion["recognition"]["source"] == "supplied"
    assert supplied.fusion["object_label"] == "sphere" and supplied.asset.parts[
        0
    ].mass == pytest.approx(0.81)
    sorter.lead = 0.285
    unsure = scanner.scan(frames, alignment, **opts)
    assert unsure.fusion["object_label"] == ""
    assert unsure.fusion["recognition"]["source"] == "unknown"
    assert unsure.save(tmp_path / "unknown")["sha256"] == scan.save(tmp_path / "copy")["sha256"]
    out = tmp_path / "catalog"
    rv.export_assets([tmp_path / "auto", tmp_path / "unknown"], out)
    with ra.ObservationLibrary(out) as library:
        objects = {o.label: o for o in library}
        assert set(objects) == {"bottle", "object"}
        a, b = [objects[k].data["evidence"] for k in ("bottle", "object")]
        assert a["recognition"] == rec and "predicted_label" in a["warnings"]
        assert "unidentified_object" in b["warnings"]
        assert b["recognition"]["decision"] == "ambiguous"
        assert objects["object"].asset == objects["bottle"].asset == base.asset


def test_studio_review_binds_to_exact_scan_without_rebuilding(orbit, tmp_path):
    from hashlib import sha256

    import roboassets as ra

    scan = rv.ObjectScanner().scan(*orbit, extent=0.25, resolution=32)
    scan.fusion["recognition"] = {"source": "unknown", "decision": "ambiguous"}
    root = tmp_path / "capture"
    scan.save(root)
    raw = (root / "scan.json").read_bytes()
    review = tmp_path / "review.json"
    doc = {
        "schema": "robovision/label-review/1",
        "scan_sha256": sha256(raw).hexdigest(),
        "label": "ball",
    }
    review.write_text(json.dumps(doc))
    out = tmp_path / "library"
    main(["asset", str(root), "-o", str(out), "--review", str(review)])
    with ra.ObservationLibrary(out) as library:
        (item,) = list(library)
        assert item.label == "ball" and item.asset == scan.asset
        assert item.visual() == (root / "model.glb").read_bytes()
        assert item.record() == (root / "model.ggg").read_bytes()
        evidence = item.data["evidence"]
        assert evidence["recognition"]["decision"] == "ambiguous"
        assert evidence["label_review"]["original_label"] == "object"
        assert "unidentified_object" not in evidence["warnings"]
    assert (root / "scan.json").read_bytes() == raw
    bad = tmp_path / "bad"
    with pytest.raises(ValueError, match="catalog"):
        rv.export_assets(root, tmp_path / "bad.ggg", reviews=review)
    with pytest.raises(ValueError, match="Duplicate"):
        rv.export_assets(root, bad, reviews=[review, review])
    (root / "scan.json").write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="does not match"):
        rv.export_assets(root, bad, reviews=review)
    for key, val in [
        ("label", " "),
        ("label", "bad\nname"),
        ("label", "n" * 81),
        ("scan_sha256", "1234"),
        ("schema", "unknown"),
    ]:
        review.write_text(json.dumps({**doc, key: val}))
        with pytest.raises(ValueError):
            rv.export_assets(root, bad, reviews=review)
    assert not bad.exists()

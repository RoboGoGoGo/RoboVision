"""Recover angular traces and repeated indicator effects with color alone."""

import json

import numpy as np
import pytest
import roboassets as ra

import robovision as rv
from robovision.parts import bind_parts

cv = pytest.importorskip("cv2")
QUAD = [[-0.5, -0.5], [159.5, -0.5], [159.5, 99.5], [-0.5, 99.5]]


def fixture():
    block = ra.Part(
        "block", (0, 0, 0.05), (0.16, 0.046, 0.1), ra.Finish((72, 80, 86)), "body", mass=1.3
    )
    return rv.Node(
        "station", "object", ra.ggg.dumps(ra.Asset("base", (block,)), inline=True), (0, 0, 0)
    )


def movie(*, mode="pair", noise=0):
    rng = np.random.default_rng(84)
    v, u = np.indices((100, 160))
    left = u - 40 + 1j * (62 - v)
    right = u - 119 + 1j * (62 - v)
    t = np.arange(145)
    drive = 3.55 * np.sin(t * np.pi / 36) ** 2
    other = 2.9 * np.sin(np.pi * np.clip((t - 23) / 56, 0, 1)) ** 2
    if mode == "sync":
        other = drive
    for i, (a, b) in enumerate(zip(drive, other, strict=True)):
        image = np.full((100, 160, 3), [52, 55, 61], np.uint8)
        if mode not in ("no_rim", "empty"):
            image[abs(left) < 21] = [171, 173, 169]
        if mode == "flash":
            a = 2 if a > 1 else 0
        pt = 12 * np.exp(1j * (a + 0.3))
        if mode == "linear":
            pt = 5 * a - 9
        if mode != "empty" and (mode != "miss" or i != 32):
            image[abs(left - pt) < 3.5] = [213, 110, 18]
        if mode in ("pair", "sync"):
            image[abs(right) < 19] = [173, 175, 169]
            image[abs(right - 11 * np.exp(1j * (1.57 - b))) < 3.1] = [10, 20, 36]
        if mode in ("pair", "miss", "contradict"):
            amplitude = a / 3.55
            if mode == "contradict" and i > 90:
                amplitude = 0
            image[10:21, 20:60] = [40, round(55 + 178 * amplitude), 80]
        if noise:
            image = np.clip(image + rng.normal(0, noise, image.shape), 0, 255).astype(np.uint8)
        yield image


def run(mode="pair", **options):
    return rv.discover_dials(
        fixture(), movie(mode=mode), face="-y", face_pixels=QUAD, resolution=160, **options
    )


def test_independent_rgb_dials_replay_and_effect(tmp_path):
    result = run(cap_depth_m=0.007, appearance=True)
    data = result.save(tmp_path / "run", validate=True)
    controls = result.plan["objects"]["station"]["controls"]
    assert len(controls) == 2
    sorted_controls = sorted(controls.items(), key=lambda e: e[1]["dial"]["center_m"][0])
    (first, a), (_, b) = sorted_controls
    assert a["dial"]["axis"] == [0, -1, 0]
    assert b["dial"]["axis"] == [0, 1, 0]
    assert data["rgb_prior"]["depth_source"] == "supplied"
    assert data["rgb_prior"]["depth_m"] == 0.007
    assert data["preview"]["appearance"]
    assert data["validation"][first]["opened"] == pytest.approx(3.55, abs=0.04)
    np.testing.assert_allclose(
        a["positions"], 3.55 * np.sin(np.arange(145) * np.pi / 36) ** 2, atol=0.055
    )
    (node,) = bind_parts([fixture()], json.loads((tmp_path / "run/parts.json").read_text()))
    assert (tmp_path / "run/model.ggg").read_bytes() == node.record
    responses = data["responses"]
    assert responses["evidence"] == "observation"
    (visible,) = responses["outputs"].values()
    assert visible["rule"]["kind"] == "proportional"
    assert visible["rule"]["inputs"] == [first]
    assert visible["check_error"] < 0.02
    controller = rv.Device.load(tmp_path / "run")
    controller.sample({joint.name: joint.travel * 0.5 for joint in node.place.asset.joints})
    assert list(controller.levels.values()) == pytest.approx([0.5])


@pytest.mark.parametrize("mode", ["flash", "no_rim", "linear", "sync", "empty"])
def test_no_projection_of_rejected_dials(mode, tmp_path):
    result = run(mode)
    assert result.node is None and result.plan is None
    report = result.save(tmp_path / "rejected", preview=True, validate=True)
    assert report["status"] == "no_controls"
    assert [p.name for p in (tmp_path / "rejected").iterdir()] == ["discovery.json"]
    if mode == "sync":
        assert "synchronized_motion" in {r["reason"] for r in report["rejected"]}


@pytest.mark.parametrize("mode", ["miss", "contradict"])
def test_missing_or_contradictory_observation_blocks_the_rule(mode):
    result = run(mode)
    assert len(result.report["controls"]) == 1
    assert result.report["rgb_prior"]["depth_source"] == "radius_estimate"
    assert not result.report["responses"]["outputs"]
    if mode == "miss":
        (c,) = result.plan["objects"]["station"]["controls"].values()
        assert c["positions"][32] is None


def test_rgb_video_manifest(tmp_path):
    from robovision.discover_parts import discover_source
    from robovision.recording import Writer, entities_for

    scene = rv.Scene(rv.Camera((400, 400, 90, 50), (0, -1, 0), 1), (fixture(),))
    take = tmp_path / "take"
    scene.save(take)
    writer = Writer(take, "photo")
    writer.frame(0, np.zeros((100, 160, 3), np.uint8))
    writer.finish(entities=entities_for(scene, []))
    path = tmp_path / "dials.avi"
    stream = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 15, (160, 100))
    if not stream.isOpened():
        pytest.skip("Need MJPEG")
    for rgb in movie(mode="one", noise=2):
        stream.write(cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
    stream.release()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"video": path.name, "face": "-y", "face_pixels": QUAD}))
    result = discover_source(
        take, tmp_path / "discovery", capture=manifest, rgb_dials=True, preview=True
    )
    assert result["frames"] == 145
    assert result["controls"]["dial_00"]["travel"] == pytest.approx(3.55, abs=0.12)
    info = json.loads((tmp_path / "discovery/discovery.json").read_bytes())
    assert info["time_s"][-1] == pytest.approx(144 / 15, abs=0.001)
    assert not info["preview"]["appearance"]
    assert str(tmp_path) not in json.dumps(info)
    with pytest.raises(ValueError, match="signal"):
        discover_source(take, tmp_path / "wrong", capture=manifest, rgb_dials=True, signal=True)


def test_dial_calibration_checks():
    with pytest.raises(ValueError, match="corners"):
        rv.discover_dials(fixture(), movie(), face="-y", face_pixels=[QUAD[0]] * 4)
    with pytest.raises(ValueError, match="face_pixels"):
        rv.discover_dials(fixture(), movie())
    with pytest.raises(ValueError, match="depth"):
        run(cap_depth_m=-0.02)
    with pytest.raises(ValueError, match="five"):
        rv.discover_dials(fixture(), [], face="-y", face_pixels=QUAD)

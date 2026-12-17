import json
from pathlib import Path

import numpy as np
import pytest

import robovision as rv
from robovision.__main__ import main

RGBD = Path(__file__).parents[1] / "examples" / "images" / "rgbd"
K = (200, 250, 49.5, 39.5)


def rectangle():
    rgba = np.zeros((80, 100, 4), np.uint8)
    rgba[20:70, 30:90] = (100, 130, 170, 255)
    return rgba


def test_metric_height_and_roll(tmp_path):
    source = rectangle()
    subject = rv.isolate(source)
    depth = np.full((80, 100), 2.0)
    depth[24:26, 33] = [np.nan, np.inf]
    depth[26:28, 33] = [0, -2]
    depth[28, 37] = 100
    np.save(tmp_path / "depth.npy", depth)
    frame = rv.DepthFrame.read(tmp_path / "depth.npy", K)
    measurement = frame.measure(subject)
    assert measurement.height_m == pytest.approx(0.4)
    assert measurement.valid_pixels == 2996
    assert measurement.foreground_pixels == 3000
    assert not measurement.underresolved
    rolled = rv.DepthFrame(depth, K, up=(2, 0, 0)).measure(subject)
    assert rolled.height_m == pytest.approx(0.6)
    # The principal point is in the original full frame, before cropping.
    known = rv.DepthFrame(depth, K, camera_height=0.24).measure(subject)
    assert known.height_m == pytest.approx(0.4)
    fit = rv.fit(source, reference="cooling_fan", depth=frame)
    assert fit.measurement == measurement
    assert np.ptp(fit.asset.bounds, axis=0)[2] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="height or"):
        rv.fit(source, height=0.35, depth=frame)


def test_overhead_view_requires_support():
    depth = np.full((80, 100), 1100, np.uint16)
    subject = rv.isolate(rectangle())
    with pytest.raises(ValueError, match="overhead"):
        rv.DepthFrame(depth, K, up=(0, 0, -1), scale=0.001).measure(subject)
    result = rv.DepthFrame(depth, K, up=(0, 0, -1), scale=0.001, camera_height=1.35).measure(
        subject
    )
    assert result.reference == "support"
    assert result.height_m == pytest.approx(0.25)
    assert not result.underresolved
    with pytest.raises(ValueError, match="support"):
        rv.DepthFrame(depth, K, up=(0, 0, -1), camera_height=1.35).measure(subject)


def test_insufficient_sampling():
    pixels = rectangle()
    pixels[24:, :, :] = 0
    frame = rv.DepthFrame(np.ones((80, 100)), K)
    assert frame.measure(rv.isolate(pixels)).underresolved
    with pytest.raises(ValueError, match="resolution"):
        rv.fit(pixels, reference="mug", depth=frame)


@pytest.mark.parametrize(
    "bad",
    [
        {"depth": np.zeros((80, 100))},
        {"depth": np.ones((100, 80))},
        {"depth": np.ones((80, 100, 3))},
        {"intrinsics": (0, 1, 2, 3)},
        {"up": (0, 0, 0)},
        {"scale": -1},
        {"camera_height": np.nan},
    ],
)
def test_bad_depth(bad):
    args = {"depth": np.ones((80, 100)), "intrinsics": K, **bad}
    with pytest.raises(ValueError):
        rv.DepthFrame(**args).measure(rv.isolate(rectangle()))


def test_reject_clipped():
    pixels = rectangle()
    pixels[:20, 30:90, 3] = 255
    with pytest.raises(ValueError, match="edge"):
        rv.DepthFrame(np.ones((80, 100)), K).measure(rv.isolate(pixels))


def test_rgbd_cli(tmp_path, capsys):
    output = tmp_path / "fan.ggg"
    args = [
        "fit",
        str(RGBD / "rgb.png"),
        "--mask",
        str(RGBD / "mask.png"),
        "--depth",
        str(RGBD / "depth.png"),
        "--accept-best",
        "-o",
        str(output),
    ]
    with pytest.raises(SystemExit):
        main(args)
    assert not output.exists()
    main(
        [
            *args,
            "--intrinsics",
            "440",
            "440",
            "191.5",
            "191.5",
            "--depth-scale",
            "0.001",
            "--up",
            "0",
            "-0.8660254",
            "-0.5",
            "--camera-height",
            "0.3954258",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["parameters"]["reference"] == "cooling_fan"
    assert report["measurement"]["reference"] == "support"
    assert report["dimensions_m"][2] == pytest.approx(0.2712, abs=0.001)
    assert output.is_file()


def test_robust_depth_rejects_background_leakage():
    depth = np.full((80, 100), 2.0)
    depth[20:23, 30:75] = 8
    subject = rv.isolate(rectangle())
    assert rv.DepthFrame(depth, K).measure(subject).height_m > 0.7
    filtered = rv.DepthFrame(depth, K, robust=True).measure(subject)
    assert filtered.height_m == pytest.approx(0.4)
    assert filtered.valid_pixels == 3000 - 135


def test_monocular_output_validation(tmp_path):
    output = tmp_path / "depth.npy"
    output.write_bytes(b"prior")
    with pytest.raises(SystemExit):
        main(["depth", str(RGBD / "rgb.png"), "-o", str(output)])
    assert output.read_bytes() == b"prior"

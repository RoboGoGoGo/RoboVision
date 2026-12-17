import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import robovision as rv
from robovision.__main__ import main
from robovision.metric import _resize, _scale, _weights
from robovision.monocular import depth_model


def test_pinned_parameters_reject_mismatched_snapshot(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"wrong file")
    with pytest.raises(ValueError, match="pinned"):
        _weights(tmp_path)
    with pytest.raises(ValueError, match="da3"):
        depth_model("unknown")


def test_focal_in_network_pixels():
    assert _scale((378, 504), (480, 640), (600, 600, 319.5, 239.5)) == pytest.approx(1.575)
    assert _scale((280, 504), (540, 960), (600, 540, 0, 0)) == pytest.approx((315 + 280) / 600)
    for bad in (np.nan, -1, 0, np.inf):
        with pytest.raises(ValueError, match="focal"):
            _scale((378, 504), (480, 640), (bad, 500, 0, 0))


def test_resize_patch_grid():
    pytest.importorskip("cv2")
    for w, h, width, height in (
        (640, 480, 504, 378),
        (540, 960, 280, 504),
        (504, 504, 504, 504),
        (320, 180, 504, 280),
    ):
        assert _resize(np.zeros((h, w, 3), np.uint8)).shape == (height, width, 3)
    with pytest.raises(ValueError, match="panorama"):
        _resize(np.zeros((16, 300, 3), np.uint8))


def test_explicit_metric_intrinsics_reach_estimator(monkeypatch, tmp_path):
    import robovision.metric as metric

    intrinsics = (250, 250, 99.5, 79.5)

    def estimate(self, image, *, intrinsics):
        assert tuple(intrinsics) == (250, 250, 99.5, 79.5)
        return np.full((160, 200), 1.5)

    monkeypatch.setattr(metric.MetricDepth, "__init__", lambda self, **kw: None)
    monkeypatch.setattr(metric.MetricDepth, "__call__", estimate)
    rgb = np.zeros((160, 200, 3), np.uint8)
    mask = np.zeros(rgb.shape[:2], bool)
    mask[50:100, 80:120] = True
    scene = rv.capture(
        rgb,
        instances=[rv.Instance("block", 0.8, mask)],
        intrinsics=intrinsics,
        predictor=rv.MetricDepth(),
        allow_unanchored=True,
    )
    assert scene.evidence["intrinsics"] == "supplied"
    assert scene.evidence["depth_model"] == "da3"
    image = tmp_path / "rgb.png"
    Image.fromarray(rgb).save(image)
    target = tmp_path / "z.npy"
    main(
        [
            "depth",
            str(image),
            "--depth-model",
            "da3",
            "--intrinsics",
            *map(str, intrinsics),
            "-o",
            str(target),
        ]
    )
    assert np.all(np.load(target) == 1.5)
    with pytest.raises(SystemExit):
        main(
            [
                "asset",
                str(image),
                "--depth",
                str(target),
                "--depth-model",
                "da3",
                "-o",
                str(tmp_path / "bad"),
            ]
        )


@pytest.mark.skipif(
    not os.environ.get("RV_DA3_DIR"), reason="Requires the optional pinned DA3 snapshot"
)
def test_metric_snapshot():
    im = Image.open(Path(__file__).parents[1] / "examples/images/desk/rgb.png")
    model = rv.MetricDepth(
        model_dir=os.environ["RV_DA3_DIR"], device=os.environ.get("ROBOVISION_DEVICE", "cpu")
    )
    a = model(im, intrinsics=[697, 697, 479.5, 319.5])
    b = model(im, intrinsics=[1394, 1394, 479.5, 319.5])
    assert a.shape == im.size[::-1] and np.isfinite(a).all() and np.all(a > 0)
    np.testing.assert_allclose(a * 2, b, rtol=5e-5, atol=1e-5)

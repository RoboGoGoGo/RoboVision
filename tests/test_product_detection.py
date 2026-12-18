"""Check object selection separately from appearance and geometry acceptance."""

import os
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import robovision as rv
from robovision import product_detection

cv = pytest.importorskip("cv2")
pytest.importorskip("trimesh")
IMAGES = Path(__file__).resolve().parents[1] / "examples" / "images"
BOX = IMAGES / "box"
BOTTLE = IMAGES / "twin" / "view-0.png"
K = (1066.778, 1067.487, 312.9869, 241.3109)


def detector(monkeypatch, items):
    def create(backend, **kwargs):
        assert backend == "grounded" and len(kwargs["labels"]) == 1
        return lambda image: items

    monkeypatch.setattr(product_detection, "Segmenter", create)


def test_ambiguous_target_click_and_reuse(tmp_path, monkeypatch):
    sugar = np.asarray(Image.open(BOX / "mask.png").convert("L")) > 127
    other = np.roll(sugar, -200, axis=1)
    detector(monkeypatch, [rv.Instance("box", 0.62, other), rv.Instance("box", 0.59, sugar)])
    args = {"find": "box", "longest": 0.176, "intrinsics": K}
    review = tmp_path / "review"
    result = rv.export_twin(BOX / "sugar.png", review, **args)
    assert result["status"] == "review" and "Multiple" in result["reason"]
    assert len(result["detection"]["views"][0]["candidates"]) == 2
    assert not (review / "model.ggg").exists()
    output = tmp_path / "selected"
    built = rv.export_twin(BOX / "sugar.png", output, at=(330, 213), **args)
    assert built["status"] == "built" and built["detection"]["point_xy"] == [330, 213]
    view = built["detection"]["views"][0]
    mask = output / view["mask"]
    assert view["sha256"] == sha256(mask.read_bytes()).hexdigest()
    assert np.array_equal(np.asarray(Image.open(mask)) > 127, sugar)
    # The search phrase does not override the observed label or certify the donor.
    assert built["label"] == "box" and not built["identity_verified"]
    manual = rv.export_twin(
        BOX / "sugar.png", tmp_path / "manual", mask=mask, longest=0.176, intrinsics=K
    )
    np.testing.assert_allclose(built["size_m"], manual["size_m"])


def test_point_prefers_whole_product_and_respects_alpha(tmp_path, monkeypatch):
    full = np.asarray(Image.open(BOTTLE))[:, :, 3] > 127
    missing = full.copy()
    missing[210:260, 182:266] = False
    part = full.copy()
    part[:300] = False
    monkeypatch.setattr(
        product_detection,
        "_point",
        lambda *args: [rv.Instance("point", 0.96, part), rv.Instance("point", 0.92, missing)],
    )
    result = rv.export_twin(BOTTLE, tmp_path / "point", at=(224, 320))
    assert result["reference"] == "milk_bottle"
    view = result["detection"]["views"][0]
    assert view["selected"] == 1 and view["boundary"] == "input_cutout"
    assert np.array_equal(np.asarray(Image.open(tmp_path / "point" / view["mask"])) > 127, full)


def test_failed_or_uncertain_localization(tmp_path, monkeypatch):
    detector(monkeypatch, [])
    result = rv.export_twin(BOTTLE, tmp_path / "missing", find="toothbrush")
    assert result["status"] == "review" and "No product" in result["reason"]
    clipped = np.zeros((448, 448), bool)
    clipped[:120, 50:150] = True
    detector(monkeypatch, [rv.Instance("bottle", 0.98, clipped)])
    result = rv.export_twin(BOTTLE, tmp_path / "edge", find="bottle")
    assert result["status"] == "review" and "edge" in result["reason"]
    for bad in [
        {"at": (-1, 33)},
        {"find": ""},
        {"at": (200, 300), "mask": clipped},
        {"detector_dir": tmp_path},
    ]:
        with pytest.raises(ValueError):
            rv.export_twin(BOTTLE, tmp_path / "bad", **bad)
    assert not (tmp_path / "bad").exists()


@pytest.mark.skipif(not os.getenv("RV_GROUNDED_DIR"), reason="optional local weights")
@pytest.mark.parametrize("click", [True, False])
def test_actual_sugar_localization(tmp_path, click):
    models = Path(os.environ["RV_GROUNDED_DIR"])
    kwargs = (
        {"at": (330, 213)}
        if click
        else {"find": "sugar box", "detector_dir": models / "grounding-dino-tiny"}
    )
    result = rv.export_twin(
        BOX / "sugar.png",
        tmp_path / "actual",
        sam_dir=models / "SlimSAM-uniform-77",
        longest=0.176,
        intrinsics=K,
        **kwargs,
    )
    assert result["status"] == "built" and result["metrics"]["mask_iou"] > 0.94
    assert result["size_m"] == pytest.approx([0.087, 0.036, 0.176], abs=0.003)

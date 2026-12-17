import os
from pathlib import Path

import numpy as np
import pytest

from robovision import Instance, Segmenter
from robovision.grounded import suppress, vocabulary


def test_vocabulary():
    assert vocabulary([" Tea   POT ", "tea pot", "Cup"]) == ("tea pot", "cup")
    for labels in ([], ["  "], ["two. labels"], "box", ["[SEP]"]):
        with pytest.raises(ValueError):
            vocabulary(labels)
    with pytest.raises(ValueError, match="grounded"):
        Segmenter("components", labels=["mug"])


def test_mask_suppression():
    left = np.zeros((40, 40), bool)
    left[:, :20] = True
    duplicate = np.roll(left, 2, axis=1)
    items = [
        Instance("cup", 0.45, duplicate),
        Instance("box", 0.31, ~left),
        Instance("mug", 0.71, left),
    ]
    assert [i.label for i in suppress(items)] == ["mug", "box"]
    assert suppress([]) == []


@pytest.mark.skipif(not os.getenv("RV_GROUNDED_DIR"), reason="optional local weights")
def test_grounded_on_render():
    root = Path(os.environ["RV_GROUNDED_DIR"])
    model = Segmenter(
        "grounded",
        device=os.getenv("ROBOVISION_DEVICE", "cpu"),
        labels=["computer keyboard", "coffee mug", "electric fan"],
        detector_dir=root / "grounding-dino-tiny",
        sam_dir=root / "SlimSAM-uniform-77",
    )
    image = Path(__file__).resolve().parents[1] / "examples/images/desk/rgb.png"
    found = model(image)
    assert any(i.label == "computer keyboard" for i in found)
    assert all(i.mask.shape == (640, 960) and i.mask.dtype == bool for i in found)
    assert model(image, threshold=1.0) == []


def test_combined_detector_respects_vocabulary_and_priority():
    from robovision.grounded import combine

    left = np.zeros((20, 20), bool)
    left[:, :10] = True
    known = [Instance("cat", 0.98, ~left), Instance("keyboard", 0.72, left)]
    prompted = [Instance("laptop", 0.91, left), Instance("drill", 0.55, ~left)]
    result = combine(known, prompted, ["keyboard", "drill", "laptop"])
    assert [it.label for it in result] == ["keyboard", "drill"]
    assert combine([], prompted, ["laptop", "drill"]) == prompted


def test_consensus_requires_mask_and_label_agreement():
    from robovision.grounded import consensus

    mask = np.zeros((20, 36), bool)
    mask[:, :12] = True
    other = np.roll(mask, 14, axis=1)
    shifted = np.roll(mask, 4, axis=1)
    known = [Instance("cup", 0.9, mask), Instance("bowl", 0.99, other)]
    assert consensus(known, []) == []
    assert consensus(known, [Instance("cup", 0.85, other)]) == []
    assert consensus(known, [Instance("bottle", 0.8, mask)]) == []
    assert consensus(known, [Instance("cup", 0.85, np.roll(mask, 5, axis=1))]) == []
    (hit,) = consensus(known, [Instance("cup", 0.8, shifted)])
    assert hit.mask is shifted
    assert hit.score == pytest.approx(np.sqrt(0.9 * 0.8) * 0.5)
    candidates = [
        Instance("cup", 0.8, shifted),
        Instance("bowl", 0.81, other),
        Instance("cup", 0.7, mask),
    ]
    hits = consensus(known, candidates)
    assert [h.label for h in hits] == ["bowl", "cup"]
    assert hits[1].mask is mask


@pytest.mark.skipif(not os.getenv("RV_GROUNDED_DIR"), reason="optional local weights")
def test_consensus_on_render():
    root = Path(os.environ["RV_GROUNDED_DIR"])
    model = Segmenter(
        "consensus",
        device=os.getenv("ROBOVISION_DEVICE", "cpu"),
        detector_dir=root / "grounding-dino-tiny",
        sam_dir=root / "SlimSAM-uniform-77",
    )
    image = Path(__file__).resolve().parents[1] / "examples/images/desk/rgb.png"
    results = model(image)
    assert any(i.label == "keyboard" for i in results)
    assert all(i.label in model.known.labels and 0 < i.score <= 1 for i in results)

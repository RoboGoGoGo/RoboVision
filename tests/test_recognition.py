import os
from pathlib import Path

import pytest

import robovision as rv


def test_open_vocabulary_guard():
    a = rv.Prediction("mug", "mug", 0.32)
    b = rv.Prediction("can", None, 0.29)
    assert rv.propose([a, b]) == "mug"
    assert rv.propose([b, a]) is None
    assert rv.propose([a]) is None
    assert rv.propose([a, rv.Prediction("bowl", None, 0.31)]) is None
    assert rv.propose([rv.Prediction("mug", "mug", 0.23), rv.Prediction("cup", None, 0.16)]) is None


@pytest.mark.skipif(not os.environ.get("RV_CLIP_DIR"), reason="Requires local CLIP checkpoint")
def test_clip_local():
    recognizer = rv.Recognizer(model_dir=os.environ["RV_CLIP_DIR"], extra_labels=["gold ring"])
    assert "gold ring" in recognizer.labels
    root = Path(__file__).parents[1] / "examples/images"
    results = recognizer.rank(root / "microwave.png", limit=4)
    assert len(results) == 4
    assert results[0].similarity > results[-1].similarity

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


@pytest.mark.skipif(not os.environ.get("RV_CLIP_DIR"), reason="Requires local CLIP checkpoint")
def test_multiview_material_scores():
    root = Path(__file__).parents[1] / "examples/images/carton"
    views = [
        rv.Frame.capture(
            root / f"{i}.png", intrinsics=(740, 740, 239.5, 239.5), mask=root / f"{i}-mask.png"
        )
        for i in (0, 1)
    ]
    estimator = rv.MaterialEstimator(
        device=os.environ.get("ROBOVISION_DEVICE", "cpu"), model_dir=os.environ["RV_CLIP_DIR"]
    )
    report = estimator(views)
    assert report["view_indices"] == [0, 1]
    assert len(report["mean_cosine"]) == 8 and report["margin"] >= 0


def test_object_names_are_distinct_and_unambiguous():
    from robovision.recognition import object_vocabulary

    assert object_vocabulary([" blue  pen ", "ball"]) == ("blue pen", "ball")
    assert object_vocabulary(rv.sweep_labels()) == rv.sweep_labels()
    for bad in [
        [],
        ["chair"],
        "abc",
        ["a", "A"],
        ["tea_pot", "tea pot"],
        ["x", None],
        ["a", "b" * 81],
        ["x", "y\nz"],
    ]:
        with pytest.raises(ValueError):
            rv.Recognizer(object_labels=bad)
    with pytest.raises(ValueError, match="Choose"):
        rv.Recognizer(vocabulary=["metal", "plastic"], object_labels=["can", "bell"])


def test_consensus_requires_score_margin_and_votes():
    from robovision.labels import consensus

    def row(a, b):
        return [rv.Prediction("ball", None, a), rv.Prediction("mug", "mug", b)]

    good = row(0.37, 0.25)
    weak = row(0.18, 0.11)
    confusing = row(0.30, 0.29)
    split = row(0.30, 0.31)
    ids = [0, 3, 6, 9]
    agree = consensus([good, good, split, good], ids)
    assert agree["label"] == "ball" and agree["agreement"] == 0.75
    assert agree["margin"] == pytest.approx(0.0875)
    assert [v["input"] for v in agree["views"]] == ids
    assert [v["label"] for v in agree["views"]] == ["ball", "ball", "mug", "ball"]
    for rows, reason in [
        ([weak] * 4, "weak_similarity"),
        ([confusing] * 4, "ambiguous"),
        ([good, good, split, split], "disagreement"),
    ]:
        report = consensus(rows, ids)
        assert report["label"] is None and report["decision"] == reason
    with pytest.raises(ValueError, match="same"):
        consensus([good, good, good, weak[:1]], ids)
    with pytest.raises(ValueError, match="Nonfinite"):
        consensus([row(float("nan"), 0.29)] * 4, ids)


@pytest.mark.skipif(not os.environ.get("RV_CLIP_DIR"), reason="Requires local CLIP checkpoint")
def test_clip_object_prompt_vocabulary():
    root = Path(__file__).parents[1] / "examples/images/carton"
    views = [
        rv.Frame.capture(
            root / f"{i}.png", intrinsics=(740, 740, 239.5, 239.5), mask=root / f"{i}-mask.png"
        )
        for i in range(3)
    ]
    recognizer = rv.Recognizer(
        device=os.environ.get("ROBOVISION_DEVICE", "cpu"),
        model_dir=os.environ["RV_CLIP_DIR"],
        object_labels=["cardboard carton", "electric guitar", "elephant", "piano"],
    )
    result = rv.recognize_views(views, recognizer)
    assert result["vocabulary_size"] == 4 and result["candidates"][0]["label"] == "cardboard carton"
    assert result["model"] == "openai/clip-vit-base-patch32"
    assert [v["input"] for v in result["views"]] == [0, 1, 2]


def test_outside_choices_can_only_veto(monkeypatch):
    from robovision.labels import consensus

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from evaluate_labels import measure

    labels = {"hammer", "wrench", "drill"}
    assert "keyboard" not in rv.sweep_labels(["computer keyboard", "bottle"])
    ranks = [
        [
            rv.Prediction(k, None, v)
            for k, v in zip(
                ["other", "drill", "hammer", "wrench"], [0.31, 0.305, 0.262, 0.19], strict=True
            )
        ]
        for _ in range(4)
    ]
    result = consensus(ranks, [3, 5, 7, 9], labels=labels)
    assert result["decision"] == "outside_vocabulary" and result["label"] is None
    assert result["alternative"] == {"label": "other", "count": 1, "cosine": 0.31}
    assert result["vocabulary_size"] == 3
    assert {c["label"] for c in result["candidates"]} == labels
    assert all(v["label"] == "drill" for v in result["views"])
    measured = measure(ranks, [3, 5, 7, 9], "drill", allowed=labels)
    assert measured["top1"] and not measured["accepted"] and not measured["false_when_missing"]
    short = [r[1:] for r in ranks]
    assert measure(short, [3, 5, 7, 9], "drill")["false_when_missing"]
    assert consensus(short, [3, 5, 7, 9])["label"] == "drill"

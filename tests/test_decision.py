import numpy as np
import pytest
import roboassets as ra

import robovision as rv


def test_category_proposals(tmp_path, monkeypatch):
    frame = np.zeros((40, 40, 3), np.uint8)

    def detect(*args, **kwargs):
        return [
            rv.Instance(name, score, np.ones(frame.shape[:2], bool))
            for name, score in [("microwave", 0.97), ("scissors", 0.71), ("cat", 0.999)]
        ]

    monkeypatch.setattr(rv.Segmenter, "__call__", detect)
    out = tmp_path / "objects"
    rows = rv.Segmenter("components").save(frame, out, propose=True)
    assert ra.import_asset(out / rows[0]["proposal"]).name == "microwave"
    assert rows[0]["control_source"] == "template"
    report = rows[0]["controls"]
    assert report["behavior"] == "microwave"
    assert report["joints"][0]["kind"] == "hinge"
    assert any(site["site"] == "handle" for site in report["sites"])
    assert any(site["actions"] == ["press"] for site in report["sites"])
    assert "proposal" not in rows[1] and "proposal" not in rows[2]
    assert rows[2]["decision"]["reason"] == "unsupported_class"
    assert len(list(out.glob("*.ggg"))) == 1


def test_guard(tmp_path):
    first = rv.Match("microwave", 0.95, 0, 0)
    assert rv.assess([first]).reference is None
    assert rv.assess([first, rv.Match("mug", 0.94, 0, 0)]).reason == "ambiguous"
    assert rv.assess([first, rv.Match("mug", 0.2, 0, 0)]).reference == "microwave"
    image = np.zeros((100, 100, 4), np.uint8)
    image[10:80, 20:65, 3] = 255
    with pytest.raises(ValueError, match="insufficient_alternatives"):
        rv.fit(image, candidates=["mug"])
    assert rv.fit(image, candidates=["mug"], accept_best=True).asset.name == "mug"

import json

import numpy as np
import pytest
from PIL import Image

import robovision as rv
from robovision.__main__ import main


def test_separate_objects(tmp_path):
    scene = np.full((80, 120, 3), 255, np.uint8)
    scene[12:51, 21:60] = [0, 10, 50]
    scene[18:44, 70:96] = [150, 40, 10]
    source = tmp_path / "scene.png"
    output = tmp_path / "objects"
    Image.fromarray(scene).save(source)
    main(["segment", str(source), "--backend", "components", "-o", str(output)])
    rows = json.loads((output / "instances.json").read_text())
    assert [r["xyxy"] for r in rows] == [[21, 12, 60, 51], [70, 18, 96, 44]]
    for row in rows:
        mask = output / row["mask"]
        picked = rv.isolate(scene, mask)
        assert np.array_equal(picked.rgb, rv.isolate(output / row["cutout"]).rgb)
    with pytest.raises(FileExistsError):
        rv.Segmenter("components").save(source, output)


def test_no_objects():
    model = rv.Segmenter("components")
    assert model(np.zeros((60, 60, 3), np.uint8)) == []
    with pytest.raises(ValueError):
        model(np.zeros((60, 60, 3), np.uint8), threshold=1.5)

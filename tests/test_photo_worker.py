"""Still capture uses independent fits and one frame, without recording a world."""

from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from robovision import Camera, Instance, Node, Scene
from robovision.camera_worker import preview
from robovision.capture import _proxy
from robovision.photo_worker import PhotoWorker, _quality


def example():
    mask = np.zeros((200, 300), bool)
    mask[60:180, 94:206] = True
    items = [Instance("cabinet", 0.9, mask)]
    camera = Camera((200, 200, 150, 80), (0, -1, 0), 0.9)
    data = _proxy((1, 0.4, 1.1), (90, 100, 110), True)

    def scene(x):
        node = Node.aligned(
            "object_000",
            "cabinet",
            data,
            (x, 2, 0),
            role="support",
            evidence={"mask_xyxy": items[0].box, "score": 0.9},
        )
        return Scene(camera, (node,))

    return items, scene


def test_photo_compares_projected_parts_and_reuses_detections(monkeypatch):
    pytest.importorskip("cv2")
    items, scene = example()
    assert _quality(scene(0), items) > _quality(scene(0.8), items)
    calls = []

    def detect(frame):
        calls.append("detect")
        return items, []

    def capture(frame, *, instances, kitchen, predictor, matcher):
        calls.append(predictor)
        assert kitchen and instances is items
        if predictor == "bad":
            raise ValueError("missing floor plane")
        return scene(predictor)

    monkeypatch.setattr("robovision.photo_worker.capture", capture)
    worker = PhotoWorker.__new__(PhotoWorker)
    worker.worker = SimpleNamespace(
        detect=detect,
        matcher=None,
        detector=SimpleNamespace(backend="grounded"),
        floor_finish=lambda *args: None,
    )
    worker.notice = lambda text: None
    worker.depths = {"Large": 0.8, "Base": "bad", "Small": 0}
    _, winner, _ = worker.reconstruct(None)
    assert calls == ["detect", 0.8, "bad", 0]
    assert winner.evidence["photo"] == {"depth": "Small", "fits": 2, "hybrid": False, "clip": False}


def test_photo_accepts_higher_resolution_and_returns_anchors(tmp_path, monkeypatch):
    pytest.importorskip("trimesh")
    monkeypatch.chdir(tmp_path)
    image = BytesIO()
    Image.linear_gradient("L").resize((1600, 900)).save(image, "JPEG")
    items, scene = example()

    def reconstruct(frame):
        assert frame.size == (1600, 900)
        s = scene(0)
        s.evidence["photo"] = {"depth": "Large", "fits": 1}
        mask = np.zeros((900, 1600), bool)
        mask[200:600, 700:900] = True
        return [Instance("cabinet", 0.9, mask)], s, 0

    worker = SimpleNamespace(reconstruct=reconstruct)
    assert preview(worker, image.getvalue())["status"] == 400
    stages = []
    result = preview(worker, image.getvalue(), emit=stages.append, photo=True)
    assert stages[0]["stage"] == "coarse" and result["stage"] == "refined"
    assert result["photo"]["depth"] == "Large" and result["sequence"] == 1
    assert result["objects"][0]["parent"] == "ground"
    assert not list(tmp_path.iterdir())

import json
from hashlib import sha256

import numpy as np
import pytest
import roboassets as ra
from PIL import Image

import robovision as rv
from robovision import catalog
from robovision.__main__ import main


def cutout(color):
    image = Image.new("RGBA", (32, 52))
    image.paste(color, (6, 4, 26, 48))
    return image


@pytest.fixture
def index(tmp_path):
    names = ["mustard_squeeze_bottle", "ketchup_squeeze_bottle"]
    meta = [
        {
            "name": n,
            "family": "bottles",
            "motion": "free",
            "size_m": np.ptp(ra.load(n).bounds, axis=0).tolist(),
            "terms": n.split("_"),
            "interaction": ["grasp"],
            "fidelity": "L0",
            "design": "bottles/" + n,
        }
        for n in names
    ]
    rows = [catalog.features(rv.isolate(cutout(c))) for c in ("yellow", "white", "red", "blue")]
    masks, contrast, colors = map(np.stack, zip(*rows, strict=True))
    path = tmp_path / "local.npz"
    np.savez(
        path,
        schema=catalog.SCHEMA,
        names=names,
        metadata=json.dumps(meta),
        views=[[0, 9], [37, 24]],
        masks=masks,
        contrast=contrast,
        colors=colors,
    )
    return path


def test_color_filters_and_fit(index):
    matcher = rv.Matcher(index=index)
    mustard, ketchup = matcher.names
    assert matcher.candidates("mustard bottle", family="bottles", motion="free") == (mustard,)
    pair = matcher.rank_views([cutout("red"), cutout("blue")])[0]
    assert pair.name == ketchup and [v.azimuth for v in pair.views] == [0, 37]
    subjects = [rv.isolate(cutout(c)) for c in ("yellow", "red")]
    assert [hits[0].name for hits in matcher.rank_batch(subjects)] == [mustard, ketchup]
    with pytest.raises(ValueError, match="No references"):
        matcher.rank(cutout("yellow"), motion="fixed")
    fitted = rv.fit(
        cutout("yellow"), matcher=matcher, reference=mustard, height=0.2, color="sample"
    )
    assert fitted.parameters["design"] == mustard
    assert fitted.asset.name == mustard
    assert np.ptp(fitted.asset.bounds, axis=0)[2] == pytest.approx(0.2)
    assert rv.fit(cutout("red"), matcher=matcher, accept_best=True).asset == ra.load(ketchup)


def test_metric_ranking_and_errors(index):
    matcher = rv.Matcher(index=index)
    size = matcher.metadata[matcher.names[0]]["size_m"]
    photo = cutout("yellow")
    assert matcher.rank(photo, size_m=size[::-1])[0] == matcher.rank(photo)[0]
    assert matcher.rank(photo, size_m=np.array(size) * 2)[0].score < matcher.rank(photo)[0].score
    for bad in ([1, 2], [1, 0, 1], [1, 1, float("nan")]):
        with pytest.raises(ValueError, match="three positive"):
            matcher.rank(photo, size_m=bad)
    with pytest.raises(ValueError, match="catalog index"):
        rv.Matcher().rank(photo, size_m=size)
    with pytest.raises(ValueError, match="clip-dir"):
        rv.Matcher(index=index, clip_dir=index.parent)
    with pytest.raises(ValueError, match="shape"):
        rv.Matcher("mobilenet", index=index)
    np.savez(index, schema="old")
    with pytest.raises(ValueError, match="Unsupported"):
        rv.Matcher(index=index)


def test_recording_cli_and_integrity(index, tmp_path, capsys):
    rgb = tmp_path / "frame.png"
    cutout("yellow").convert("RGB").save(rgb)
    mask = tmp_path / "mask.png"
    cutout("yellow").getchannel("A").save(mask)
    frames = [
        {"frame": i, "time_s": i / 12, "rgb": rgb.name, "objects": {"item": {"mask": mask.name}}}
        for i in range(10)
    ]
    recording = {
        "schema": "robovision/recording/1",
        "kind": "action",
        "frames": frames,
        "entities": {"item": {"label": "ketchup"}},
        "sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in (rgb, mask)},
    }
    (tmp_path / "recording.json").write_text(json.dumps(recording))
    main(["rank", str(tmp_path), "--track", "item", "--index", str(index)])
    first = json.loads(capsys.readouterr().out)[0]
    assert first["design"] == "bottles/mustard_squeeze_bottle"
    assert len(first["views"]) == 8
    matcher = rv.Matcher(index=index)
    with pytest.raises(ValueError, match="No observations"):
        matcher.rank_track(tmp_path, "missing")
    mask.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        matcher.rank_track(tmp_path, "item")


def test_cli_filters_and_clip_fusion(index, tmp_path, capsys, monkeypatch):
    from robovision import recognition

    source = tmp_path / "object.png"
    cutout("red").save(source)
    main(["rank", str(source), "--index", str(index), "--family", "bottles", "--motion", "free"])
    assert json.loads(capsys.readouterr().out)[0]["name"] == "ketchup_squeeze_bottle"

    # Make the label evidence favor mustard independent of RGB. View choice
    # should still come from the visual descriptors.
    class Vectors:
        def cpu(self):
            return self

        def numpy(self):
            return np.array([[1, 0]], dtype=np.float32)

    class Encoder:
        def __init__(self, **kwargs):
            pass

        def encode_images(self, subjects):
            return Vectors()

    monkeypatch.setattr(recognition, "ClipEncoder", Encoder)
    with np.load(index) as data:
        fields = dict(data)
    np.savez(index, **fields, clip_text=np.eye(2))
    matcher = rv.Matcher(index=index, clip_dir=tmp_path)
    assert matcher.rank(source)[0].name == "mustard_squeeze_bottle"
    assert matcher.rank(cutout("white"))[0].azimuth == 37


def test_filtered_search_keeps_original_ids_sizes_and_views(index):
    matcher = rv.Matcher(index=index)
    _, ketchup = matcher.names
    size = matcher.metadata[ketchup]["size_m"]
    views = [cutout("blue"), cutout("yellow")]
    expected = next(m for m in matcher.rank_views(views, size_m=size) if m.name == ketchup)
    [match] = matcher.rank_views(views, size_m=size, candidates=[ketchup])
    assert match.name == ketchup
    assert match.score == pytest.approx(expected.score)
    assert [(v.name, v.azimuth) for v in match.views] == [
        (v.name, v.azimuth) for v in expected.views
    ]

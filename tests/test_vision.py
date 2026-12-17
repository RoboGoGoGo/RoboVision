import json
import os
from pathlib import Path

import numpy as np
import pytest
import roboassets as ra
from PIL import Image

import robovision as rv
from robovision.__main__ import main

IMAGES = Path(__file__).parents[1] / "examples" / "images"
FAN = IMAGES / "fan.png"
VASE = IMAGES / "vase.png"


@pytest.fixture(scope="module")
def matcher():
    return rv.Matcher()


def test_index_matches_public_catalog(matcher):
    assert set(matcher.names) == set(ra.REFERENCES)
    assert len(matcher.views) == 8
    for name, meta in matcher.metadata.items():
        asset = ra.ggg.loads(ra.ggg.recipe(reference=name))
        assert asset.fidelity == meta["fidelity"]
        assert name == meta["name"]
        assert asset == ra.reference(name)
        recipe = ra.ggg.recipe(reference=name, scale=1.05, color="#ab1a5a")
        scaled = ra.ggg.loads(recipe)
        np.testing.assert_allclose(
            np.ptp(scaled.bounds, axis=0), 1.05 * np.ptp(asset.bounds, axis=0)
        )


def test_batch_and_filters(matcher):
    assert matcher.candidates("cool air", interaction="turn", effect="airflow", fidelity="L2")
    hits = matcher.rank(FAN)
    assert hits[0].name == "cooling_fan"
    assert len({x.name for x in hits}) == 5
    assert all(a.score >= b.score for a, b in zip(hits, hits[1:], strict=False))
    assert [hits[0].azimuth, hits[0].elevation] in matcher.views
    assert matcher.rank(FAN, candidates=["mug"])[0].name == "mug"
    batch = matcher.rank_batch([rv.isolate(FAN), rv.isolate(IMAGES / "microwave.png")])
    assert [row[0].name for row in batch] == ["cooling_fan", "microwave"]
    assert not matcher.rank_batch([])
    with pytest.raises(ValueError, match="No references"):
        matcher.rank(FAN, interaction="nonexistent")
    with pytest.raises(ValueError, match="excluded"):
        rv.fit(FAN, matcher=matcher, reference="mug", effect="airflow")
    with pytest.raises(ValueError, match="Unknown"):
        matcher.rank(FAN, candidates=["unknown"])


def test_mask_and_crop_invariance(matcher):
    with Image.open(FAN) as im:
        canvas = Image.new("RGBA", (500, 320))
        canvas.paste(im, (65, 12))
    alpha = np.asarray(canvas)[:, :, 3] > 127
    colorful = np.random.default_rng(10).integers(0, 256, (*alpha.shape, 3), dtype=np.uint8)
    colorful[alpha] = np.asarray(canvas)[alpha, :3]
    with pytest.raises(ValueError, match="mask"):
        rv.isolate(colorful)
    for mask in (alpha, alpha.astype(np.uint8), Image.fromarray(alpha)):
        assert matcher.rank(colorful, mask=mask)[0] == matcher.rank(FAN)[0]
    with pytest.raises(ValueError, match="dimensions"):
        rv.isolate(FAN, alpha)
    assert rv.isolate(FAN).method == "alpha"
    assert rv.isolate(VASE).method == "border"


@pytest.mark.parametrize("bg", [0, 255])
def test_blank_image(bg):
    with pytest.raises(ValueError, match="foreground"):
        rv.isolate(np.full((45, 45, 3), bg, np.uint8))


def test_recipe(matcher, tmp_path):
    result = rv.fit(FAN, matcher=matcher, height=0.4, color="#324252")
    assert result.method == "retrieved"
    assert result.parameters["color"] == "#324252"
    assert len(result.ggg) < 128
    path = tmp_path / "fan.ggg"
    result.save(path)
    model = ra.import_asset(path)
    assert model == result.asset
    assert np.ptp(model.bounds, axis=0)[2] == pytest.approx(0.4)
    assert model.fidelity == "L2" and "press" in model.affordances()
    manual = rv.fit(FAN, matcher=matcher, reference="microwave", limit=1, color="sample")
    assert manual.method == "manual"
    assert manual.asset.name == "microwave"
    assert manual.parameters["color"] == rv.isolate(FAN).color
    with pytest.raises(ValueError, match="height"):
        rv.fit(FAN, matcher=matcher, height=np.nan)
    with pytest.raises(ValueError, match="color"):
        rv.fit(FAN, matcher=matcher, color="wrong")


def test_device_after_reload(matcher, tmp_path):
    pytest.importorskip("robophysics")
    path = tmp_path / "desk.ggg"
    rv.fit(FAN, matcher=matcher, height=0.4).save(path)
    fan = ra.Device(ra.import_asset(path))
    fan.press("power")
    fan.turn(3, steps=200)
    assert fan.step(steps=120)["air.flow"] > 0


def test_solid_and_open_profiles():
    closed = rv.revolve(VASE, height=0.2, mass=0.42)
    assert closed.parameters["color"] == "#2d9492"
    assert closed.asset.radial is None and closed.asset.movable
    assert len(closed.asset.parts[1].profile) > 30
    vase = rv.revolve(VASE, height=0.2, mass=0.42, wall=0.004).asset
    assert vase.radial.capacity > 0
    assert vase.parts[0].mass == pytest.approx(0.42)
    np.testing.assert_allclose(np.ptp(vase.bounds, axis=0), [0.2 * 166 / 228, 0.2 * 166 / 228, 0.2])
    assert vase.radial.sections[0][0] == 0.004


def test_drop_through_open_neck():
    pytest.importorskip("robophysics")
    vase = rv.revolve(VASE, height=0.2, mass=0.42, wall=0.004).asset
    ball = ra.Part("ball", (0, 0, 0.014), (0.014,), ra.Finish((100, 42, 23)), "body", 0.02)
    world = ra.make_world(
        [
            ra.Place("vase", vase, (0, 0, 0.04)),
            ra.Place("bead", ra.Asset("bead", (ball,)), (0, 0, 0.28)),
        ]
    )
    key = world.key("bead.body", "position")
    assert world.observe()[key][2] > 0.2
    # Centre of the 14 mm radius bead settles on the 4 mm floor inside.
    np.testing.assert_allclose(world.step(steps=120)[key], (0, 0, 0.018), atol=1e-4)


def test_invalid_profile():
    for kwargs in [{"mass": 0}, {"height": -1}, {"wall": 0.1}, {"wall": np.inf}]:
        with pytest.raises(ValueError):
            rv.revolve(VASE, **{"height": 0.2, "mass": 0.42, **kwargs})
    with pytest.raises(ValueError, match="silhouette"):
        rv.revolve(FAN, height=0.2, mass=0.42)


def test_cli(tmp_path, capsys):
    output = tmp_path / "item.ggg"
    main(["rank", str(FAN), "--limit", "1"])
    assert json.loads(capsys.readouterr().out)[0]["name"] == "cooling_fan"
    with pytest.raises(SystemExit):
        main(["fit", str(FAN), "-o", str(output)])
    assert not output.exists()
    main(["fit", str(FAN), "--accept-best", "-o", str(output)])
    assert ra.import_asset(output).name == "cooling_fan"
    main(
        [
            "revolve",
            str(VASE),
            "--height",
            ".2",
            "--mass",
            ".42",
            "--wall",
            ".004",
            "-o",
            str(output),
        ]
    )
    assert ra.import_asset(output).radial.capacity > 0


@pytest.mark.skipif("ROBOVISION_DEVICE" not in os.environ, reason="Opt in to the weights download")
def test_pretrained():
    matcher = rv.Matcher("mobilenet", device=os.environ["ROBOVISION_DEVICE"])
    images = [rv.isolate(IMAGES / f"{name}.png") for name in ("fan", "microwave", "shirt", "flan")]
    assert [hits[0].name for hits in matcher.rank_batch(images)] == [
        "cooling_fan",
        "microwave",
        "striped_tee",
        "custard_flan",
    ]


def test_multi_view(matcher, tmp_path, capsys):
    side = IMAGES / "fan-side.png"
    with pytest.raises(ValueError, match="at least one"):
        matcher.rank_views([])
    assert matcher.rank_views([FAN]) == matcher.rank(FAN)
    pair = matcher.rank_views([FAN, rv.isolate(side)], limit=1)[0]
    assert pair.name == "cooling_fan"
    assert len(pair.views) == 2
    assert pair.score == pytest.approx(sum(view.score for view in pair.views) / 2)
    assert pair.score == pytest.approx(matcher.rank_views([side, FAN])[0].score)
    for path, view in zip((FAN, side), pair.views, strict=True):
        assert view.score == pytest.approx(
            matcher.rank(path, candidates=pair.name)[0].score, abs=2e-6
        )
    assert matcher.rank(FAN, views=[side], candidates="mug")[0].name == "mug"
    dest = tmp_path / "fan.ggg"
    main(["fit", str(FAN), "--view", str(side), "--accept-best", "-o", str(dest)])
    assert ra.import_asset(dest).name == pair.name
    assert len(json.loads(capsys.readouterr().out)["matches"][0]["views"]) == 2
    with pytest.raises(SystemExit):
        main(["rank", str(FAN), "--view-mask", str(side)])

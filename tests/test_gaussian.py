"""Photo and command contract, without the optional research checkpoint."""

import math
from pathlib import Path

import pytest
from PIL import Image

from robovision.__main__ import main
from robovision.gaussian import load_photo, reconstruct


def test_upright_camera_and_focal_override(tmp_path):
    path = tmp_path / "upload"
    exif = Image.Exif()
    exif[274] = 6
    exif[41989] = 48
    Image.new("L", (100, 60), 120).save(path, format="JPEG", exif=exif)
    image, focal = load_photo(path)
    assert image.shape == (100, 60, 3)
    assert focal == pytest.approx(math.hypot(100, 60) * 48 / math.hypot(36, 24))
    assert load_photo(path, 75)[1] == 75
    for value in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError, match="focal"):
            load_photo(path, value)


def test_invalid_photo_and_no_overwrite(tmp_path):
    path = tmp_path / "photo.png"
    output = tmp_path / "scene.ply"
    Image.new("RGB", (256, 32)).save(path)
    with pytest.raises(ValueError, match="panorama"):
        load_photo(path)
    Image.new("RGB", (256, 192)).save(path)
    with pytest.raises(ValueError, match="checkpoint"):
        reconstruct(path, output, checkpoint=tmp_path / "missing.pt")
    assert not output.exists()
    output.write_bytes(b"existing scene")
    with pytest.raises(ValueError, match="new .ply"):
        reconstruct(path, output)
    assert output.read_bytes() == b"existing scene"


def test_command(monkeypatch):
    from robovision import gaussian

    seen = {}
    monkeypatch.setattr(gaussian, "reconstruct", lambda **kwargs: seen.update(kwargs))
    main(["gaussian", "attic.jpg", "--focal-px", "202", "-o", "scene.ply"])
    assert seen == {
        "source": Path("attic.jpg"),
        "focal_px": 202,
        "device": "auto",
        "output": Path("scene.ply"),
    }

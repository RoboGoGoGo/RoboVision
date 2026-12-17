"""Exercise a recovered hinge in RoboPhysics using generated masks and a metric trace."""

import argparse
import json
from pathlib import Path

import numpy as np
import roboassets as ra
from PIL import Image

from robovision.motion import export_motion


def inputs(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, low, high, color in [
        ("fixed", 60, 90, [77, 101, 111]),
        ("moving", 48, 56, [228, 130, 38]),
    ]:
        views = []
        for projection in ("front", "right"):
            image = np.zeros((100, 100, 4), np.uint8)
            a, b = (10, 90) if projection == "front" else (low, high)
            image[10:90, a:b] = [*color, 255]
            filename = f"{name}_{projection}.png"
            Image.fromarray(image).save(folder / filename)
            views.append({"image": filename, "projection": projection})
        doc = {"size_m": [0.5] * 3, "resolution": 50, "mass_kg": 0.5, "views": views}
        (folder / f"{name}.json").write_text(json.dumps(doc, indent=2))
    # A point 36 cm from a vertical axis moves through a clockwise arc.
    q = np.linspace(0, 1.35, 16)
    trace = np.column_stack(
        [0.05 + 0.36 * np.cos(q), 0.24 - 0.36 * np.sin(q), np.full_like(q, 0.25)]
    )
    doc = {"trace_m": trace.tolist(), "fixed": "fixed.json", "moving": "moving.json"}
    (folder / "stroke.json").write_text(json.dumps(doc, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    path = parser.parse_args().directory
    inputs(path)
    out = path / "result"
    print(export_motion(path / "stroke.json", out))
    asset = ra.import_asset(out / "mechanism.ggg")
    world = ra.make_world([ra.Place("fixture", asset)])
    key = world.key("fixture.motion", "q")
    effort = world.key("fixture.motion", "effort")
    opened = world.step({effort: 2.0}, steps=240)[key]
    closed = world.step({effort: -2.0}, steps=240)[key]
    print(f"Opened to {opened:.4f} rad and closed to {closed:.4f} rad")
    assert np.allclose([opened, closed], [1.35, 0])


if __name__ == "__main__":
    main()

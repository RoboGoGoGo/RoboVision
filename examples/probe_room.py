"""Compare passive, pushed and dropped objects in a reloaded room-split scene."""

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import roboassets as ra

from robovision import Scene


def trial(places, target=None, *, drop=False):
    # Always measure against the undisturbed pose, including the landing error.
    world = ra.make_world(places)
    keys = {p.name: world.key(p.name + ".body", "position") for p in places}
    initial = world.observe()
    forces = np.zeros_like(initial["forces"])
    if target is not None:
        p = places[target]
        if drop:
            lifted = replace(p, center=tuple(np.asarray(p.center) + [0, 0, 0.10]))
            world = ra.make_world((*places[:target], lifted, *places[target + 1 :]))
        else:
            if keys[p.name] != f"body.{target}.position":
                raise ValueError("Unexpected body order")
            forces[target, 0] = 10 * sum(part.mass for part in p.asset.parts)
    peak = dict.fromkeys(keys, 0.0)
    for _ in range(100):
        # Force controls persist, so explicitly release after 50 ms.
        state = world.step({"forces": forces}, steps=10)
        forces.fill(0)
        delta = {name: state[key] - initial[key] for name, key in keys.items()}
        for name, shift in delta.items():
            peak[name] = max(peak[name], float(np.linalg.norm(shift)))
    return {
        "seconds": world.time,
        "peak_sampled_offset_m": peak,
        "final_offset_m": {name: shift.tolist() for name, shift in delta.items()},
    }


def probe(path):
    manifest = json.loads((path / "layers.json").read_bytes())
    for filename, digest in [
        ("scene.json", manifest["scene"]),
        ("room.glb", manifest["background"]),
        ("layers.glb", manifest["layers"]["asset"]),
    ]:
        if sha256((path / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed {filename}")
    scene = Scene.load(path)
    places = scene.places
    if set(manifest["objects"]) != {p.name for p in places} or not all(
        p.asset.movable and not p.asset.joints for p in places
    ):
        raise ValueError("Expected the selected rigid bodies")
    return {
        "scene": manifest["scene"],
        "passive": trial(places),
        "push": {p.name: trial(places, i) for i, p in enumerate(places)},
        "drop": {p.name: trial(places, i, drop=True) for i, p in enumerate(places)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    print(json.dumps(probe(parser.parse_args().scene), indent=2, allow_nan=False))

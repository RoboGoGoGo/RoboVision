"""One bounded tabletop survey per Studio subprocess. Input is marks only."""

import json
import sys

from . import solve
from ._gltf import scene


def fit(data):
    if isinstance(data, dict) and set(data) == {"views", "obs"}:
        from .video import triangulate

        if not isinstance(data["views"], list) or not 3 <= len(data["views"]) <= 32:
            raise ValueError("Expected 3–32 video cameras")
        return triangulate(data["views"], data["obs"])
    if not isinstance(data, dict) or set(data) - {
        "image_size",
        "reference",
        "focal_guess",
        "points",
    }:
        raise ValueError("Studio accepts rectangle surveys only")
    frames = data["reference"]["obs"]
    if not isinstance(frames, dict) or not 2 <= len(frames) <= 12:
        raise ValueError("Use 2–12 views")
    points = data["points"]
    if not isinstance(points, dict) or len(points) > 32:
        raise ValueError("Use at most 32 landmarks")
    for name, p in points.items():
        if len(name) > 60 or set(p) != {"obs"} or not p["obs"].keys() <= frames.keys():
            raise ValueError("Check landmark names and frame IDs")
    result = solve(data)
    return {"report": result, "gltf": scene(result) if "calibration" in result else None}


if __name__ == "__main__":
    try:
        response = fit(json.load(sys.stdin))
    except (
        TypeError,
        KeyError,
        AttributeError,
        ValueError,
        RecursionError,
        ArithmeticError,
    ) as exc:
        response = {"error": str(exc)}
    print(json.dumps(response, allow_nan=False))

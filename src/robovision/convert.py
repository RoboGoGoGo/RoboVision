"""Bind a design or fit a new axisymmetric rigid body in SI units."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import roboassets as ra

from .catalog import catalog_model
from .decision import assess
from .depth import DepthFrame, Measurement
from .image import isolate
from .search import Match, Matcher


def _positive(x, label):
    if x is None or not math.isfinite(x) or x <= 0:
        raise ValueError(f"Provide a positive finite {label}")
    return float(x)


def _paint(subject, color):
    if color == "sample":
        return subject.color
    if color is not None and not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise ValueError("Use #RRGGBB or sample for color")
    return color


@dataclass(frozen=True)
class Conversion:
    ggg: bytes
    method: str
    foreground: str
    matches: tuple[Match, ...]
    parameters: dict
    measurement: Measurement | None = None

    @property
    def asset(self):
        return ra.ggg.loads(self.ggg)

    def save(self, path):
        path = Path(path)
        if path.suffix.lower() != ".ggg":
            raise ValueError("Choose a .ggg output path")
        path.write_bytes(self.ggg)


def fit(
    image,
    *,
    mask=None,
    matcher=None,
    reference=None,
    height=None,
    depth: DepthFrame | None = None,
    color=None,
    views=(),
    limit=5,
    accept_best=False,
    size_m=None,
    **filters,
):
    """Fit a guarded match or an explicitly chosen reference. Height is world Z."""
    subject = isolate(image, mask)
    if height is not None and depth is not None:
        raise ValueError("Choose a supplied height or calibrated depth")
    measurement = depth.measure(subject) if depth is not None else None
    if measurement is not None:
        if measurement.underresolved:
            raise ValueError(
                "Insufficient vertical resolution for scaling. Supply a measured height or use a closer view"
            )
        height = measurement.height_m
    matcher = matcher or Matcher()
    if reference is not None:
        allowed = matcher.candidates(**filters)
        if reference not in allowed:
            raise ValueError("Reference is unknown or excluded by the filters")
        filters = {"candidates": allowed}
    if limit < 1:
        raise ValueError("limit must be positive")
    if size_m is not None:
        filters["size_m"] = size_m
    hits = matcher.rank_views([subject, *views], limit=max(limit, 2), **filters)
    if reference is None and not accept_best:
        decision = assess(hits)
        if decision.reference is None:
            raise ValueError(
                f"Uncertain match ({decision.reason}). Review candidates or supply a reference"
            )
    hits = hits[:limit]
    name = hits[0].name if reference is None else reference
    source = "reference" if name in ra.REFERENCES else "design"
    parameters = {source: name}
    if height is not None:
        native = np.ptp(catalog_model(name).bounds, axis=0)[2]
        parameters["scale"] = _positive(height, "height in metres") / float(native)
    paint = _paint(subject, color)
    if paint is not None:
        parameters["color"] = paint
    data = ra.ggg.recipe(**parameters)
    return Conversion(
        data,
        "manual" if reference is not None else "retrieved",
        subject.method,
        tuple(hits),
        parameters,
        measurement,
    )


def revolve(image, *, height, mass, wall=None, mask=None, color="sample", name="turned_object"):
    """Fit an upright solid or an open vessel. Wall specifies both base and radial thickness."""
    height = _positive(height, "height in metres")
    mass = _positive(mass, "mass in kilograms")
    subject = isolate(image, mask)
    fg = subject.mask[::-1]
    h, w = fg.shape
    if min(h, w) < 12 or not fg.any(axis=1).all():
        raise ValueError("Need a continuous upright side silhouette at least 12 pixels across")
    left = fg.argmax(axis=1)
    right = w - fg[:, ::-1].argmax(axis=1)
    widths = right - left
    if np.percentile(abs(left + right - w), 95) > 0.12 * w or fg.sum() < 0.95 * widths.sum():
        raise ValueError("Need a symmetric, upright silhouette without holes or handles")
    radii = widths * (height / (2 * h))
    paint = _paint(subject, color) or subject.color
    finish = ra.Finish(tuple(bytes.fromhex(paint[1:])))
    radial = None
    if wall is not None:
        wall = _positive(wall, "wall thickness in metres")
        if wall >= min(height, radii.min()):
            raise ValueError("Wall must leave a positive cavity")
        levels = np.r_[0, np.linspace(wall, height, 12)]
    else:
        levels = np.linspace(0, height, min(48, h))
    # Pixels describe bands, so sample at their centres with constant end caps.
    profile = np.interp(levels, (np.arange(h) + 0.5) * height / h, radii)
    outer = [(float(r), float(z)) for r, z in zip(profile, levels, strict=True)]
    if wall is None:
        inside = [(0, height)]
    else:
        sections = tuple((z, r, r - wall) for r, z in outer[1:])
        radial = ra.Radial(outer[0][0], sections, 16)
        inside = [(inner, z) for z, _, inner in reversed(sections)] + [(0, wall)]
    shell = ra.Part.revolved("shell", [(0, 0), *outer, *inside], finish, "body")
    proxy = ra.Part(
        "envelope",
        (0, 0, height / 2),
        (float(profile.max()), height),
        finish,
        "body",
        mass,
        visible=False,
    )
    model = ra.Asset(name, (proxy, shell), radial=radial)
    return Conversion(
        ra.ggg.dumps(model, inline=True),
        "revolved",
        subject.method,
        (),
        {"height": height, "mass": mass, "wall": wall, "color": paint},
    )

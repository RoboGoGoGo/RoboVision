"""Fit the native radial contact model to the outside of closed products."""

from dataclasses import replace

import numpy as np
import roboassets as ra

from .bottle import _rings

# Multi-level GGG walls are annular. Leave a 0.1 mm diameter axial recess
# above the solid base. It is included in the mass integral and diagnostics.
AXIS_RADIUS = 0.00005


def fit_contact(asset):
    """Follow the actual shoulder, neck and cap with up to 16 polygonal bands."""
    if not asset.radial or not any(p.profile for p in asset.parts):
        return asset
    proxy = next(p for p in asset.parts if p.collision)
    radius, height = proxy.size
    levels, outer, _ = _rings(asset, count=256)
    z = (levels + 0.5) * height
    z[0], z[-1] = 0, height
    r = np.minimum(outer * height, radius)
    if r.min() <= AXIS_RADIUS:
        raise ValueError("A sealed contact profile requires a continuous exterior")
    # Preserve the largest diameter. Split at the biggest remaining radial
    # error, ignoring the tiny ridges produced by labels and grip rings.
    knots = sorted({0, int(r.argmax()), len(r) - 1})
    while len(knots) < 17:
        error = np.abs(r - np.interp(z, z[knots], r[knots]))
        index = int(error.argmax())
        if error[index] <= max(0.0007, radius * 0.018):
            break
        knots.append(index)
        knots.sort()
    if len(knots) <= 2:
        return asset
    sections = tuple((z[i], r[i], AXIS_RADIUS) for i in knots[1:])
    return replace(asset, radial=ra.Radial(float(r[0]), sections, sides=asset.radial.sides))


def moments(spec):
    """Uniform-density volume and axial center of the exact polygonal frusta."""
    area = spec.sides * np.sin(2 * np.pi / spec.sides) / 2
    volume = moment = 0.0
    bottom, outer, inner = 0.0, spec.foot, 0.0
    for top, r, bore in spec.sections:
        h = top - bottom
        # The entire first band is a solid base. The remaining bands
        # subtract their inner polygon, including on a tapered vessel.
        for sign, a, b in [(1, outer, r), (-1, inner, bore if bottom else 0)]:
            v = sign * area * h * (a * a + a * b + b * b) / 3
            moment += bottom * v + sign * area * h**2 * (a * a + 2 * a * b + 3 * b * b) / 12
            volume += v
        bottom, outer, inner = top, r, bore
    return float(volume), float(moment / volume)

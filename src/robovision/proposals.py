"""Explicit simulation assumptions and inspectable interaction proposals."""

from dataclasses import asdict

import numpy as np
import roboassets as ra

# Simulation priors for a homogeneous solid and a generic dry contact.
# These are deliberately overridable. A hollow shell needs its actual mass.
PRIORS = {
    "polymer": (1050.0, 0.4),
    "ceramic": (2300.0, 0.45),
    "steel": (7800.0, 0.3),
    "rubber": (1100.0, 0.8),
    "glass": (2500.0, 0.35),
    "wood": (620.0, 0.48),
    "fabric": (180.0, 0.65),
    "paperboard": (690.0, 0.52),
}


def physical(volume, finish, *, mass=None, density=None, friction=None):
    prior = PRIORS.get(finish)
    if density is None and prior:
        bulk = ra.Reading(prior[0], reference=f"{finish} density prior")
    elif density is not None:
        if not 0 < density < np.inf:
            raise ValueError("Use positive bulk density in kg/m³")
        bulk = ra.Reading(density, reference="supplied effective density")
    else:
        bulk = None
    if mass is None:
        if bulk is None:
            raise ValueError("Provide mass_kg, density_kg_m3 or a material preset")
        weight = ra.Reading(
            volume * bulk.value, reference="occupied volume times estimated density"
        )
    else:
        weight = ra.Reading(mass, reference="supplied mass")
    if friction is None:
        grip = ra.Reading(prior[1] if prior else 0.55, reference=f"{finish} contact prior")
    else:
        grip = ra.Reading(friction, reference="supplied contact coefficient")
    return weight, ra.Material(finish, grip, bulk)


def describe_controls(asset):
    """Report local coordinates in metres and observed or catalog travel."""
    parts = {p.name: p for p in asset.parts}
    sites = []
    for site in asset.sites:
        part = parts[site.part]
        sites.append(
            {
                "site": site.name,
                "part": part.name,
                "link": part.link,
                "actions": list(site.actions),
                "point_m": (part.center + part.half * site.offset).tolist(),
            }
        )
    joints = []
    for j in asset.joints:
        hinge = j.pivot is not None
        joints.append(
            {
                "name": j.name,
                "kind": "hinge" if hinge else "slide",
                "axis": j.axis,
                "pivot_m": j.pivot,
                "handle_m": j.handle,
                "travel": j.travel,
                "unit": "rad" if hinge else "m",
            }
        )
    return {
        "joints": joints,
        "sites": sites,
        "behavior": asset.behavior,
        "colliders": [
            {
                "part": p.name,
                "link": p.link,
                "mass_kg": p.mass,
                "friction": p.friction,
                "material": asdict(p.material) if p.material else None,
            }
            for p in asset.parts
            if p.collision and p.link != "fixed"
        ],
    }

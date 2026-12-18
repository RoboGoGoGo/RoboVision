"""Measure the native collider against the visible exterior of turned RoboAssets designs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import roboassets as ra
from roboassets.solids import body_frame

from robovision.bottle import FAMILIES, _rings
from robovision.round_contact import fit_contact
from robovision.twin_assets import catalog_asset, proxy_moments


def check(name):
    stock = ra.load(name)
    size = np.ptp(stock.bounds, axis=0)
    original = catalog_asset(name, size)
    model = ra.ggg.loads(ra.ggg.dumps(fit_contact(original), inline=True))
    _, solid = body_frame(model)
    volume, center = proxy_moments(model)
    np.testing.assert_allclose(center, solid.center, atol=1e-9)
    np.testing.assert_allclose(volume, solid.volume, rtol=1e-8)
    # Sample independently of the contact fitter, including directions
    # through both polygon vertices and the midpoints of the flats.
    z, radius, _ = _rings(stock, count=1001)
    z, radius = (z + 0.5) * size[2], radius * size[2]

    def errors(spec):
        levels, radii, _ = np.asarray([(0, spec.foot, 0), *spec.sections]).T
        border = np.interp(z, levels, radii)
        alpha = np.pi / spec.sides
        factors = np.cos(alpha) / np.cos(np.linspace(0, alpha, 17))
        mm = 1000 * abs(border[:, None] * factors - radius[:, None])
        return {"mean_mm": float(mm.mean()), "p95_mm": float(np.percentile(mm, 95))}

    return {
        "name": name,
        "components": len(solid.parts),
        "volume_ml": volume * 1e6,
        "axis_recess_ml": model.radial.capacity * 1e6,
        "cylinder": errors(original.radial),
        "fitted": errors(model.radial),
    }


def summarize(rows):
    changed = [r for r in rows if r["components"] > 1]
    return {
        "checked": len(rows),
        "profiled": len(changed),
        "improved_mean": sum(r["fitted"]["mean_mm"] < r["cylinder"]["mean_mm"] for r in changed),
        "max_recess_ml": max(r["axis_recess_ml"] for r in rows),
        "median_among_profiled": {
            kind: {
                stat: float(np.median([r[kind][stat] for r in changed]))
                for stat in ("mean_mm", "p95_mm")
            }
            for kind in ("cylinder", "fitted")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    names = [e.name for family in FAMILIES for e in ra.search(family=family, motion="free")]
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(check, names))
    summary = summarize(records)
    args.output.write_text(
        json.dumps({"summary": summary, "designs": records}, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, indent=2))

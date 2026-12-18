"""Build native rigid assets from verified design dimensions or disjoint solids."""

import re
from dataclasses import replace

import numpy as np
import roboassets as ra

from .materials import bulk_density
from .proposals import physical
from .round_contact import moments
from .twin_geometry import Shape, transform


def _mass(model):
    return next(p for p in model.parts if p.collision)


def recolor(asset, colors, bands, *, keep_metal):
    """Rebuild a printed band as a thin native panel within the existing bounds."""
    parts = []
    for p in asset.parts:
        if p.name in colors and not (keep_metal and p.finish.metal > 0.6):
            p = replace(p, finish=replace(p.finish, rgb=tuple(colors[p.name])))
        if not bands or p.name != bands["part"]:
            parts.append(p)
            continue
        cut = bands["fraction_from_bottom"]
        bottom = replace(p.finish, rgb=tuple(bands["bottom_srgb"]))
        top = replace(p.finish, rgb=tuple(bands["top_srgb"]))
        # Seat the colored strip flush with the printed face and keep
        # the backing part available as a target for user-supplied text.
        height = p.size[-1]
        thick = min(0.00006, min(p.size) * 0.01)
        center = np.array(p.center)
        center[2] += 0.5 * cut * height
        if len(p.size) == 3:
            w, d, h = p.size
            center[1] -= (d - thick) / 2
            p = replace(
                p, size=(w, d - thick, h), center=tuple(np.add(p.center, [0, thick / 2, 0]))
            )
            size = (w, thick, (1 - cut) * height)
        else:
            r, h = p.size
            p = replace(p, size=(r - thick, h))
            size = (r, (1 - cut) * height)
        parts.append(replace(p, finish=bottom))
        parts.append(ra.Part("color_band", tuple(center), size, top, p.link, collision=False))
    return replace(asset, parts=tuple(parts))


def proxy_moments(asset):
    """Integrate the actual polygon or union of box contacts at uniform density."""
    proxy = _mass(asset)
    if asset.radial:
        volume, center = moments(asset.radial)
        x, y, z = proxy.center
        return volume, (x, y, z - proxy.size[1] / 2 + center)
    if not asset.compound:
        return float(np.prod(proxy.size)), proxy.center
    parts = [p for p in asset.parts if p.visible]
    lo = np.array([p.center - p.half for p in parts])
    hi = np.array([p.center + p.half for p in parts])
    cuts = [np.unique(values) for values in np.vstack([lo, hi]).T]
    points = np.stack(
        np.meshgrid(*[0.5 * (c[1:] + c[:-1]) for c in cuts], indexing="ij"), axis=-1
    ).reshape(-1, 3)
    weights = np.prod(np.meshgrid(*[np.diff(c) for c in cuts], indexing="ij"), axis=0).ravel()
    inside = np.zeros(len(weights), dtype=bool)
    for a, b in zip(lo, hi, strict=True):
        inside |= ((points >= a) & (points <= b)).all(axis=1)
    return float(weights[inside].sum()), tuple(
        np.average(points[inside], axis=0, weights=weights[inside])
    )


def paint(model, text):
    if text is None:
        return model
    if not text.strip() or not text.isprintable() or len(text) > 80:
        raise ValueError("Use at most 80 printable characters for the optional marking")
    names = {p.name: p for p in model.parts if p.visible}
    target = next(
        (names[k] for k in ("label", "wrap", "front", "pack", "panel") if k in names), None
    )
    if target is None:
        raise ValueError("Use a marking only on a package with a printable panel")
    # Reserve space between physical can beads and avoid printing over
    # the placeholder strokes on the library's cardboard front panel.
    width, depth = 0.86, 0.52
    offset = 0
    if target.name == "panel":
        depth = 0.23
        offset = 0.18
    elif target.name == "front":
        model = replace(
            model, parts=tuple(p for p in model.parts if not p.name.startswith("mark_"))
        )
        depth = 0.45
    elif target.name == "wrap":
        low, high = target.center[2] - target.half[2], target.center[2] + target.half[2]
        lower = max(
            (p.center[2] + p.half[2] for p in names.values() if p.name.startswith("bead_")),
            default=low,
        )
        upper = names["rule"].center[2] - names["rule"].half[2] if "rule" in names else high
        depth = 0.86 * (upper - lower) / (high - low)
        offset = ((upper + lower) * 0.5 - target.center[2]) / (high - low)
    mark = ra.Marking(
        "print",
        target.name,
        text,
        style="paper" if target.name in ("label", "wrap") else "badge",
        size=(width, depth),
        offset=(0, offset),
    )
    return replace(model, markings=(mark,))


def catalog_asset(reference, size, *, mass=None, friction=None):
    """Fit a local copy. Original dimensions, palette and readings remain in RoboAssets."""
    original = ra.load(reference)
    if not original.movable or original.joints or original.behavior or original.attachments:
        raise ValueError("Use a rigid, movable catalog model")
    if original.markings:
        raise ValueError("Use an unmarked design to avoid copying unrelated product identifiers")
    proxy = _mass(original)
    dims = np.ptp(original.bounds, axis=0)
    origin = original.bounds.mean(0)
    scale = size / dims
    if np.min(scale) < 0.65 or np.max(scale) > 1.4:
        raise ValueError("Size is too far from the reference. Use a closer model")
    parts = []
    for p in original.parts:
        center = (p.center - origin) * scale + [0, 0, size[2] / 2]
        shape = np.asarray(p.size)
        profile = ()
        if len(shape) == 2:
            if not np.isclose(scale[0], scale[1], atol=1e-6):
                raise ValueError("Round products must retain a circular cross section")
            shape = shape * scale[[0, 2]]
            profile = tuple(map(tuple, np.asarray(p.profile) * scale[[0, 2]])) if p.profile else ()
        elif len(shape) == 3:
            shape = shape * scale
            if p.round_axis:
                cross = np.arange(3) != "xyz".index(p.round_axis)
                shape[cross] = min(shape[cross])
        else:
            raise ValueError("Unsupported part shape")
        options = {}
        if p.collision:
            # Catalog stock can have a decorative panel just outside the
            # original proxy. The adapted package uses the full measured extent.
            center = [0, 0, size[2] / 2]
            shape = size if len(shape) == 3 else [size[0] / 2, size[2]]
            weight = mass if mass is not None else p.mass * float(scale.prod())
            grip = friction if friction is not None else p.friction
            options.update(
                mass=weight,
                friction=grip,
                mass_source=ra.Reading(
                    weight,
                    reference="supplied mass"
                    if mass is not None
                    else f"{reference} mass scaled by volume",
                    uncertainty=None if mass is not None else weight * 0.5,
                ),
                material=ra.Material(
                    p.material.name if p.material else "catalog",
                    ra.Reading(
                        grip,
                        reference="supplied contact coefficient"
                        if friction is not None
                        else f"{reference} contact prior",
                        uncertainty=None if friction is not None else 0.2,
                    ),
                ),
            )
        parts.append(
            replace(
                p,
                center=tuple(center),
                size=tuple(shape),
                profile=profile,
                bevel=p.bevel * float(scale.min()),
                **options,
            )
        )
    model = replace(original, parts=tuple(parts))
    if len(proxy.size) == 2:
        r = size[0] / 2
        model = replace(model, radial=ra.Radial(r, ((size[2], r, 0),), sides=24))
    elif (
        model.supports_detail
        and any(p.name == "handle" for p in parts)
        and all(len(p.size) == 3 for p in parts)
    ):
        model = replace(model, compound=True)
    return model


def solid_asset(shape, rgb, *, mass=None, friction=None):
    """Use one free mass proxy with disjoint visible boxes for compound contact."""
    size = shape.size
    mid = [0, 0, size[2] / 2]
    cylinder = shape.kind == "cylinder"
    box = shape.kind == "box"
    preset = "steel" if cylinder else "paperboard" if box else "polymer"
    density = bulk_density(preset, "can" if cylinder else "box" if box else "power tool")
    volume = sum(float(np.prod(s)) for _, s in shape.blocks) if shape.blocks else float(size.prod())
    if cylinder:
        volume *= np.pi / 4
    weight, material = physical(volume, preset, mass=mass, friction=friction, density=density)
    if mass is None:
        weight = replace(weight, uncertainty=0.75 * weight.value)
    material = replace(
        material,
        density=replace(
            material.density,
            reference=f"{preset} effective density prior",
            uncertainty=0.75 * density,
        ),
        friction=replace(material.friction, uncertainty=0.2 if friction is None else None),
    )
    finish = ra.Finish(tuple(rgb), roughness=0.62)
    proxy_shape = (size[0] / 2, size[2]) if cylinder else tuple(size)
    parts = [
        ra.Part(
            "envelope",
            tuple(mid),
            proxy_shape,
            finish,
            "body",
            weight.value,
            material.friction.value,
            material=material,
            mass_source=weight,
            visible=False,
        )
    ]
    if cylinder:
        r, h = proxy_shape
        t = min(h * 0.06, 0.002)
        metal = ra.Finish((183, 186, 185), 0.3, 0.7)
        for name, z, height, coat in [
            ("base", t / 2, t, metal),
            ("wrap", h / 2, h - 2 * t, finish),
            ("lid", h - t / 2, t, metal),
        ]:
            parts.append(ra.Part(name, (0, 0, z), (r, height), coat, "body", collision=False))
        radial = ra.Radial(r, ((h, r, 0),), sides=24)
    else:
        radial = None
        for i, (c, s) in enumerate(shape.blocks or [(mid, size)]):
            name = "panel" if box else f"block_{i}"
            parts.append(
                ra.Part(
                    name,
                    tuple(c),
                    tuple(s),
                    finish,
                    "body",
                    bevel=min(min(s) * 0.03, 0.001),
                    collision=False,
                )
            )
    model = ra.Asset(
        f"rebuilt_{shape.kind}",
        tuple(parts),
        compound=len(shape.blocks) > 1,
        radial=radial,
        sites=(ra.Site("grip", parts[1].name, ("grasp", "lift")),) if box else (),
    )
    return model


def package_frame(shape, camera):
    """Keep all lengths and the measured pose. Choose width, thickness, height as library XYZ."""
    order = np.argsort(shape.size, kind="stable")[[1, 0, 2]]
    axes = np.eye(3)[:, order]
    previous = shape.world_from_asset
    basis = camera[:3, :3] @ previous[:3, :3] @ axes
    if basis[0, 0] < 0:
        axes[:, 0] *= -1
    if basis[2, 1] < 0:
        axes[:, 1] *= -1
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    dims = shape.size[order]
    origin = [0, 0, shape.size[2] / 2] - axes[:, 2] * dims[2] / 2
    return Shape("box", dims, previous @ transform(axes, origin))


def package_choices(size, label, reference=None):
    """Restrict substitute designs to rigid food packages. Never assign their names as labels."""
    terms = set(re.findall(r"[a-z]+", label.lower())) - {"box", "package", "carton", "pack"}
    candidates = ra.search(family="pantry_boxes", motion="free")
    if reference is not None:
        candidates = [e for e in candidates if e.name == reference]
        if not candidates:
            raise ValueError("Use a pantry_boxes design for a closed rectangular package")
    suggestions = []
    for entry in candidates:
        asset = ra.load(entry.name)
        native = np.ptp(asset.bounds, axis=0)
        ratios = size / native
        log = np.log(ratios)
        stretch = float(max(ratios) / min(ratios))
        deviation = float(np.max(np.abs(log)))
        accepted = stretch <= 1.28 and deviation <= np.log(1.32)
        hits = terms & set(entry.name.split("_"))
        score = float(np.exp(-deviation - 0.4 * np.ptp(log)))
        suggestions.append(
            {
                "reference": entry.name,
                "native_size_m": native.tolist(),
                "scale_xyz": ratios.tolist(),
                "compatible": bool(accepted),
                "score": score,
                "name_overlap": sorted(hits),
            }
        )
    return sorted(
        suggestions,
        key=lambda r: (r["compatible"], r["score"] + 0.05 * bool(r["name_overlap"])),
        reverse=True,
    )[:5]

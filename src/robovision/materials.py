"""Optional material recognition and explicitly uncertain physical assumptions."""

from dataclasses import replace

import numpy as np

from .image import isolate
from .proposals import PRIORS
from .recognition import Recognizer

# Prompt names map to supported simulation presets. Metal uses a steel proxy.
LABELS = {
    "metal": "steel",
    "plastic": "polymer",
    "wood": "wood",
    "rubber": "rubber",
    "glass": "glass",
    "ceramic": "ceramic",
    "cloth fabric": "fabric",
    "cardboard": "paperboard",
}
BOUNCE = {
    "matte": 0.2,
    "glass": 0.35,
    "steel": 0.4,
    "rubber": 0.65,
    "wood": 0.35,
    "polymer": 0.3,
    "fabric": 0.05,
    "paperboard": 0.15,
    "ceramic": 0.25,
}


class MaterialEstimator:
    """Rank material prompts for up to six masked crops in one CLIP batch."""

    def __init__(self, *, device="cpu", model_dir=None):
        self.recognizer = Recognizer(device=device, model_dir=model_dir, vocabulary=LABELS)

    def __call__(self, frames):
        frames = tuple(frames)
        indices = np.linspace(0, len(frames) - 1, min(len(frames), 6), dtype=int)
        crops = [isolate(frames[i].rgb, frames[i].mask) for i in indices]
        if not crops:
            raise ValueError("Provide masked views for material recognition")
        ranks = self.recognizer.rank_batch(crops, limit=len(LABELS))
        means = {
            label: float(np.mean([p.similarity for row in ranks for p in row if p.label == label]))
            for label in LABELS
        }
        first, second = sorted(means, key=means.get, reverse=True)[:2]
        margin = means[first] - means[second]
        agreement = sum(row[0].label == first for row in ranks) / len(ranks)
        decision = (
            LABELS[first]
            if means[first] >= 0.18 and margin >= 0.005 and agreement >= 0.5
            else "matte"
        )
        return {
            "method": "clip",
            "finish": decision,
            "mean_cosine": means,
            "margin": margin,
            "agreement": agreement,
            "view_indices": indices.tolist(),
        }


def bulk_density(finish, label):
    """Simple fill fractions for common hollow objects, before contents are added."""
    solid = PRIORS.get(finish, (300.0, 0.55))[0]
    label = label.lower().strip()
    if label in ("cup", "mug", "bowl", "plate", "vase", "wine glass", "jar", "bottle", "can"):
        fraction = 0.06 if label in ("bottle", "can") else 0.18
    elif label in ("box", "carton", "bag", "package"):
        fraction = 0.12
    elif label in ("laptop", "microwave", "fan", "toaster", "refrigerator", "power tool"):
        fraction = 0.25
    else:
        fraction = 0.65 if finish in ("steel", "glass", "ceramic", "polymer") else 1.0
    return solid * fraction


def record_priors(scan, decision, *, label, mass, density, friction):
    """Persist uncertainty in the GGG readings without replacing supplied values."""
    part = scan.asset.parts[0]
    grip = part.material.friction
    bulk = part.material.density
    weight = part.mass_source
    if friction is None:
        grip = replace(grip, uncertainty=0.2)
    if density is None and bulk is not None:
        bulk = replace(
            bulk,
            reference=f"{scan.finish} effective density prior for {label or 'unknown object'}",
            uncertainty=bulk.value * 0.75,
        )
    if mass is None:
        weight = replace(weight, uncertainty=weight.value * (0.75 if density is None else 0.25))
    material = replace(part.material, friction=grip, density=bulk)
    part = replace(part, material=material, mass_source=weight)
    scan.asset = replace(scan.asset, parts=(part, *scan.asset.parts[1:]))
    scan.fusion["appearance"] = decision
    scan.fusion["object_label"] = label


def properties(scan):
    """Proxy centroid for the disjoint uniform-density boxes in a scan."""
    blocks = scan.asset.parts[1:]
    centers = np.asarray([b.center for b in blocks])
    weights = np.asarray([np.prod(b.size) for b in blocks])
    center = (
        np.average(centers, axis=0, weights=weights)
        if scan.asset.compound
        else np.array(scan.asset.parts[0].center)
    )
    return {
        "center_of_mass_m": center.tolist(),
        "frame": "asset",
        "assumption": "uniform proxy density",
        "mesh_centroid_m": scan.mesh.center_mass.tolist(),
        "restitution": {
            "value": BOUNCE[scan.finish],
            "uncertainty": 0.2,
            "source": "estimated",
            "applied_to_solver": False,
        },
    }

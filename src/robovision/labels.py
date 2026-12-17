"""Name a scanned object using only retained input pixels, after fitting the shape."""

from hashlib import sha256

import numpy as np
import roboassets as ra

from .image import isolate
from .recognition import CLIP_ID, OTHER, Recognizer, object_prompt, object_vocabulary

# Ordinary names compete with the catalog, so the closest authored asset
# need not win. This vocabulary is deliberately independent of the filenames.
COMMON = (
    "aerosol can",
    "ashtray",
    "basket",
    "battery",
    "binoculars",
    "cable",
    "calculator",
    "camera",
    "candle",
    "clock",
    "computer",
    "loudspeaker",
    "electric motor",
    "flashlight",
    "headphones",
    "light bulb",
    "microphone",
    "printer",
    "projector",
    "router",
    "telephone",
    "tripod",
    "usb flash drive",
    "watch",
    "acoustic guitar",
    "bass horn",
    "drum",
    "piano",
    "trumpet",
    "violin",
    "adhesive tape",
    "ball",
    "baseball bat",
    "bicycle",
    "bin",
    "bolt",
    "broom",
    "bucket",
    "car",
    "chain",
    "clamp",
    "cordless drill",
    "crowbar",
    "extension cord",
    "fire extinguisher",
    "fire hydrant",
    "first aid kit",
    "fishing lure",
    "funnel",
    "glue stick",
    "hand saw",
    "helmet",
    "key",
    "ladder",
    "lamp",
    "lighter",
    "lock",
    "matchbox",
    "motorcycle",
    "nut",
    "paint brush",
    "pencil sharpener",
    "pliers",
    "rope",
    "ruler",
    "sandpaper",
    "scraper",
    "screw",
    "shelf",
    "shopping cart",
    "stapler",
    "toolbox",
    "toy car",
    "toy helicopter",
    "toy truck",
    "trash can",
    "wheel",
    "blanket",
    "boot",
    "cap",
    "coat",
    "dog collar",
    "eyeglasses",
    "glove",
    "spool of thread",
    "hair dryer",
    "handbag",
    "hat",
    "pacifier",
    "pants",
    "perfume bottle",
    "pillow",
    "scarf",
    "shirt",
    "shampoo",
    "soap",
    "sock",
    "teddy bear",
    "tissue box",
    "wallet",
    "water tap",
    "bagel",
    "blender",
    "bread",
    "butter",
    "can opener",
    "carrot",
    "cheese",
    "chopsticks",
    "coffee pot",
    "cooking pot",
    "cucumber",
    "cup",
    "cutting board",
    "egg",
    "food container",
    "fork",
    "fruit juice",
    "jar",
    "kitchen knife",
    "lemon",
    "measuring cup",
    "muffin",
    "onion",
    "oven",
    "pan lid",
    "pressure cooker",
    "pear",
    "pepper",
    "potato",
    "salt shaker",
    "sauce bottle",
    "sour cream",
    "spoon",
    "stove",
    "teapot",
    "tomato",
    "tray",
    "whisk",
    "wine bottle",
    "flower",
    "flowerpot",
    "leaf",
    "pine cone",
    "rock",
    "sculpture",
    "shell",
)


def sweep_labels(labels=None):
    """Add everyday and catalog alternatives without duplicating custom text prompts."""
    names = object_vocabulary(labels) if labels is not None else ()
    choices = {}
    for name in (*names, *sorted(ra.REFERENCES), *OTHER, *COMMON):
        choices.setdefault(object_prompt(name).casefold(), name)
    return tuple(choices.values())


def consensus(predictions, indices, *, labels=None):
    """Summarize complete rankings. Cosine scores are not probabilities."""
    if not 3 <= len(predictions) <= 8 or len(indices) != len(predictions):
        raise ValueError("Expected three to eight input rankings")
    all_names = {p.label for p in predictions[0]}
    wanted = set(labels) if labels is not None else all_names
    if len(wanted) < 2 or not wanted <= all_names:
        raise ValueError("Rank at least two distinct objects and include all requested labels")
    names = sorted(wanted)
    outside = sorted(all_names - wanted)
    columns = names + outside
    scores = []
    for row in predictions:
        by_label = {p.label: p.similarity for p in row}
        if len(row) != len(columns) or by_label.keys() != all_names:
            raise ValueError("Every view must rank the same object names")
        scores.append([by_label[name] for name in columns])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite object similarities")
    means = np.mean(scores, axis=0)
    votes = []
    for index, row in zip(indices, scores, strict=True):
        best = np.argmax(row[: len(names)])
        votes.append({"input": int(index), "label": names[best], "cosine": float(row[best])})
    ranking = [
        {"label": names[i], "cosine": float(means[i])}
        for i in np.argsort(-means[: len(names)], kind="stable")[:5]
    ]
    best, second = ranking[:2]
    margin = best["cosine"] - second["cosine"]
    agreement = sum(v["label"] == best["label"] for v in votes) / len(votes)
    result = {
        "margin": margin,
        "agreement": agreement,
        "candidates": ranking,
        "views": votes,
        "vocabulary_size": len(names),
        "vocabulary_sha256": sha256("\n".join(names).encode()).hexdigest(),
    }
    if outside:
        # An out-of-list option may veto the decision, but can never name the object.
        competitor = len(names) + np.argmax(means[len(names) :])
        result["alternative"] = {
            "label": columns[competitor],
            "cosine": float(means[competitor]),
            "count": len(outside),
        }
    decision = "accepted"
    if best["cosine"] < 0.26:
        decision = "weak_similarity"
    elif margin < 0.02:
        decision = "ambiguous"
    elif agreement <= 0.5:
        decision = "disagreement"
    elif outside and best["cosine"] - result["alternative"]["cosine"] < 0.005:
        decision = "outside_vocabulary"
    result["decision"] = decision
    result["label"] = best["label"] if decision == "accepted" else None
    return result


def view_rankings(views, recognizer, input_indices):
    """Rank object names on up to eight evenly spaced retained foregrounds."""
    if len(views) < 3:
        raise ValueError("Provide three or more masked input views")
    if input_indices is None:
        input_indices = range(len(views))
    if len(views) != len(input_indices):
        raise ValueError("Expected one input index per view")
    use = np.linspace(0, len(views) - 1, min(len(views), 8)).round().astype(int)
    if any(views[i].mask is None for i in use):
        raise ValueError("Supply a foreground mask on each input")
    subjects = [isolate(views[i].rgb, views[i].mask) for i in use]
    ranks = recognizer.rank_batch(subjects, limit=len(recognizer.labels))
    return ranks, [input_indices[i] for i in use]


def recognize_views(views, recognizer, *, input_indices=None, labels=None):
    """Compare masked views. Optional labels restrict winners while other names can veto them."""
    ranks, indices = view_rankings(views, recognizer, input_indices)
    result = consensus(ranks, indices, labels=labels)
    result["model"] = CLIP_ID if isinstance(recognizer, Recognizer) else "custom"
    return result

"""Abstention policies for detector classes and retrieval scores."""

from dataclasses import dataclass

# A class supplies a plausible catalog template, never an exact product identity.
TEMPLATES = {
    "laptop": "laptop",
    "keyboard": "keyboard",
    "cell phone": "smartphone",
    "microwave": "microwave",
    "refrigerator": "refrigerator",
    "fork": "dinner_fork",
    "scissors": "scissors",
    "toothbrush": "toothbrush",
    "toaster": "slot_toaster",
}


@dataclass(frozen=True)
class Decision:
    reference: str | None
    reason: str


def classify(label, score, *, minimum=0.9):
    """Decline unsupported detector labels and low confidence detections."""
    if not 0 <= minimum <= 1 or not 0 <= score <= 1:
        raise ValueError("Detector scores and minimum must be in [0,1]")
    if label not in TEMPLATES:
        return Decision(None, "unsupported_class")
    if score < minimum:
        return Decision(None, "low_detection_score")
    return Decision(TEMPLATES[label], "category_proposal")


def assess(matches, *, minimum=0.82, margin=0.02):
    """Decide using two distinct ranked designs. Similarity is not probability."""
    if not 0 <= minimum <= 1 or not 0 <= margin <= 2:
        raise ValueError("Invalid retrieval thresholds")
    if len(matches) < 2 or matches[0].name == matches[1].name:
        return Decision(None, "insufficient_alternatives")
    first, second = matches[:2]
    if not first.score >= minimum:
        return Decision(None, "low_similarity")
    if not first.score - second.score >= margin:
        return Decision(None, "ambiguous")
    return Decision(first.name, "visual_proposal")

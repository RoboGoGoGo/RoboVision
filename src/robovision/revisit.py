"""Rejoin stationary objects after the flow tracker has forgotten them."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .tracking import _appearance, _surface


def _samples(track, views, registration):
    indices = sorted(track.observations)
    result = []
    for j in np.linspace(0, len(indices) - 1, min(4, len(indices))).round().astype(int):
        i = indices[j]
        frame = views[i].frame
        mask = track.observations[i].mask
        cloud = _surface(frame, mask, registration, i)
        if cloud is not None:
            result.append((cloud, _appearance(frame.rgb, mask)))
    return result


def _score(a, b):
    # Two distinct views on each side must see overlapping 3D surfaces.
    if min(len(a), len(b)) < 2:
        return 0.0
    matches = np.zeros((len(a), len(b)))
    for i, (left, hist) in enumerate(a):
        for j, (right, color) in enumerate(b):
            similarity = hist @ color
            if similarity < 0.55:
                continue
            shared = left.agreement(right)
            if shared >= 0.48:
                matches[i, j] = 0.75 * shared + 0.25 * similarity
    rows, cols = linear_sum_assignment(matches, maximize=True)
    strongest = sorted(matches[rows, cols], reverse=True)
    return float(strongest[1])


def reconnect(tracks, views, registration, max_gap):
    """Merge unambiguous returns in temporal order, keeping the earliest name."""
    if registration is None or any(v.frame.depth is None for v in views):
        raise ValueError("Revisit tracking needs registered depth on every view")
    groups = {}
    # Tracks starting together compete for dormant identities. Tracks that
    # could appear together must not alternate ownership of the same history.
    for t in tracks:
        groups.setdefault(min(t.observations), []).append(t)
    history = []
    anchors = {}
    for start, arrivals in sorted(groups.items()):
        for t in arrivals:
            anchors[t.name] = _samples(t, views, registration)
        past = [t for t in history if start - max(t.observations) > max_gap + 1]
        scores = np.zeros((len(past), len(arrivals)))
        for i, old in enumerate(past):
            for j, new in enumerate(arrivals):
                if new.label == old.label:
                    scores[i, j] = _score(anchors[old.name], anchors[new.name])
        for j, new in enumerate(arrivals):
            if len(past):
                i = scores[:, j].argmax()
                best = scores[i, j]
                if (
                    best >= 0.54
                    and np.sum(scores[:, j] >= best - 0.08) == 1
                    and np.sum(scores[i] >= best - 0.08) == 1
                ):
                    old = past[i]
                    old.observations.update(new.observations)
                    old.recovered.extend([start, *new.recovered])
                    old.revisits.append({"view": start, "fragment": new.name, "score": best.item()})
                    anchors[old.name] = _samples(old, views, registration)
                    del anchors[new.name]
                    continue
            history.append(new)
    return history

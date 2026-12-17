"""View-based retrieval over distinct reference designs."""

import json
import re
from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from .image import descriptors, isolate


@dataclass(frozen=True)
class Match:
    name: str
    score: float
    azimuth: int
    elevation: int


def _unit(x):
    x = x.reshape(len(x), -1).astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


class Matcher:
    """Reuse one matcher per encoder. Scores measure similarity, not probability."""

    def __init__(self, encoder="shape", *, device="cpu"):
        if encoder not in ("shape", "mobilenet"):
            raise ValueError("Choose shape or mobilenet")
        if device != "cpu" and encoder == "shape":
            raise ValueError("Only mobilenet accepts a non-CPU device")
        self.encoder = encoder
        self.net = None
        with (
            files("robovision").joinpath("data/references.npz").open("rb") as stream,
            np.load(stream, allow_pickle=False) as index,
        ):
            self.names = tuple(index["names"].tolist())
            self.metadata = dict(zip(self.names, json.loads(str(index["metadata"])), strict=True))
            self.views = index["views"].tolist()
            self.masks = _unit(index["masks"])
            self.contrast = _unit(index["contrast"])
            if encoder == "mobilenet":
                from .neural import MobileNet

                self.net = MobileNet(device)
                self.features = _unit(index["neural"])

    def candidates(
        self, query="", *, interaction=None, effect=None, fidelity=None, candidates=None
    ):
        """Intersect RoboAssets terms with exact capability constraints."""
        terms = set(re.findall(r"\w+", query.lower().replace("_", " ")))
        selected = None
        if candidates is not None:
            selected = {candidates} if isinstance(candidates, str) else set(candidates)
            if selected.difference(self.names):
                raise ValueError("Unknown reference name")
        return tuple(
            n
            for n, d in self.metadata.items()
            if (selected is None or n in selected)
            and terms.issubset(d["terms"])
            and (interaction is None or interaction in d["interaction"])
            and (effect is None or effect == d.get("effect"))
            and (fidelity is None or fidelity == d["fidelity"])
        )

    def rank(self, image, *, mask=None, **options):
        return self.rank_batch([isolate(image, mask)], **options)[0]

    def rank_batch(self, subjects, *, limit=5, **filters):
        """Score a batch of isolated subjects. Each design gets its best view."""
        if limit < 1:
            raise ValueError("limit must be positive")
        allowed = set(self.candidates(**filters))
        if not allowed:
            raise ValueError("No references satisfy the filters")
        subset = np.array([i for i, n in enumerate(self.names) if n in allowed])
        squares = [s.square() for s in subjects]
        if not squares:
            return []
        masks, contrast = descriptors(squares)
        scores = 0.8 * (_unit(masks) @ self.masks.T) + 0.2 * (_unit(contrast) @ self.contrast.T)
        if self.net is not None:
            scores = 0.35 * scores + 0.65 * (self.net(squares) @ self.features.T)
        scores = scores.reshape(len(squares), len(self.names), len(self.views))
        results = []
        for row in scores:
            best = row.max(axis=1)
            order = subset[np.argsort(-best[subset], kind="stable")[:limit]]
            results.append(
                [Match(self.names[i], float(best[i]), *self.views[row[i].argmax()]) for i in order]
            )
        return results

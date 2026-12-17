"""View-based retrieval over distinct reference designs."""

import json
import re
from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from .image import Subject, descriptors, isolate


@dataclass(frozen=True)
class Match:
    name: str
    score: float
    azimuth: int
    elevation: int


@dataclass(frozen=True)
class MultiViewMatch(Match):
    views: tuple[Match, ...]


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

    def rank(self, image, *, mask=None, views=(), **options):
        """Rank one object. Include additional images or masked Subjects via views."""
        return self.rank_views([isolate(image, mask), *views], **options)

    def _scores(self, subjects, limit, filters):
        if limit < 1:
            raise ValueError("limit must be positive")
        allowed = set(self.candidates(**filters))
        if not allowed:
            raise ValueError("No references satisfy the filters")
        subset = np.array([i for i, n in enumerate(self.names) if n in allowed])
        squares = [s.square() for s in subjects]
        if not squares:
            return subset, np.empty((0, len(self.names), len(self.views)))
        masks, contrast = descriptors(squares)
        scores = 0.8 * (_unit(masks) @ self.masks.T) + 0.2 * (_unit(contrast) @ self.contrast.T)
        if self.net is not None:
            scores = 0.35 * scores + 0.65 * (self.net(squares) @ self.features.T)
        return subset, scores.reshape(len(squares), len(self.names), len(self.views))

    def _rank(self, scores, subset, limit):
        # Pick a camera separately per design and observation before fusing.
        best = scores.max(axis=2)
        means = best.mean(axis=0)
        order = subset[np.argsort(-means[subset], kind="stable")[:limit]]
        results = []
        for i in order:
            observations = tuple(
                Match(self.names[i], float(best[j, i]), *self.views[row[i].argmax()])
                for j, row in enumerate(scores)
            )
            first = observations[0]
            if len(observations) == 1:
                results.append(first)
            else:
                results.append(
                    MultiViewMatch(
                        first.name, float(means[i]), first.azimuth, first.elevation, observations
                    )
                )
        return results

    def rank_batch(self, subjects, *, limit=5, **filters):
        """Rank each isolated subject independently."""
        subset, scores = self._scores(subjects, limit, filters)
        return [self._rank(row[None], subset, limit) for row in scores]

    def rank_views(self, views, *, limit=5, **filters):
        """Fuse different views of one object, keeping per-view evidence."""
        subjects = [v if isinstance(v, Subject) else isolate(v) for v in views]
        if not subjects:
            raise ValueError("Provide at least one view")
        subset, scores = self._scores(subjects, limit, filters)
        return self._rank(scores, subset, limit)

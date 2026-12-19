"""View-based retrieval over distinct reference designs."""

import json
import re
from dataclasses import dataclass
from importlib.resources import files
from io import BytesIO
from pathlib import Path

import numpy as np

from . import catalog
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

    def __init__(self, encoder="shape", *, device="cpu", index=None, clip_dir=None):
        if encoder not in ("shape", "mobilenet"):
            raise ValueError("Choose shape or mobilenet")
        if device != "cpu" and encoder == "shape" and clip_dir is None:
            raise ValueError("Select mobilenet or CLIP to use a non-CPU device")
        if clip_dir is not None and index is None:
            raise ValueError("CLIP matching requires a catalog index")
        self.catalog = index is not None
        if self.catalog and encoder != "shape":
            raise ValueError("A catalog index requires the CPU shape encoder")
        source = (
            Path(index) if self.catalog else files("robovision").joinpath("data/references.npz")
        )
        self.encoder = encoder
        self.net = None
        self.clip = None
        with (
            source.open("rb") as stream,
            np.load(stream, allow_pickle=False) as index,
        ):
            if self.catalog and ("schema" not in index or str(index["schema"]) != catalog.SCHEMA):
                raise ValueError("Unsupported catalog index. Rebuild with build_catalog_index.py")
            self.names = tuple(index["names"].tolist())
            self.metadata = dict(zip(self.names, json.loads(str(index["metadata"])), strict=True))
            self.views = index["views"].tolist()
            if self.catalog:
                self.features = catalog.embedding(
                    index["masks"], index["contrast"], index["colors"]
                )
                if (
                    len(self.metadata) != len(self.names)
                    or not self.views
                    or len(self.features) != len(self.names) * len(self.views)
                ):
                    raise ValueError("Invalid catalog design or view count")
                self.sizes = np.sort([self.metadata[n]["size_m"] for n in self.names])
                if clip_dir is not None:
                    from .recognition import ClipEncoder

                    if "clip_text" not in index:
                        raise ValueError("Rebuild the catalog index with --clip-dir")
                    self.text = _unit(index["clip_text"])
                    if len(self.text) != len(self.names):
                        raise ValueError("Invalid CLIP design count")
                    self.clip = ClipEncoder(device=device, model_dir=clip_dir)
                return
            self.masks = _unit(index["masks"])
            self.contrast = _unit(index["contrast"])
            if encoder == "mobilenet":
                from .neural import MobileNet

                self.net = MobileNet(device)
                self.features = _unit(index["neural"])

    def candidates(
        self,
        query="",
        *,
        family=None,
        motion=None,
        interaction=None,
        effect=None,
        fidelity=None,
        candidates=None,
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
            and (family is None or family == d["family"])
            and (motion is None or motion == d["motion"])
            and (not terms or terms.issubset(d["terms"]))
            and (interaction is None or interaction in d["interaction"])
            and (effect is None or effect == d.get("effect"))
            and (fidelity is None or fidelity == d["fidelity"])
        )

    def rank(self, image, *, mask=None, views=(), **options):
        """Rank one object. Include additional images or masked Subjects via views."""
        return self.rank_views([isolate(image, mask), *views], **options)

    def rank_track(self, recording, track, *, samples=8, **options):
        """Fuse evenly spaced observations of one recorded identity, without using its label."""
        from .recording import Recording

        if not isinstance(recording, Recording):
            recording = Recording.load(recording)
        rows = [row for row in recording.data["frames"] if track in row["objects"]]
        if not rows:
            raise ValueError("No observations for this track")
        if type(samples) is not int or samples < 1:
            raise ValueError("Use a positive sample count")
        subjects = []
        for i in np.linspace(0, len(rows) - 1, min(samples, len(rows)), dtype=int):
            row = rows[i]
            subjects.append(
                isolate(
                    BytesIO(recording.read(row["rgb"])),
                    BytesIO(recording.read(row["objects"][track]["mask"])),
                )
            )
        return self.rank_views(subjects, **options)

    def _scores(self, subjects, limit, filters):
        if limit < 1:
            raise ValueError("limit must be positive")
        size = filters.pop("size_m", None)
        if size is not None:
            if not self.catalog:
                raise ValueError("Size ranking requires a catalog index")
            size = np.asarray(size, dtype=float)
            if size.shape != (3,) or not np.all(np.isfinite(size) & (size > 0)):
                raise ValueError("Supply three positive finite dimensions in metres")
        if any(v is not None for v in filters.values()):
            allowed = set(self.candidates(**filters))
            if not allowed:
                raise ValueError("No references satisfy the filters")
            subset = np.array([i for i, n in enumerate(self.names) if n in allowed])
        else:
            subset = np.arange(len(self.names))
        subjects = list(subjects)
        if not subjects:
            return subset, np.empty((0, len(subset), len(self.views)))
        if self.catalog:
            rows = [catalog.features(s) for s in subjects]
            query = catalog.embedding(*map(np.stack, zip(*rows, strict=True)))
            # A photo can have dozens of narrow, class-specific searches. Gather
            # just those views instead of scanning every design for every object.
            features = self.features
            if len(subset) != len(self.names):
                features = features.reshape(len(self.names), len(self.views), -1)[subset]
                features = features.reshape(-1, query.shape[1])
            scores = (query @ features.T).reshape(len(subjects), len(subset), len(self.views))
            if self.clip is not None:
                vectors = self.clip.encode_images(subjects).cpu().numpy()
                semantic = vectors @ self.text[subset].T
                # Text applies to the design, independently of the camera.
                scores = 0.25 * scores + 0.75 * semantic[:, :, None]
            if size is not None:
                # Compare unordered edges so a package lying on its side still matches.
                error = np.log(self.sizes[subset]) - np.log(np.sort(size))
                weight = 0.25 if self.clip is not None else 0.5
                scores *= np.exp(-weight * np.sqrt(np.mean(error**2, axis=1)))[None, :, None]
            return subset, scores
        squares = [s.square() for s in subjects]
        masks, contrast = descriptors(squares)
        scores = 0.8 * (_unit(masks) @ self.masks.T) + 0.2 * (_unit(contrast) @ self.contrast.T)
        if self.net is not None:
            scores = 0.35 * scores + 0.65 * (self.net(squares) @ self.features.T)
        scores = scores.reshape(len(squares), len(self.names), len(self.views))
        return subset, scores[:, subset, :] if len(subset) != len(self.names) else scores

    def _rank(self, scores, subset, limit):
        # Pick a camera separately per design and observation before fusing.
        best = scores.max(axis=2)
        means = best.mean(axis=0)
        order = np.argsort(-means, kind="stable")[:limit]
        results = []
        for i in order:
            observations = tuple(
                Match(self.names[subset[i]], float(best[j, i]), *self.views[row[i].argmax()])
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

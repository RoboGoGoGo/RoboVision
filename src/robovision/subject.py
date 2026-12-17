"""Find the central object in a short, static, multi-view sweep."""

from dataclasses import dataclass, replace

import numpy as np
from PIL import Image
from scipy import ndimage

from .grounded import MASKER, MASKER_REV
from .recognition import model_args

# Each point is an independent prompt. Nearby prompts help avoid selecting
# a hole, handle, support surface or small marking under the center pixel.
_POINTS = (
    (0.5, 0.5),
    (0.4, 0.5),
    (0.6, 0.5),
    (0.5, 0.4),
    (0.5, 0.6),
    (0.30, 0.5),
    (0.70, 0.5),
    (0.5, 0.30),
    (0.5, 0.70),
    (0.5, 0.8),
    (0.5, 0.2),
    (0.2, 0.5),
    (0.8, 0.5),
)
_BOX_MARGINS = (0.3, 0.15)


def _rank(masks, quality):
    """A weak framing prior for a single object filmed with space around it."""
    _, h, w = masks.shape
    x, y = masks.any(1), masks.any(2)
    x0, x1 = x.argmax(1) / w, 1 - x[:, ::-1].argmax(1) / w
    y0, y1 = y.argmax(1) / h, 1 - y[:, ::-1].argmax(1) / h
    touch = np.stack([x0 == 0, x1 == 1, y0 == 0, y1 == 1]).sum(0)
    center = masks[:, int(0.4 * h) : int(0.6 * h), int(0.4 * w) : int(0.6 * w)].mean((1, 2))
    border = (
        masks[:, 0].sum(1) + masks[:, -1].sum(1) + masks[:, :, 0].sum(1) + masks[:, :, -1].sum(1)
    ) / (2 * (w + h))
    area = masks.mean((1, 2))
    offset = np.hypot((x1 + x0 - 1) / 2, (y1 + y0 - 1) / 2)
    span = np.maximum(x1 - x0, y1 - y0)
    # SlimSAM predicts three masks per prompt. Favor the whole object over a subpart.
    location = np.repeat([0.08] + [0.0] * 4 + [-0.04] * 4 + [-0.11] * 4 + [-0.1] * 2, 3)
    score = 0.65 * quality - 0.03 * touch - border - 0.36 * offset + 0.02 * center
    score += (
        0.05 * np.log(np.clip(area / 0.12, 0.00001, 1))
        - 2 * np.maximum(area - 0.225, 0)
        - 0.65 * np.maximum(span - 0.80, 0)
    )
    score = score + location + np.tile([0.06, 0.0, 0.0], len(_POINTS) + len(_BOX_MARGINS))
    return np.where(area * h * w >= 32, score, -10.0)


@dataclass(frozen=True)
class _Candidates:
    """Keep compressed masks until the final selection, with small previews for geometry."""

    bits: np.ndarray
    width: int
    scores: np.ndarray

    def mask(self, index, shape):
        m = np.unpackbits(self.bits[index], axis=1, count=self.width).astype(bool)
        if m.shape != shape:
            m = np.asarray(Image.fromarray(m).resize(shape[::-1], Image.Resampling.NEAREST))
        return m

    def preview(self):
        step = max(1, round(max(self.width, self.bits.shape[1]) / 128))
        masks = np.unpackbits(self.bits[:, ::step], axis=2, count=self.width)
        return masks[:, :, ::step].astype(bool), step


class ObjectMasker:
    """Run SlimSAM once per image and disambiguate masks across registered views."""

    def __init__(self, *, device="cpu", model_dir=None, recover=False):
        try:
            from transformers import SamModel, SamProcessor
        except ImportError as exc:
            raise ImportError("Install robovision[vision] for object masks") from exc
        name, options = model_args(model_dir, MASKER, MASKER_REV)
        self.device = device
        self.recover = recover
        self.processor = SamProcessor.from_pretrained(name, use_fast=False, **options)
        self.model = SamModel.from_pretrained(name, **options).eval().to(device)

    def _candidates(self, rgb):
        import torch

        h, w = rgb.shape[:2]
        if max(h, w) > 800:
            scale = 800 / max(h, w)
            w, h = round(w * scale), round(h * scale)
            if min(w, h) < 8:
                raise ValueError("Use an ordinary perspective image")
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.LANCZOS))
        points = [[x * w, y * h] for x, y in _POINTS]
        boxes = [[w * a, h * a, w * (1 - a), h * (1 - a)] for a in _BOX_MARGINS]
        batch = self.processor(
            images=rgb, input_points=[points], input_boxes=[boxes], return_tensors="pt"
        )
        with torch.inference_mode():
            embedding = self.model.get_image_embeddings(batch.pixel_values.to(self.device))
            click = self.model(
                image_embeddings=embedding,
                input_points=batch.input_points.reshape(1, -1, 1, 2).to(self.device),
                multimask_output=True,
            )
            box = self.model(
                image_embeddings=embedding,
                input_boxes=batch.input_boxes.to(self.device),
                multimask_output=True,
            )
            quality = (
                torch.cat((click.iou_scores, box.iou_scores), dim=1)
                .flatten()
                .cpu()
                .numpy()
                .astype(float)
            )
            if not np.isfinite(quality).all():
                raise ValueError("Invalid mask confidence")
            logits = torch.cat((click.pred_masks, box.pred_masks), dim=1)
            masks = []
            for chunk in logits.split(5, dim=1):
                binary = self.processor.image_processor.post_process_masks(
                    chunk, batch.original_sizes, batch.reshaped_input_sizes
                )[0]
                masks.append(binary.flatten(0, 1).cpu().numpy())
            masks = np.concatenate(masks)
        return _Candidates(np.packbits(masks, axis=2), w, _rank(masks, quality))

    def __call__(self, views, alignment):
        """Select the foreground across views. No category, manual clicks or reference masks."""
        views = tuple(views)
        if not 3 <= len(views) <= 32 or len(views) != len(alignment.poses):
            raise ValueError("Expected 3 to 32 views and their matching camera poses")
        candidates = [self._candidates(view.rgb) for view in views]
        return _select(views, alignment, candidates, recover=self.recover)


@dataclass(frozen=True)
class ObjectMasks:
    """One mask per input. Use only the retained indices when fusing geometry."""

    masks: tuple
    retained: tuple
    agreement: tuple
    recovered: bool = False


def _bounds(previews, poses, k, choices):
    """Fit a center from mask rays using iteratively reweighted least squares."""
    pixels = []
    spans = []
    for (masks, _), j in zip(previews, choices, strict=True):
        mask = masks[j]
        y, x = np.nonzero(mask)
        if not len(x):
            pixels.append(np.asarray(mask.shape[::-1]) * 0.5)
            spans.append([0, 0])
            continue
        lo, hi = np.percentile(np.stack([x, y], 1), [1, 99], axis=0)
        pixels.append((hi + lo) / 2)
        spans.append(hi - lo + 1)
    rotations = poses[:, :3, :3]
    centers = -np.einsum("nji,nj->ni", rotations, poses[:, :3, 3])
    rays = np.column_stack([(np.asarray(pixels) - k[:, 2:]) / k[:, :2], np.ones(len(k))])
    rays = np.einsum("nji,nj->ni", rotations, rays)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    projection = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    weights = np.ones(len(k))
    for _ in range(5):
        weighted = projection * weights[:, None, None]
        if np.linalg.cond(weighted.sum(0)) > 1e4:
            raise ValueError("Insufficient parallax to choose foreground masks")
        center = np.linalg.solve(weighted.sum(0), np.einsum("nij,nj->i", weighted, centers))
        distance = np.linalg.norm(np.einsum("nij,nj->ni", projection, center - centers), axis=1)
        weights = 1 / (1 + (distance / (np.median(distance) * 2 + 1e-9)) ** 2)
    depth = np.einsum("ij,ij->i", rays, center - centers)
    span = np.median(depth * np.max(np.asarray(spans) / k[:, :2], axis=1))
    if not 0 < span < np.inf:
        raise ValueError("No common foreground volume")
    return center, span * 1.65


def _projections(previews, poses, k, choices, bins):
    center, extent = _bounds(previews, poses, k, choices)
    axis = (np.arange(bins) + 0.5) / bins - 0.5
    xyz = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    points = center + xyz * extent
    for (masks, _), pose, calibration in zip(previews, poses, k, strict=True):
        _, h, w = masks.shape
        p = points @ pose[:3, :3].T + pose[:3, 3]
        uv = np.rint(p[:, :2] / p[:, 2:].clip(1e-9) * calibration[:2] + calibration[2:])
        valid = (p[:, 2] > 0) & (uv >= 0).all(1) & (uv < [w, h]).all(1)
        indices = uv[:, 1].clip(0, h - 1) * w + uv[:, 0].clip(0, w - 1)
        yield valid, indices.astype(np.int32)


def _agreement(previews, ranks, projections, bins):
    """Backproject soft silhouette support, then compare candidate masks with its footprint."""
    support = np.zeros(bins**3, dtype=np.float32)
    for (masks, _), rank, (valid, indices) in zip(previews, ranks, projections, strict=True):
        weights = np.exp((rank - rank.max()) / 0.06)
        vote = np.max(masks * weights[:, None, None], axis=0)
        support += vote.ravel()[indices] * valid
    peak = support.max()
    if peak < 2:
        raise ValueError("Fewer than two views support the foreground")
    threshold = min(0.75 * len(previews), max(0.85 * peak, peak - 2.5))
    grid = ndimage.binary_closing((support >= threshold).reshape((bins,) * 3))
    labels, count = ndimage.label(grid)
    if count > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        grid = sizes[labels] >= max(2, sizes.max() * 0.1)
    if grid.sum() < 6:
        raise ValueError("Not enough common foreground to estimate the object")
    scores = []
    for (masks, _), (valid, indices) in zip(previews, projections, strict=True):
        _, h, w = masks.shape
        image = np.zeros(h * w, bool)
        image[indices[grid.ravel() & valid]] = True
        raster = ndimage.binary_dilation(image.reshape(h, w), structure=np.ones((3, 3)))
        projected = ndimage.binary_closing(raster)
        scores.append(
            (masks & projected).sum((1, 2)) / np.maximum(1, (masks | projected).sum((1, 2)))
        )
    return np.stack(scores)


def _choose(views, alignment, candidates):
    poses = np.asarray(alignment.poses, float)
    if poses.shape != (len(views), 4, 4) or not np.isfinite(poses).all():
        raise ValueError("Invalid camera poses")
    previews = [c.preview() for c in candidates]
    k = []
    for view, c, (_, step) in zip(views, candidates, previews, strict=True):
        h, w = view.rgb.shape[:2]
        scale = np.array([c.width / w, c.bits.shape[1] / h] * 2)
        k.append(np.asarray(view.intrinsics) * scale / step)
    bins = 40
    scores = np.stack([c.scores for c in candidates])
    projections = list(_projections(previews, poses, np.stack(k), scores.argmax(1), bins))
    ranks = scores
    for _ in range(2):
        overlap = _agreement(previews, ranks, projections, bins)
        ranks = 0.6 * scores + overlap
    picks = ranks.argmax(1)
    best = overlap[np.arange(len(picks)), picks]
    masks = tuple(
        c.mask(j, v.rgb.shape[:2]) for c, j, v in zip(candidates, picks, views, strict=True)
    )
    threshold = max(0.25, np.median(best) * 0.55)
    retained = tuple(i for i, m in enumerate(masks) if best[i] > threshold and m.sum() >= 32)
    if len(retained) < 3:
        raise ValueError("Fewer than three consistent foreground views")
    return ObjectMasks(masks, retained, tuple(best.tolist()))


def _edge_bonus(view, candidate):
    """Favor compact proposals with visible boundaries in the input image."""
    masks, _ = candidate.preview()
    h, w = masks.shape[1:]
    image = Image.fromarray(view.rgb).resize((w, h), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.float32)
    dx = np.diff(rgb, axis=1, prepend=rgb[:, :1])
    dy = np.diff(rgb, axis=0, prepend=rgb[:1])
    contrast = np.sqrt((dx**2 + dy**2).mean(2))
    # Allow one preview pixel for registration and mask quantization.
    support = ndimage.maximum_filter(contrast, 3).clip(max=90) / 90
    outline = masks & ~ndimage.binary_erosion(masks, structure=np.ones((1, 3, 3)))
    length = outline.sum((1, 2)).clip(1)
    strength = (support * outline).sum((1, 2)) / length
    compact = np.sqrt(4 * np.pi * masks.sum((1, 2))) / length
    return 0.4 * strength + 0.1 * np.minimum(compact, 1)


def _select(views, alignment, candidates, *, recover):
    """Try a second hypothesis only when the initial masks disagree across views."""
    if not recover:
        return _choose(views, alignment, candidates)
    try:
        first = _choose(views, alignment, candidates)
    except ValueError:
        first = None
    if first is not None and np.mean(first.agreement) >= 0.60:
        return first
    reranked = [
        replace(c, scores=c.scores + _edge_bonus(v, c))
        for v, c in zip(views, candidates, strict=True)
    ]
    try:
        retry = _choose(views, alignment, reranked)
    except ValueError:
        if first is None:
            raise
        return first
    # Include rejected views in the comparison so dropping views cannot improve the mean.
    if first is not None and np.mean(retry.agreement) <= np.mean(first.agreement) + 0.03:
        return first
    return replace(retry, recovered=True)

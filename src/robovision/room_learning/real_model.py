"""Object queries and layered metric depth from one RGB feature map."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from .features import GRID
from .scans import S

QUERIES = 12
MIN_CELLS = 24


def targets(ids):
    """Keep the largest visible boxes. Padded rows are never positive targets."""
    result = np.zeros((QUERIES, *GRID), bool)
    labels, counts = np.unique(ids[ids > 0], return_counts=True)
    for slot, i in enumerate(np.argsort(-counts)[:QUERIES]):
        if counts[i] < MIN_CELLS:
            break
        result[slot] = ids == labels[i]
    return result


class SceneDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        width = 128
        self.stem = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, width), nn.GELU())
        self.position = nn.Parameter(torch.randn(1, 24 * 32, width) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, QUERIES, width) * 0.1)
        self.depth_features = nn.Conv2d(1, width, 3, padding=1, stride=2)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    width,
                    4,
                    384,
                    dropout=0.05,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(3)
            ]
        )
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 65))
        self.dense = nn.Sequential(
            nn.Conv2d(width, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, 2, 2),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
        )
        self.geometry = nn.Conv2d(64, 2, 1)
        nn.init.zeros_(self.geometry.weight)
        nn.init.zeros_(self.geometry.bias)

    def forward(self, features, baseline):
        depth = baseline.float()[:, :, S // 2 :: S, S // 2 :: S]
        tokens = self.stem(features.float().flatten(2).transpose(1, 2))
        tokens = (
            tokens + self.position + self.depth_features(depth.log()).flatten(2).transpose(1, 2)
        )
        dense = self.dense(tokens.transpose(1, 2).reshape(-1, 128, 24, 32))
        queries = self.queries.expand(len(tokens), -1, -1)
        for layer in self.blocks:
            queries = layer(queries, tokens)
        values = self.readout(queries)
        logits = (
            (values[:, :, 1:] @ dense.flatten(2) / 8).float().reshape(len(tokens), QUERIES, *GRID)
        )
        delta, gap = self.geometry(dense).float().unbind(1)
        front = depth[:, 0] * torch.exp(0.7 * delta.tanh())
        rear = front + 0.2 + F.softplus(gap)
        return values[:, :, 0].float(), logits, front, rear


def loss(predictions, masks, depth, rear):
    score, logits, front, back = predictions
    valid = (depth > 0).float().flatten(1)[:, None]
    prob = logits.flatten(2).sigmoid() * valid
    truth = masks.float().flatten(2)
    size = truth.sum(-1)
    dice = (2 * (prob @ truth.transpose(1, 2)) + 1) / (
        prob.sum(-1, keepdim=True) + size[:, None] + 1
    )
    costs = (1 - dice - 0.2 * score.sigmoid()[:, :, None]).detach().cpu().numpy()
    counts = (size > 0).sum(1).tolist()
    batch, queries, cols = [], [], []
    for i, n in enumerate(counts):
        row, col = linear_sum_assignment(costs[i, :, :n])
        batch.extend([i] * n)
        queries.extend(row)
        cols.extend(col)
    active = torch.zeros_like(score)
    segmentation = score.new_zeros(())
    if batch:
        active[batch, queries] = 1
        cell = F.binary_cross_entropy_with_logits(
            logits[batch, queries], masks[batch, cols].float(), reduction="none"
        )
        segmentation = 1 - dice[batch, queries, cols].mean() + (cell * (depth[batch] > 0)).mean()
    presence = F.binary_cross_entropy_with_logits(score, active, pos_weight=score.new_tensor(2.0))

    def error(output, goal):
        keep = goal > 0
        return (
            (output.log() - goal.clamp_min(0.1).log()).abs() * keep
        ).sum() / keep.sum().clamp_min(1)

    return presence + 2 * segmentation + 3 * error(front, depth) + error(back, rear)


def instances(score, logits):
    weights = score.sigmoid()
    masks = logits.sigmoid()
    confidence = weights[:, :, None, None] * masks
    ids = confidence.argmax(1)
    accepted = (weights > 0.5)[:, :, None, None] & (masks > 0.5)
    visible = F.one_hot(ids, QUERIES).permute(0, 3, 1, 2).bool() & accepted
    visible &= visible.sum((2, 3), keepdim=True) >= MIN_CELLS
    return torch.where(visible.any(1), ids + 1, 0)

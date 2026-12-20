"""Single RGB tensor to a set of independent solids. All weights start random."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .camera import projection
from .rooms import KINDS, PALETTE, POSITIONS, SHAPE, SIZE, STRIDE, WIDTH, Room


def conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.block = nn.Sequential(conv(n, n), conv(n, n))

    def forward(self, x):
        return x + self.block(x)


class RoomModel(nn.Module):
    def __init__(self):
        super().__init__()
        grid = torch.tensor(projection(), dtype=torch.float32)
        h, w, z, _ = grid.shape
        self.register_buffer("grid", grid.reshape(1, h, w * z, 2))
        self.image = nn.Sequential(
            conv(3, 24, 2),
            conv(24, 48, 2),
            Residual(48),
            conv(48, 64, 2),
            Residual(64),
            conv(64, 48),
        )
        self.lift = nn.Sequential(conv(48 * z, 128), Residual(128), Residual(128), Residual(128))
        self.position = nn.Parameter(torch.randn(1, len(POSITIONS), 128) * 0.02)
        self.context = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    128, 4, 256, 0.05, "gelu", batch_first=True, norm_first=True
                )
                for _ in range(2)
            ],
            nn.LayerNorm(128),
        )
        self.presence = nn.Linear(128, 1)
        self.kind = nn.Linear(128, len(KINDS) - 1)
        self.color = nn.Linear(128, len(PALETTE))
        self.shape = nn.Sequential(nn.Linear(128, 384), nn.SiLU(), nn.Linear(384, math.prod(SHAPE)))

    def encode(self, rgb):
        image = self.image(rgb.permute(0, 3, 1, 2).float() / 127.5 - 1)
        b, c = image.shape[:2]
        lifted = F.grid_sample(image.float(), self.grid.expand(b, -1, -1, -1), align_corners=False)
        h, w = self.grid.shape[1], SIZE[0] // STRIDE + 1
        planes = lifted.reshape(b, c, h, w, -1).permute(0, 1, 4, 2, 3).reshape(b, -1, h, w)
        margin = WIDTH // 2 // STRIDE
        tokens = self.lift(planes)[:, :, margin:-margin, margin:-margin].flatten(2).transpose(1, 2)
        tokens = self.context(tokens + self.position)
        return tokens, self.presence(tokens).squeeze(-1)

    def loss(self, rgb, indices, kinds, colors, solids):
        tokens, scores = self.encode(rgb)
        batch, item = torch.where(kinds > 0)
        pos = indices[batch, item]
        target = torch.zeros_like(scores)
        target[batch, pos] = 1
        focal = (target - scores.sigmoid()).square()
        detection = (
            F.binary_cross_entropy_with_logits(scores, target, reduction="none") * focal
        ).sum() / len(pos)
        active = tokens[batch, pos]
        category = F.cross_entropy(self.kind(active), kinds[batch, item] - 1)
        paint = F.cross_entropy(self.color(active), colors[batch, item])
        logits = self.shape(active).float()
        goal = solids[batch, item].flatten(1).float()
        bce = F.binary_cross_entropy_with_logits(logits, goal)
        prob = logits.sigmoid()
        dice = 1 - (2 * (prob * goal).sum(-1) / (prob + goal).sum(-1)).mean()
        return detection + 0.35 * (category + paint) + 4 * bce + 2 * dice

    @torch.no_grad()
    def predict(self, images, threshold=0.5):
        tokens, scores = self.encode(images)
        batch, pos = torch.where(scores.sigmoid() >= threshold)
        active = tokens[batch, pos]
        kinds = self.kind(active).argmax(-1) + 1
        colors = self.color(active).argmax(-1)
        solids = self.shape(active).view(-1, *SHAPE) > 0
        result = []
        for i in range(len(images)):
            keep = (batch == i) & solids.flatten(1).any(1)
            result.append(
                Room(
                    solids[keep].cpu().numpy(),
                    kinds[keep].cpu().numpy(),
                    colors[keep].cpu().numpy(),
                    np.asarray(POSITIONS)[pos[keep].cpu().numpy()],
                )
            )
        return result

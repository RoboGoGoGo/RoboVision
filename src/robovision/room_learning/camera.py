"""Perspective ray traversal of labeled solids, with cutaway room backgrounds."""

from functools import lru_cache

import numpy as np
from numba import njit

from .rooms import PALETTE, SIZE, STRIDE

RES = 320


@lru_cache
def camera(reverse=False):
    eye = np.array([62.0, 78.0, 49.0] if reverse else [27.0, -53.0, 49.0])
    forward = np.array([27.0, 18.0, 6.0]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return eye, np.stack([right, -up, forward]), RES * 1.08


def projection():
    """Sample image features at multiple heights over each floor location."""
    eye, basis, focal = camera()
    yy, xx, zz = np.mgrid[0 : SIZE[1] + 1 : STRIDE, 0 : SIZE[0] + 1 : STRIDE, 1 : SIZE[2] : 3]
    xyz = (np.stack([xx, yy, zz], -1) - eye) @ basis.T
    return xyz[..., :2] / xyz[..., 2:] * (2 * focal / RES)


@lru_cache
def rays(reverse):
    eye, basis, focal = camera(reverse)
    yy, xx = np.mgrid[:RES, :RES] + 0.5 - RES / 2
    directions = np.stack([xx / focal, yy / focal, np.ones_like(xx)], -1) @ basis
    # Slab intersection gives the first cell of each ray inside the room.
    near, far = -eye / directions, (SIZE - eye) / directions
    entry = np.minimum(near, far).max(-1)
    valid = entry < np.maximum(near, far).min(-1)
    start = eye + directions * (entry[..., None] + 1e-6)
    return start, 1 / directions, valid


@njit(cache=True)
def _cast(grid, palette, start, inv, valid, reverse):
    rgb = np.full((RES, RES, 3), 246, np.uint8)
    visible = np.zeros_like(grid)
    # A hit index also lets us score foreground without credit for the shell.
    ids = np.zeros((RES, RES), np.int32)
    w, d, h = grid.shape
    for i in range(RES):
        for j in range(RES):
            if not valid[i, j]:
                continue
            x, y, z = start[i, j]
            a, b, c = inv[i, j]
            u, v, t = int(x), int(y), int(z)
            du, dv, dt = (1 if a > 0 else -1), (1 if b > 0 else -1), (1 if c > 0 else -1)
            tx = (u + (du > 0) - x) * a
            ty = (v + (dv > 0) - y) * b
            tz = (t + (dt > 0) - z) * c
            light = 1.0
            while 0 <= u < w and 0 <= v < d and 0 <= t < h:
                label = grid[u, v, t]
                if label:
                    visible[u, v, t] = 1
                    ids[i, j] = label
                    for k in range(3):
                        rgb[i, j, k] = int(palette[label - 1, k] * light)
                    break
                if tx < ty and tx < tz:
                    tx += abs(a)
                    u += du
                    light = 0.68
                elif ty < tz:
                    ty += abs(b)
                    v += dv
                    light = 0.84
                else:
                    tz += abs(c)
                    t += dt
                    light = 1.0
            if t < 0:
                rgb[i, j, :] = (182, 159, 132)
            elif v >= d or (reverse and v < 0):
                rgb[i, j, :] = (233, 228, 216)
            elif u < 0:
                rgb[i, j, :] = (211, 210, 206)
    return rgb, visible.astype(np.bool_), ids


def render(room, reverse=False):
    return _cast(room.volume(), PALETTE, *rays(reverse), reverse)

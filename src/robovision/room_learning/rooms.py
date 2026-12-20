"""Procedural supervision and mesh decoding. Axes are right, back, up."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

CELL = 0.1
WIDTH, HEIGHT = 18, 20
SHAPE = (WIDTH, WIDTH, HEIGHT)
STRIDE = 3
MAX_OBJECTS = 7
SIZE = (3 * WIDTH, 2 * WIDTH, HEIGHT)
KINDS = ("empty", "sofa", "chair", "table", "bookcase", "bed", "dresser")
PALETTE = np.array(
    [(191, 74, 51), (38, 132, 124), (62, 104, 172), (219, 155, 60), (144, 90, 154), (113, 139, 62)],
    dtype=np.uint8,
)


POSITIONS = [
    (x, y)
    for y in range(0, SIZE[1] - WIDTH + 1, STRIDE)
    for x in range(0, SIZE[0] - WIDTH + 1, STRIDE)
]


@dataclass
class Room:
    solids: np.ndarray
    kinds: np.ndarray
    colors: np.ndarray
    positions: np.ndarray

    def volume(self):
        grid = np.zeros(SIZE, dtype=np.uint8)
        for i, (x, y) in enumerate(self.positions):
            grid[x : x + WIDTH, y : y + WIDTH][self.solids[i]] = 1 + self.colors[i]
        return grid


def furniture(rng, kind):
    """Sample metric parts. Only the training data generator needs these rules."""
    body = np.zeros(SHAPE, dtype=bool)
    if kind == 0:
        return body
    w, d = [(15, 8), (7, 7), (13, 9), (12, 5), (12, 16), (12, 6)][kind - 1]
    w += rng.integers(-1, 2)
    d += rng.integers(-1, 2)
    x, y = (WIDTH - w) // 2, (WIDTH - d) // 2
    a = body[x : x + w, y : y + d]
    if kind in (1, 2, 3, 5):
        top = {1: 5, 2: 5, 3: 8, 5: 4}[kind] + rng.integers(0, 2)
        thick = 2 if kind in (1, 5) else 1
        leg = 2 if kind == 1 else 1
        for i in (0, w - leg):
            for j in (0, d - leg):
                a[i : i + leg, j : j + leg, :top] = True
        a[:, :, top - thick : top] = True
        if kind != 3:
            a[:, -thick:, top : top + 5] = True
        if kind == 1:
            a[:2, :, top : top + 3] = a[-2:, :, top : top + 3] = True
        elif kind == 5:
            a[1:-1, -6:-2, top : top + 1] = True
    elif kind == 4:
        h = rng.integers(16, HEIGHT + 1)
        a[:, -1, :h] = a[0, :, :h] = a[-1, :, :h] = True
        a[:, :, :h:4] = a[:, :, h - 1] = True
    else:
        h = rng.integers(9, 13)
        a[:, 1:, :h] = True
        a[2:-2, 0, 1:h:3] = True
    return np.rot90(body, rng.choice([0, 0, 0, 1, -1]))


def sample(seed):
    rng = np.random.default_rng(seed)
    target = rng.integers(3, MAX_OBJECTS + 1)
    solids, kinds, positions = [], [], []
    taken = np.zeros(SIZE[:2], bool)
    for _ in range(32):
        kind = rng.integers(1, len(KINDS))
        body = furniture(rng, kind)
        footprint = body.any(-1)
        for pos in rng.permutation(len(POSITIONS)):
            x, y = POSITIONS[pos]
            if (taken[x : x + WIDTH, y : y + WIDTH] & footprint).any():
                continue
            taken[x : x + WIDTH, y : y + WIDTH] |= footprint
            solids.append(body)
            kinds.append(kind)
            positions.append((x, y))
            break
        if len(solids) == target:
            break
    return Room(
        np.stack(solids),
        np.asarray(kinds),
        rng.integers(0, len(PALETTE), size=len(kinds)),
        np.asarray(positions),
    )


def mesh(solid, color):
    """Extract only the exposed faces of the learned grid, including cavities."""
    import trimesh

    grid = np.pad(solid, 1)
    vertices, faces = [], []
    start = 0
    for axis in range(3):
        normal, u, v = np.roll(np.eye(3, dtype=int), -axis, axis=0)
        for sign in (-1, 1):
            exposed = grid & ~np.roll(grid, -sign, axis=axis)
            origin = np.argwhere(exposed) - 1 + (normal if sign == 1 else 0)
            corners = origin[:, None, :] + np.stack([0 * u, u, u + v, v])
            vertices.append(corners.reshape(-1, 3))
            tri = np.array([[0, 1, 2], [0, 2, 3]])[:, ::sign]
            faces.append((start + 4 * np.arange(len(origin))[:, None, None] + tri).reshape(-1, 3))
            start += len(origin) * 4
    result = trimesh.Trimesh(np.vstack(vertices) * CELL, np.vstack(faces))
    result.visual.face_colors = [*color, 255]
    return result


def export(room: Room, path: Path, assets: Path | None = None):
    import trimesh

    scene = trimesh.Scene()
    up = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])

    def add(name, geometry, offset):
        transform = up @ trimesh.transformations.translation_matrix(np.asarray(offset) * CELL)
        scene.add_geometry(geometry, geom_name=name, node_name=name, transform=transform)

    for i, (x, y) in enumerate(room.positions):
        if room.solids[i].any():
            name = KINDS[room.kinds[i]] if room.kinds[i] else "unknown"
            geometry = mesh(room.solids[i], PALETTE[room.colors[i]])
            center = np.array([WIDTH / 2, WIDTH / 2, 0])
            geometry.apply_translation(-center * CELL)
            add(f"{name}-{i}", geometry, center + (x, y, 0))
            if assets is not None:
                assets.mkdir(parents=True, exist_ok=True)
                geometry.copy().apply_transform(up).export(str(assets / f"{name}-{i}.glb"))
    for name, extent, center, color in shell():
        box = trimesh.creation.box(np.asarray(extent) * CELL)
        box.visual.face_colors = [*color, 255]
        add(name, box, center)
    scene.export(str(path))


def shell():
    w, d, h = SIZE
    return [
        ("floor", (w, d, 1), (w / 2, d / 2, -0.5), (182, 159, 132)),
        ("back", (w, 1, h), (w / 2, d + 0.5, h / 2), (233, 228, 216)),
        ("left", (1, d, h), (-0.5, d / 2, h / 2), (211, 210, 206)),
    ]

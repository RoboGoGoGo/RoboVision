"""One compound collision body per learned instance, in glTF Y-up metres."""

import json
from dataclasses import replace
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from .camera import _cast, rays
from .rooms import CELL, KINDS, PALETTE, SIZE, WIDTH, shell

# Nominal kg per furniture class. No weighing or visual material supervision.
MASS = {"sofa": 45, "chair": 7, "table": 22, "bookcase": 35, "bed": 40, "dresser": 30}


def partition(solid):
    """Cover occupied cells exactly once, preserving spaces under seats and tables."""
    remaining = solid.copy()
    for origin in np.argwhere(solid):
        if not remaining[tuple(origin)]:
            continue
        end = origin + 1
        for axis in range(3):
            while end[axis] < solid.shape[axis]:
                layer = [slice(a, b) for a, b in zip(origin, end, strict=True)]
                layer[axis] = end[axis]
                if not remaining[tuple(layer)].all():
                    break
                end[axis] += 1
        remaining[tuple(slice(a, b) for a, b in zip(origin, end, strict=True))] = False
        yield origin, end


def xyz(point):
    x, y, z = point
    return np.round(np.array([x, z, -float(y)]) * CELL, 6).tolist()


def box(center, extent):
    return {"center": xyz(center), "size": np.abs(xyz(extent)).tolist()}


def separate(room):
    """Resolve penetrations with the smallest available planar shifts up to 30 cm.

    Recheck all bodies after each move. Keep unsolved bodies in the scene.
    """
    poses = room.positions.copy()
    counts = np.zeros(SIZE, np.int16)

    def region(x, y):
        return counts[x : x + WIDTH, y : y + WIDTH]

    for i, pos in enumerate(poses):
        region(*pos)[:] += room.solids[i]
    moved = set()
    while counts.max() > 1:
        best = None
        for i, (x, y) in enumerate(poses):
            solid = room.solids[i]
            if i in moved or not (region(x, y)[solid] > 1).any():
                continue
            region(x, y)[:] -= solid
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    dist = dx * dx + dy * dy
                    u, v = x + dx, y + dy
                    if dist > 9 or (best and dist >= best[0]):
                        continue
                    if not (0 <= u <= SIZE[0] - WIDTH and 0 <= v <= SIZE[1] - WIDTH):
                        continue
                    if not region(u, v)[solid].any():
                        best = dist, i, u, v
            region(x, y)[:] += solid
        if best is None:
            break
        _, i, u, v = best
        region(*poses[i])[:] -= room.solids[i]
        poses[i] = u, v
        region(u, v)[:] += room.solids[i]
        moved.add(i)
    return replace(room, positions=poses)


def write_physics(room, output, source=None):
    bodies = []
    for name, size, center, color in shell():
        bodies.append(
            {
                "name": name,
                "role": "fixed",
                "rgb": list(color),
                "position": xyz(center),
                "friction": 0.6,
                "boxes": [box((0, 0, 0), size)],
            }
        )
    labels = np.zeros(SIZE, np.uint8)
    pivot = np.array([WIDTH / 2, WIDTH / 2, 0])
    for i, (x, y) in enumerate(room.positions):
        solid = room.solids[i]
        kind = KINDS[room.kinds[i]]
        name = f"{kind}-{i}"
        boxes = [box((a + b) / 2 - pivot, b - a) for a, b in partition(solid)]
        if not boxes:
            continue
        labels[x : x + WIDTH, y : y + WIDTH][solid] = i + 1
        bodies.append(
            {
                "name": name,
                "instance": i + 1,
                "role": "dynamic",
                "category": kind,
                "rgb": PALETTE[room.colors[i]].tolist(),
                "visual": f"assets/{name}.glb",
                "position": xyz(pivot + (x, y, 0)),
                "predicted_position": xyz(pivot + (*source.positions[i], 0))
                if source is not None
                else xyz(pivot + (x, y, 0)),
                "support": "floor",
                "mass_kg": MASS[kind],
                "friction": 0.55,
                "boxes": boxes,
            }
        )
    # Project the decoded instances. This is a prediction, never a target mask.
    _, _, mask = _cast(labels, np.zeros((len(room.solids), 3), np.uint8), *rays(False), False)
    Image.fromarray(mask.astype(np.uint8)).save(output / "instances.png")
    spec = {
        "schema": "robovision/segmented-physics/1",
        "up": "Y",
        "units": "metres",
        "gravity": [0, -9.81, 0],
        "visual": "room.glb",
        "instances": "instances.png",
        "extra_occupied_cells": int(room.solids.sum() - np.count_nonzero(labels)),
        "assumptions": [
            "fixed cutaway shell and camera",
            "nominal category mass",
            "uniform density per body",
            "assumed friction and floor support",
        ],
        "bodies": bodies,
    }
    (output / "physics.json").write_text(json.dumps(spec, indent=2) + "\n")
    write_mjcf(spec, output / "room.xml")


def write_mjcf(spec, path):
    """Export the same disjoint solids as Z-up contact geoms; no mesh assets needed."""

    def vector(values):
        return " ".join(format(x, ".8g") for x in values)

    def z_up(position):
        x, y, z = position
        return vector((x, -z, y))

    root = ET.Element("mujoco", model="RoboVision")
    ET.SubElement(root, "option", gravity=z_up(spec["gravity"]), timestep="0.002")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="2.7 1.8 5", dir="0 0 -1")
    for part in spec["bodies"]:
        node = ET.SubElement(world, "body", name=part["name"], pos=z_up(part["position"]))
        movable = part["role"] == "dynamic"
        if movable:
            ET.SubElement(node, "freejoint")
        volume = sum(np.prod(b["size"]) for b in part["boxes"])
        for box in part["boxes"]:
            x, y, z = box["size"]
            ET.SubElement(
                node,
                "geom",
                type="box",
                pos=z_up(box["center"]),
                size=vector((x / 2, z / 2, y / 2)),
                friction=vector((part["friction"], 0.005, 0.0001)),
                density=str(part.get("mass_kg", 0) / volume),
                rgba=vector([*(np.array(part["rgb"]) / 255), 1]),
            )
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8")


def settle(path):
    """Track every movable body's worst displacement at 100 ms intervals for 5 s."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = np.flatnonzero(model.body_dofnum)
    start = data.xpos[ids].copy()
    worst = np.zeros(len(ids))
    for _ in range(50):
        mujoco.mj_step(model, data, nstep=50)
        worst = np.maximum(worst, np.linalg.norm(data.xpos[ids] - start, axis=1))
    return {model.body(i).name: float(d) for i, d in zip(ids, worst, strict=True)}

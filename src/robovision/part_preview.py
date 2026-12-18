"""Portable, self-contained glTF previews of discovered controls and observed motion."""

import json
import struct
from io import BytesIO

import numpy as np
from PIL import Image

from .face_capture import Face
from .response import Response, normalized_inputs


def _basis(axis):
    """A right-handed frame ending with this positive local axis."""
    return np.roll(np.eye(3), -(axis + 1), axis=0)


def _box(size):
    """Triangle positions, normals and face index (negative X to positive Z)."""
    half = np.asarray(size) / 2
    for axis in range(3):
        u, v, n = _basis(axis)
        for sign in (-1, 1):
            normal = sign * n
            p = (
                normal
                + np.array([-1, 1, 1, -1])[:, None] * u
                + np.array([-1, -1, 1, 1])[:, None] * v * sign
            )
            vertices = (p * half)[[0, 1, 2, 2, 3, 0]]
            yield vertices, np.tile(normal, (6, 1)), 2 * axis + int(sign > 0)


def _cylinder(size, axis):
    u, v, n = _basis(axis)
    radius = size[(axis + 1) % 3] / 2
    dz = n * (size[axis] / 2)
    angles = np.linspace(0, 2 * np.pi, 33)
    rim = np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v
    a, b = rim[:-1], rim[1:]
    edge = np.stack([a, b, b, b, a, a], axis=1)
    vertices = edge * radius + np.array([-1, -1, 1, 1, 1, -1])[:, None] * dz
    yield vertices.reshape(-1, 3), edge.reshape(-1, 3), None
    for sign in (-1, 1):
        points = np.stack([np.zeros_like(a), a, b], axis=1) * radius + sign * dz
        if sign < 0:
            points = points[:, ::-1]
        yield points.reshape(-1, 3), np.tile(sign * n, (len(a) * 3, 1)), 2 * axis + int(sign > 0)


def _surface(part):
    if part.round_axis:
        return _cylinder(part.size, "xyz".index(part.round_axis))
    return _box(part.size)


def _chunk(tag, payload, pad):
    data = payload + pad * ((-len(payload)) % 4)
    return struct.pack("<I4s", len(data), tag) + data


def surface_uv(face, points):
    a, b = face.side
    return np.column_stack(
        (
            (points[:, a] - face.bounds[0, a]) / face.span[a],
            (face.bounds[1, b] - points[:, b]) / face.span[b],
        )
    ).clip(0, 1)


def on_front(part, face, spec):
    """Do not project button text onto the rear of its socket or a hidden wall."""
    if not part.visible or not part.collision or part.round_axis:
        return False
    row = spec["controls"].get(part.link, {})
    depth = spec.get("panel_m", face.front)
    if row.get("kind") == "hinge":
        depth = row["hinge"]["surface_m"]
    else:
        depth = row.get("surface_m", depth)
    position = part.center[face.normal] + face.sign * part.half[face.normal]
    return abs(position - depth) < 1e-6


class _Preview:
    def __init__(self):
        self.payload = bytearray()
        self.doc = {
            "asset": {"version": "2.0", "generator": "RoboVision"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [
                {"name": "Fixture", "rotation": [-(0.5**0.5), 0.0, 0.0, 0.5**0.5], "children": []}
            ],
            "meshes": [],
            "materials": [],
            "accessors": [],
            "bufferViews": [],
        }
        self.animation = {"name": "Demonstration", "channels": [], "samplers": []}
        self.materials = {}
        self.atlas = None

    def texture(self, image, face, spec):
        data = BytesIO()
        Image.fromarray(image).save(data, format="PNG")
        self.doc["images"] = [{"bufferView": self.view(data.getvalue()), "mimeType": "image/png"}]
        self.doc["samplers"] = [{"wrapS": 33071, "wrapT": 33071}]
        self.doc["textures"] = [{"source": 0, "sampler": 0}]
        material = self.add(
            "materials",
            {
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.85,
                }
            },
        )
        self.atlas = face, spec, material

    def add(self, kind, row):
        index = len(self.doc[kind])
        self.doc[kind].append(row)
        return index

    def view(self, raw):
        self.payload.extend(b"\0" * ((-len(self.payload)) % 4))
        start = len(self.payload)
        self.payload.extend(raw)
        return self.add("bufferViews", {"buffer": 0, "byteOffset": start, "byteLength": len(raw)})

    def array(self, values, *, limits=False):
        values = np.ascontiguousarray(values, dtype="<f4").reshape(len(values), -1)
        if not np.isfinite(values).all():
            raise ValueError("Preview needs finite vertices, times and positions")
        row = {
            "componentType": 5126,
            "count": len(values),
            "type": ("SCALAR", "VEC2", "VEC3", "VEC4")[values.shape[1] - 1],
        }
        if limits:
            row.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        row["bufferView"] = self.view(values.tobytes())
        return self.add("accessors", row)

    def node(self, parent, name, **values):
        index = self.add("nodes", {"name": name, **values})
        self.doc["nodes"][parent].setdefault("children", []).append(index)
        return index

    def channel(self, node, path, values, *, step=False):
        samplers = self.animation["samplers"]
        self.animation["channels"].append(
            {"target": {"node": node, "path": path}, "sampler": len(samplers)}
        )
        samplers.append(
            {
                "input": self.clock,
                "output": self.array(values),
                "interpolation": "STEP" if step else "LINEAR",
            }
        )

    def material(self, finish):
        if finish not in self.materials:
            rgb = ((np.asarray(finish.rgb) / 255.0) ** 2.2).tolist()
            self.materials[finish] = self.add(
                "materials",
                {
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [*rgb, 1.0],
                        "metallicFactor": float(finish.metal),
                        "roughnessFactor": float(finish.roughness),
                    }
                },
            )
        return self.materials[finish]

    def primitive(self, points, normals, material):
        attributes = {"POSITION": self.array(points, limits=True), "NORMAL": self.array(normals)}
        return {"attributes": attributes, "material": material}

    def part(self, part, parent, pivot):
        surfaces = list(_surface(part))
        primitives = []
        if self.atlas is not None:
            face, spec, material = self.atlas
            if on_front(part, face, spec):
                side = 2 * face.normal + int(face.sign > 0)
                points, normals, _ = surfaces.pop(side)
                front = self.primitive(points, normals, material)
                front["attributes"]["TEXCOORD_0"] = self.array(
                    surface_uv(face, points + part.center)
                )
                primitives.append(front)
        points, normals, _ = zip(*surfaces, strict=True)
        primitives.append(
            self.primitive(np.vstack(points), np.vstack(normals), self.material(part.finish))
        )
        mesh = self.add("meshes", {"primitives": primitives})
        return self.node(
            parent, part.name, mesh=mesh, translation=(np.asarray(part.center) - pivot).tolist()
        )

    def finish(self):
        self.doc["buffers"] = [{"byteLength": len(self.payload)}]
        if self.animation["channels"]:
            self.doc["animations"] = [self.animation]
        document = json.dumps(self.doc, separators=(",", ":"), allow_nan=False).encode()
        chunks = _chunk(b"JSON", document, b" ") + _chunk(b"BIN\0", self.payload, b"\0")
        return struct.pack("<4sII", b"glTF", 2, len(chunks) + 12) + chunks


def _motion(out, joint, positions):
    pivot = np.asarray(joint.pivot or (0.0, 0.0, 0.0))
    node = out.node(
        0, "link_" + joint.name, translation=pivot.tolist(), extras={"joint": joint.name}
    )
    q = np.asarray(positions, float)
    # Keep a link static when an occlusion prevents reliable continuous playback.
    if np.isfinite(q).all():
        if joint.pivot is None:
            out.channel(node, "translation", q[:, None] * joint.axis)
        else:
            rotation = np.column_stack((np.sin(q[:, None] / 2) * joint.axis, np.cos(q / 2)))
            out.channel(node, "rotation", rotation)
    return node, pivot


def _outputs(out, model, spec, face):
    from dataclasses import replace

    if "responses" not in spec:
        return
    parts = {p.name: p for p in model.parts}
    history = normalized_inputs(spec["controls"])
    for name, row in sorted(spec["responses"]["outputs"].items()):
        part = parts[name]
        rule = Response(**row["rule"])
        level = rule.run(history)
        finish = replace(part.finish, rgb=tuple(row["active_rgb"]))
        front = replace(
            part,
            name="lit_" + name,
            finish=finish,
            center=tuple(part.center + 0.0003 * face.outward),
        )
        node = out.part(front, 0, np.zeros(3))
        # Core glTF can animate transforms portably. Show proportional
        # brightness as the width of a bar over the inactive plate.
        scale = np.ones((len(level), 3))
        scale[:, face.side[0]] = level
        out.doc["nodes"][node]["scale"] = scale[0].tolist()
        out.channel(node, "scale", scale, step=rule.kind != "proportional")


def preview_glb(discovery, *, fps=30):
    """Encode observed poses with link pivots in metres. Physics stays in the GGG."""
    if discovery.node is None or not 0 < fps < np.inf:
        raise ValueError("Need observed controls and a positive playback rate")
    model = discovery.node.place.asset
    report = discovery.report
    spec = discovery.plan["objects"][discovery.node.name]
    face = Face(np.array(report["bounds_m"]), spec["face"], tuple(report["face_grid_hw"]))
    out = _Preview()
    if discovery.texture is not None:
        out.texture(discovery.texture, face, spec)
    times = np.asarray(report.get("time_s", np.arange(report["frames"]) / fps), float)
    times = (times - times[0]).astype("f4")
    if np.any(np.diff(times) <= 0):
        raise ValueError("Preview needs increasing observation times")
    out.clock = out.array(times, limits=True)
    groups = {"fixed": (0, np.zeros(3))}
    for joint in model.joints:
        groups[joint.name] = _motion(out, joint, spec["controls"][joint.name]["positions"])
    for part in model.parts:
        if part.visible:
            out.part(part, *groups[part.link])
    _outputs(out, model, spec, face)
    return out.finish()

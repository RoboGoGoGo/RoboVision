"""Assemble a reviewed, metric room description into an editable GLB and RoboPhysics scene."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import roboassets as ra
import trimesh as tm
from PIL import Image
from scipy.spatial.transform import Rotation

from .room_learning.page import assembly_page

# The plan is right-handed XYZ with Z up. Only the export boundary uses glTF Y up.
GLTF = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])


def vector(v):
    a = np.asarray(v, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("Expected three finite numbers")
    return a


def linear(color):
    if not re.fullmatch("[0-9a-fA-F]{6}", color):
        raise ValueError("Use six hexadecimal digits for a color")
    return (np.array(list(bytes.fromhex(color))) / 255) ** 2.2


def expand(objects):
    for row in objects:
        if "repeat" not in row:
            yield row
            continue
        repeat = row["repeat"]
        key = "center" if "center" in row else "xy"
        delta = np.asarray(repeat["delta"])
        if delta.shape != np.shape(row[key]) or not 1 <= repeat["count"] <= 500:
            raise ValueError("Invalid repeated placement")
        for i in range(repeat["count"]):
            instance = dict(row, id=f"{row['id']}_{i + 1:02d}")
            instance[key] = row[key] + i * delta
            if palette := repeat.get("palette"):
                instance["color"] = palette[i % len(palette)]
            yield instance


def catalog_parts(name, path):
    """Keep the catalog's beveled surfaces, in its rest pose, with identifiable parts."""
    asset = ra.load(name)
    ra.export(asset, path)
    scene = tm.load_scene(path, process=False)
    result = {}
    for part in asset.parts:
        if not part.visible:
            continue
        pose, geom = scene.graph[part.name]
        mesh = scene.geometry[geom].copy()
        mesh.apply_transform(pose)
        mesh.apply_transform(tm.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        result[part.name] = (mesh, (np.array(part.finish.rgb) / 255) ** 2.2)
    return result


def furniture(row, parts):
    include = set(row.get("include", parts))
    exclude = set(row.get("exclude", []))
    if (include | exclude) - parts.keys() or not include - exclude:
        raise ValueError(f"Unknown or empty parts in {row['id']}")
    meshes = []
    colors = []
    for name, (mesh, color) in parts.items():
        if name not in include - exclude:
            continue
        overrides = row.get("colors", {})
        paint = overrides.get(name, row.get("color"))
        if paint:
            color = linear(paint)
        meshes.append(mesh)
        colors.append(np.tile(color, (len(mesh.vertices), 1)))
    bounds = np.array([m.bounds for m in meshes])
    low, high = bounds[:, 0].min(0), bounds[:, 1].max(0)
    origin = (low + high) / 2
    size = vector(row.get("size", high - low))
    if np.min(size) <= 0 or np.min(high - low) <= 0:
        raise ValueError(f"Invalid dimensions for {row['id']}")
    scale = size / (high - low)
    # Pack a single selectable mesh per instance, including multipart furniture.
    triangles = []
    start = 0
    for m in meshes:
        triangles.append(m.faces + start)
        start += len(m.vertices)
    mesh = tm.Trimesh(
        (np.vstack([m.vertices for m in meshes]) - origin) * scale,
        np.vstack(triangles),
        process=False,
    )
    normals = np.vstack([m.vertex_normals for m in meshes]) / scale
    mesh.vertex_normals = normals / np.maximum(
        np.linalg.norm(normals, axis=1, keepdims=True), 1e-10
    )
    mesh.visual.vertex_colors = np.rint(np.vstack(colors) * 255).astype(np.uint8)
    boxes = [((b.mean(0) - origin) * scale, (b[1] - b[0]) * scale) for b in bounds]
    if row.get("collider") == "bounds":
        boxes = [(np.zeros(3), size)]
    return mesh, size, boxes


def texture(style, color):
    """Small seamless material swatches. No source photograph is projected onto the room."""
    y, x = np.mgrid[:256, :256] / 256
    rng = np.random.default_rng(17)
    if style == "oak":
        grain = (
            2
            * np.pi
            * (38 * y + 0.4 * np.sin(2 * np.pi * x) + 0.23 * np.cos(6 * np.pi * x + 18 * np.pi * y))
        )
        value = 1 + 0.034 * np.sin(grain) + 0.016 * np.sin(3 * grain) + 0.03 * np.cos(2 * np.pi * y)
    elif style == "cloth":
        value = 1 + 0.05 * np.sin(2 * np.pi * x * 48) * np.sin(2 * np.pi * y * 48)
    elif style == "rug":
        r = abs(x - 0.5) + abs(y - 0.5)
        value = np.where((abs(r - 0.28) < 0.028) | (abs(r - 0.72) < 0.028) | (r < 0.08), 1.72, 0.93)
    else:
        raise ValueError(f"Unknown panel material {style}")
    value += rng.normal(0, 0.023, x.shape)
    return Image.fromarray(
        np.clip(255 * color ** (1 / 2.2) * value[:, :, None], 0, 255).astype("uint8")
    )


def panel(row):
    size = vector(row["size"])
    color = linear(row["color"])
    mesh = tm.creation.box(size)
    style = row["panel"]
    kwargs = {}
    uv = None
    if style == "paint":
        kwargs["baseColorFactor"] = np.r_[color, 1.0]
    else:
        mesh.unmerge_vertices()
        uv = np.zeros((len(mesh.vertices), 2))
        for face, n in zip(mesh.faces, mesh.face_normals, strict=True):
            axes = np.delete(np.arange(3), np.argmax(abs(n)))
            if row.get("grain") == "vertical":
                axes = axes[::-1]
            uv[face] = mesh.vertices[face][:, axes] / (0.21 if style == "rug" else 0.55)
        kwargs["baseColorTexture"] = texture(style, color)
    material = tm.visual.material.PBRMaterial(
        **kwargs,
        metallicFactor=0.0,
        roughnessFactor=0.83,
        emissiveFactor=color * row.get("glow", 0),
    )
    mesh.visual = tm.visual.TextureVisuals(uv=uv, material=material)
    return mesh, size, [(np.zeros(3), size)]


def assemble(plan):
    if plan["schema"] != "robovision/assembly/1":
        raise ValueError("Unknown assembly schema")
    camera = plan["camera"]
    vector(camera["eye"])
    frame = vector([*camera["pixels"], camera["focal_px"]])
    if min(frame) <= 0 or not np.isfinite([camera["heading_deg"], camera["pitch_deg"]]).all():
        raise ValueError("Invalid camera")
    scene = tm.Scene()
    bodies, tops, library = [], {}, {}
    with TemporaryDirectory() as temporary:
        for row in expand(plan["objects"]):
            name = row["id"]
            if not re.fullmatch("[A-Za-z][A-Za-z0-9_]*", name) or name in tops or name == "world":
                raise ValueError(f"Invalid or duplicate object id {name}")
            asset = row.get("asset")
            if bool(asset) == ("panel" in row):
                raise ValueError("Choose one panel or catalog asset")
            if asset:
                if asset not in library:
                    library[asset] = catalog_parts(asset, Path(temporary) / "asset.glb")
                mesh, size, boxes = furniture(row, library[asset])
            else:
                mesh, size, boxes = panel(row)
            if np.min(size) <= 0:
                raise ValueError(f"Invalid dimensions for {name}")
            rot = Rotation.from_euler(
                "xyz", vector(row.get("rotation", [0, 0, row.get("yaw", 0)])), degrees=True
            ).as_matrix()
            half_height = abs(rot[2]) @ size / 2
            if "on" in row:
                if row["on"] not in tops or "center" in row:
                    raise ValueError(f"Specify an earlier support and xy for {name}")
                center = vector([*row["xy"], tops[row["on"]] + half_height])
            else:
                center = vector(row["center"])
            tops[name] = float(center[2] + half_height)
            pose = np.eye(4)
            pose[:3, :3] = GLTF @ rot @ GLTF.T
            pose[:3, 3] = GLTF @ center
            mesh.apply_transform(tm.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
            scene.add_geometry(mesh, node_name=name, geom_name=name, transform=pose)
            mass = float(row.get("mass", 0))
            if mass < 0 or (mass and row.get("decor")):
                raise ValueError(f"Invalid dynamic body {name}")
            bodies.append(
                {
                    "name": name,
                    "category": asset or row["panel"],
                    "role": "dynamic" if mass else "fixed",
                    "mass_kg": mass,
                    "friction": row.get("friction", 0.55),
                    "position": pose[:3, 3].tolist(),
                    "rotation": pose[:3, :3].tolist(),
                    "cutaway": row.get("cutaway", False),
                    "decor": row.get("decor", False),
                    "on": row.get("on"),
                    "boxes": [
                        {"center": (GLTF @ c).tolist(), "size": (abs(GLTF) @ s).tolist()}
                        for c, s in boxes
                    ],
                }
            )
    if not bodies:
        raise ValueError("Empty room")
    spec = {
        "schema": "robovision/segmented-physics/1",
        "units": "metres",
        "up": "Y",
        "gravity": [0, -9.81, 0],
        "title": plan["title"],
        "camera": camera,
        "bodies": bodies,
        "lights": plan.get("lights", []),
    }
    return scene, spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--photo", type=Path, help="Optional local reference for side-by-side inspection"
    )
    parser.add_argument("--three", type=Path, default=Path("studio/node_modules/three"))
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if args.photo:
        with Image.open(args.photo) as source:
            if list(source.size) != plan["camera"]["pixels"]:
                raise ValueError("Camera dimensions must match the reference")
            photo = source.convert("RGB")
    scene, spec = assemble(plan)
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=True)
    scene.export(folder / "room.glb")
    (folder / "plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False))
    if args.photo:
        photo.save(folder / "reference.png")
        spec["reference"] = True
    (folder / "physics.json").write_text(json.dumps(spec, indent=2, allow_nan=False))
    (folder / "index.html").write_text(assembly_page(folder, args.three, native=False))
    print(f"Assembled {len(scene.geometry)} objects in {folder}")


if __name__ == "__main__":
    main()

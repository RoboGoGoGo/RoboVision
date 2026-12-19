"""Textured visible surfaces from an RGB image and estimated or observed axial depth."""

import io
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from .camera import Camera, estimate_intrinsics
from .image import _read
from .monocular import depth_model, estimate_depth
from .recording import Recording, publish


def triangulate(camera, depth, *, stride=2, max_jump=0.04):
    """Back-project the pixel grid, cutting triangles at holes and depth steps."""
    depth = np.asarray(depth, dtype=float)
    if depth.ndim != 2 or min(depth.shape) < 2 or type(stride) is not int or stride < 1:
        raise ValueError("Use a 2D depth map and positive integer stride")
    if not 0 < max_jump < 1:
        raise ValueError("Expected a relative depth threshold between zero and one")
    h, w = depth.shape
    # Keep the last row/column even when the stride does not divide the image.
    u, v = np.meshgrid(np.r_[0 : w - 1 : stride, w - 1], np.r_[0 : h - 1 : stride, h - 1])
    grid = np.arange(u.size, dtype=np.int32).reshape(u.shape)
    a, b = grid[:-1, :-1].ravel(), grid[:-1, 1:].ravel()
    c, d = grid[1:, :-1].ravel(), grid[1:, 1:].ravel()
    z = depth[v, u].ravel()
    valid = np.isfinite(z) & (z > 0)
    z = np.where(valid, z, 0)

    def cost(i, j):
        return np.where(valid[i] & valid[j], abs(z[i] - z[j]), np.inf)

    # Connect the more continuous diagonal. Winding faces the source camera.
    alternate = cost(a, d) < cost(b, c)
    faces = np.where(
        alternate[:, None], np.column_stack((a, c, d, a, d, b)), np.column_stack((a, c, b, b, c, d))
    ).reshape(-1, 3)
    heights = z[faces]
    near = heights.min(axis=1)
    faces = faces[(near > 0) & (heights.max(axis=1) <= near * (1 + max_jump))]
    if not len(faces):
        raise ValueError("No continuous visible surfaces")
    used, indices = np.unique(faces.ravel(), return_inverse=True)
    x, y = u.ravel()[used], v.ravel()[used]
    vertices = camera.unproject(x, y, z[used])
    uv = np.column_stack(((x + 0.5) / w, 1 - (y + 0.5) / h))
    return vertices, indices.reshape(-1, 3), uv


def textured_glb(image, vertices, faces, uv):
    """Export an unlit GLB. The texture already includes the source lighting."""
    import trimesh

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=image.convert("RGB"),
        metallicFactor=0,
        roughnessFactor=1,
        doubleSided=True,
    )
    mesh = trimesh.Trimesh(
        vertices=vertices[:, [0, 2, 1]] * [1, 1, -1],
        faces=faces,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=uv, material=material),
    )

    def unlit(tree):
        tree.setdefault("extensionsUsed", []).append("KHR_materials_unlit")
        tree["materials"][0].setdefault("extensions", {})["KHR_materials_unlit"] = {}

    return trimesh.exchange.gltf.export_glb(mesh, tree_postprocessor=unlit)


def _source(path):
    if path.is_dir():
        take = Recording.load(path)
        if take.data["kind"] != "photo" or len(take.data["frames"]) != 1:
            raise ValueError("Expected one photo recording")
        row = take.data["frames"][0]
        raw = take.read(row["rgb"])
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        depth = None
        if "depth_m" in row:
            depth = np.load(io.BytesIO(take.read(row["depth_m"])), allow_pickle=False)
        return image, sha256(raw).hexdigest(), take.scene().camera, depth
    image = _read(path).convert("RGB")
    stream = io.BytesIO()
    image.save(stream, format="PNG", compress_level=2)
    intrinsics, _ = estimate_intrinsics(image)
    return image, sha256(stream.getvalue()).hexdigest(), Camera(intrinsics, (0, -1, 0), 1.0), None


def anchor_depth(depth, anchor):
    """Match one measured axial depth in metres over an 11-pixel square."""
    x, y, z = anchor
    if not (
        0 <= x < depth.shape[1]
        and 0 <= y < depth.shape[0]
        and int(x) == x
        and int(y) == y
        and 0 < z < np.inf
    ):
        raise ValueError("Use an integer image pixel and positive finite depth in metres")
    u, v = int(x), int(y)
    patch = depth[max(v - 5, 0) : v + 6, max(u - 5, 0) : u + 6]
    good = patch[np.isfinite(patch) & (patch > 0)]
    if not len(good):
        raise ValueError("No valid depth near anchor")
    return float(z / np.median(good))


def register(commands):
    cmd = commands.add_parser("surface", help="Export a textured 3D surface for each photo")
    cmd.add_argument("sources", nargs="+", type=Path)
    cmd.add_argument("-o", "--output", required=True, type=Path)
    cmd.add_argument("--depth-model", dest="depth_model_name", choices=("indoor", "da3"))
    cmd.add_argument("--depth-dir", type=Path)
    cmd.add_argument("--device", default="cpu")
    cmd.add_argument("--stride", type=int, default=2)
    cmd.add_argument(
        "--anchor",
        nargs=3,
        type=float,
        metavar=("U", "V", "Z"),
        help="Measured axial depth in metres at a pixel, single input only",
    )


def run(
    sources, output, *, depth_model_name=None, depth_dir=None, device="cpu", stride=2, anchor=None
):
    if anchor is not None and len(sources) != 1:
        raise ValueError("Apply a depth anchor to a single photo")
    if stride < 1:
        raise ValueError("Use a positive stride")
    if len({p.stem for p in sources}) != len(sources) or any(
        p.stem in {"", ".", ".."} or (output / p.stem).exists() for p in sources
    ):
        raise ValueError("Use distinct photo names and new destinations")
    predictor = None
    for source in sources:
        image, photo, camera, depth = _source(source)
        method = "sensor"
        if depth is None or depth_model_name or depth_dir:
            method = depth_model_name or "indoor"
            if predictor is None:
                predictor = depth_model(method, device=device, model_dir=depth_dir)
            depth = estimate_depth(predictor, image, camera.intrinsics)
        if depth.shape != image.size[::-1]:
            raise ValueError("Depth dimensions differ from the photo")
        step = max(stride, int(np.ceil(max(image.size) / 960)))
        if anchor is not None and method == "sensor":
            raise ValueError("Use a depth anchor with predicted depth only")
        factor = anchor_depth(depth, anchor) if anchor is not None else 1.0
        vertices, faces, uv = triangulate(camera, depth * factor, stride=step)
        data = textured_glb(image, vertices, faces, uv)
        info = {
            "schema": "robovision/surface/1",
            "photo": photo,
            "asset": sha256(data).hexdigest(),
            "depth": method,
            "anchor": anchor,
            "depth_multiplier": factor,
            "image_size": image.size,
            "camera": asdict(camera),
            "frame": "scene_camera" if source.is_dir() else "level_camera_1m",
            "triangles": len(faces),
            "vertices": len(vertices),
            "stride": step,
        }
        with publish(output / source.stem) as root:
            (root / "surface.glb").write_bytes(data)
            (root / "surface.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
        print(
            json.dumps(
                {"output": str(output / source.stem), "triangles": len(faces), "depth": method}
            ),
            flush=True,
        )

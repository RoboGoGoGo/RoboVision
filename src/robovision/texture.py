"""Bake masked source views into one base-color texture with explicit seam vertices."""

import math

import numpy as np
from PIL import Image
from scipy import ndimage

DIRECTIONS = {"front": (0, -1, 0), "right": (1, 0, 0), "top": (0, 0, 1)}
FINISHES = {
    "matte": (0.78, 0.0),
    "polymer": (0.44, 0.0),
    "ceramic": (0.24, 0.0),
    "steel": (0.32, 0.94),
    "rubber": (0.9, 0.0),
    "glass": (0.11, 0.0),
    "wood": (0.62, 0.0),
    "fabric": (0.95, 0.0),
    "paperboard": (0.76, 0.0),
}


def _tile(view, edge):
    x, y, r, b = Image.fromarray(view.mask).getbbox()
    mask = view.mask[y:b, x:r]
    # Never package background pixels, even at texture seams.
    nearest = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    rgb = view.rgb[y:b, x:r][tuple(nearest)]
    patch = Image.fromarray(rgb).resize((edge - 4, edge - 4), Image.Resampling.LANCZOS)
    return (
        np.pad(np.asarray(patch), ((2, 2), (2, 2), (0, 0)), mode="edge"),
        np.array([x, y]),
        np.array([r - x, b - y]),
    )


def bake(scan):
    import trimesh

    mesh = scan.mesh
    count = len(scan.views)
    cols = math.ceil(math.sqrt(count + 1))
    edge = min(768, 4096 // cols)
    # Avoid upsampling each small crop to a 768-square texture tile.
    bounds = [Image.fromarray(view.mask).getbbox() for view in scan.views]
    edge = min(edge, max(32, max(max(r - x, b - y) + 4 for x, y, r, b in bounds)))
    if edge < 16:
        raise ValueError("Too many texture views")
    width = edge * cols
    finish = scan.asset.parts[0].finish
    atlas = np.full((width, width, 3), finish.rgb, np.uint8)
    centers = mesh.triangles_center + scan.origin
    best = np.full(len(centers), 0.08)
    owner = np.full(len(centers), count)
    uv = np.full((len(centers), 3, 2), [(count % cols + 0.5) / cols, (count // cols + 0.5) / cols])
    for i, view in enumerate(scan.views):
        matrix = view.matrix(scan.size)
        q = centers @ matrix[:, :3].T + matrix[:, 3]
        if isinstance(view.projection, str):
            direction = np.array(DIRECTIONS[view.projection])
            facing = mesh.face_normals @ direction
            depth = -centers @ direction
        else:
            eye = np.linalg.solve(matrix[:, :3], -matrix[:, 3])
            ray = eye - centers
            facing = (mesh.face_normals * ray).sum(axis=1) / np.maximum(
                np.linalg.norm(ray, axis=1), 1e-9
            )
            depth = q[:, 2]
        h, w = view.mask.shape
        pixel = q[:, :2] / np.maximum(q[:, 2:], 1e-9)
        u, v = np.floor(np.clip(pixel + 0.5, 0, [w - 1, h - 1])).astype(int).T
        # Approximate visibility using a depth buffer of projected triangle centers.
        zbuf = np.full((h, w), np.inf)
        np.minimum.at(zbuf, (v, u), depth)
        epsilon = 2 * np.sqrt(mesh.area / len(centers))
        valid = (
            (q[:, 2] > 0)
            & (pixel >= -0.5).all(1)
            & (pixel < [w - 0.5, h - 0.5]).all(1)
            & view.mask[v, u]
            & (depth <= zbuf[v, u] + epsilon)
        )
        if view.depth is not None:
            d = view.depth[v, u]
            valid &= (d <= 0) | ~np.isfinite(d) | (depth <= d + epsilon + 0.005)
        use = valid & (facing > best)
        if not use.any():
            continue
        best[use] = facing[use]
        owner[use] = i
        patch, corner, extent = _tile(view, edge)
        offset = np.array([i % cols, i // cols]) * edge
        x, y = offset
        atlas[y : y + edge, x : x + edge] = patch
        vertices = mesh.triangles[use] + scan.origin
        coords = vertices @ matrix[:, :3].T + matrix[:, 3]
        local = (coords[:, :, :2] / np.maximum(coords[:, :, 2:], 1e-9) + 0.5 - corner) / extent
        uv[use] = (offset + 2 + local.clip(0, 1) * (edge - 4)) / width
    # Share vertices inside each camera patch but split at camera transitions.
    ids = mesh.faces.ravel() + np.repeat(owner, 3) * len(mesh.vertices)
    unique, first, indices = np.unique(ids, return_index=True, return_inverse=True)
    vertices = unique % len(mesh.vertices)
    coords = uv.reshape(-1, 2)[first]
    coords[:, 1] = 1 - coords[:, 1]
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(atlas),
        roughnessFactor=finish.roughness,
        metallicFactor=finish.metal,
        baseColorFactor=[255] * 4,
    )
    visual = trimesh.visual.TextureVisuals(uv=coords, material=material)
    result = trimesh.Trimesh(
        vertices=mesh.vertices[vertices],
        faces=indices.reshape(-1, 3),
        vertex_normals=mesh.vertex_normals[vertices],
        visual=visual,
        process=False,
    )
    return result, float(mesh.area_faces[owner < count].sum() / mesh.area)

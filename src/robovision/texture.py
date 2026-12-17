"""Bake masked source views into one base-color texture with explicit seam vertices."""

import math

import numpy as np
from PIL import Image
from scipy import ndimage

from .visibility import select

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


def _compact(atlas, triangles):
    """Simplify only unused blocks, retaining full-resolution UVs and a filtering border."""
    block = 8
    h, w = atlas.shape[:2]
    rows, cols = h // block, w // block
    if not rows or not cols:
        return 0
    # Mark conservative rectangles around every UV triangle, including gap
    # donors and the flat-color tile. The two prefix sums recover their union.
    delta = np.zeros((rows + 1, cols + 1), np.int32)
    limit = [cols, rows]
    scale = np.array([w, h]) / block
    for start in range(0, len(triangles), 65536):
        region = triangles[start : start + 65536]
        x0, y0 = (np.floor(region.min(1) * scale) - 1).clip(0, limit).astype(int).T
        x1, y1 = (np.ceil(region.max(1) * scale) + 1).clip(0, limit).astype(int).T
        np.add.at(delta, (y0, x0), 1)
        np.add.at(delta, (y1, x1), 1)
        np.add.at(delta, (y0, x1), -1)
        np.add.at(delta, (y1, x0), -1)
    unused = delta[:-1, :-1].cumsum(0).cumsum(1) == 0
    if not unused.any():
        return 0
    # Preserve low frequencies for mip filters. Partial blocks at the right
    # and bottom stay intact, even when the atlas is not a multiple of eight.
    means = np.asarray(Image.fromarray(atlas).reduce(block))[:rows, :cols]
    tiles = (
        atlas[: rows * block, : cols * block].reshape(rows, block, cols, block, 3).swapaxes(1, 2)
    )
    tiles[unused] = means[unused, None, None, :]
    return int(unused.sum()) * block**2


def texture_options(parser):
    parser.add_argument(
        "--keep-tiles",
        dest="compact",
        action="store_false",
        help="Retain full detail in unused parts of the masked source tiles",
    )

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--texture",
        choices=("local", "patches"),
        default="local",
        help="Choose individual source cameras or reduce seams with graph cuts",
    )
    group.add_argument(
        "--no-texture",
        dest="texture",
        action="store_const",
        const=False,
        help="Do not produce a color atlas",
    )


def bake(scan, *, stats=None, patches=False, compact=True):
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
    device = (scan.fusion or {}).get("device", "cpu")
    owner, gains, backend, balance = select(scan, device, color=True, patches=patches, stats=stats)
    uv = np.full((len(owner), 3, 2), [(count % cols + 0.5) / cols, (count // cols + 0.5) / cols])
    for i, view in enumerate(scan.views):
        use = owner == i
        if not use.any():
            continue
        matrix = view.matrix(scan.size)
        patch, corner, extent = _tile(view, edge)
        if gains[i] != 1.0 or np.any(balance[i] != 1):
            lut = (
                np.rint(np.arange(256)[:, None] * gains[i] * balance[i])
                .clip(0, 255)
                .astype(np.uint8)
            )
            patch = lut[patch, np.arange(3)]
        offset = np.array([i % cols, i // cols]) * edge
        x, y = offset
        atlas[y : y + edge, x : x + edge] = patch
        vertices = mesh.triangles[use] + scan.origin
        coords = vertices @ matrix[:, :3].T + matrix[:, 3]
        local = (coords[:, :, :2] / np.maximum(coords[:, :, 2:], 1e-9) + 0.5 - corner) / extent
        uv[use] = (offset + 2 + local.clip(0, 1) * (edge - 4)) / width
    measured = owner < count
    # Extend color across very small gaps only. A distinct index for each
    # donor prevents its UVs from replacing a measured seam vertex.
    donor = np.where(measured, np.arange(len(owner)), -1)
    links = mesh.face_adjacency
    links = links[mesh.face_adjacency_angles < 0.75]
    for _ in range(3):
        left, right = links.T
        src = np.r_[left, right]
        dst = np.r_[right, left]
        take = (donor[src] >= 0) & (donor[dst] < 0)
        if not take.any():
            break
        donor[dst[take]] = donor[src[take]]
    filled = (~measured) & (donor >= 0)
    owner[filled] = count + 1 + donor[filled]
    uv[filled] = uv[donor[filled]].mean(axis=1, keepdims=True)
    simplified = _compact(atlas, uv) if compact else 0
    if stats is not None:
        stats.update(
            compact=compact,
            atlas_pixels=width**2,
            simplified_pixels=simplified,
            visibility_device=backend,
            exposure_gains=gains.tolist(),
            color_gains=balance.tolist(),
            extended_area_fraction=float(mesh.area_faces[filled].sum() / mesh.area),
        )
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

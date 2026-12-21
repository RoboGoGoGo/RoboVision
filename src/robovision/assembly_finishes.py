"""Rectify reviewed photo samples onto local surfaces of individual assembly meshes."""

import numpy as np
from PIL import Image

# Signed axes in the authored Z-up plan, expressed in the GLB's local Y-up frame.
_AXES = {"x": [1, 0, 0], "y": [0, 0, -1], "z": [0, 1, 0]}


def _axis(key):
    if not isinstance(key, str) or key.removeprefix("-") not in _AXES:
        raise ValueError("Expected a signed local axis")
    return np.array(_AXES[key.removeprefix("-")]) * (-1 if key.startswith("-") else 1)


def _sample(photo, row):
    """Rectify a clockwise quadrilateral starting at its top-left corner."""
    quad = np.asarray(row["corners"], dtype=float)
    gain = float(row.get("gain", 1))
    if quad.shape != (4, 2) or not np.all((quad >= 0) & (quad <= photo.size)) or not 0 < gain <= 3:
        raise ValueError("Invalid photo corners or gain")
    edges = np.roll(quad, -1, axis=0) - quad
    turns = np.stack((edges, np.roll(edges, -1, axis=0)), axis=1)
    if np.any(np.linalg.det(turns) < 1):
        raise ValueError("Expected convex clockwise photo corners")
    # Solve for the inverse homography used by Pillow's perspective sampler.
    width, height = np.clip(np.linalg.norm(edges, axis=1).reshape(2, 2).max(0), 16, 512).astype(int)
    system = []
    for (u, v), (x, y) in zip(
        [(0, 0), (width, 0), (width, height), (0, height)], quad, strict=True
    ):
        system.extend([[u, v, 1, 0, 0, 0, -u * x, -v * x], [0, 0, 0, u, v, 1, -u * y, -v * y]])
    coeff = np.linalg.solve(system, quad.ravel())
    patch = photo.transform(
        (width, height), Image.Transform.PERSPECTIVE, coeff, Image.Resampling.BILINEAR
    )
    tiles = np.asarray(row.get("tiles", [1, 1]))
    if (
        tiles.shape != (2,)
        or tiles.dtype.kind not in "iu"
        or not np.all((tiles >= 1) & (tiles <= 16))
        or np.any(tiles * [width, height] > 1024)
    ):
        raise ValueError("Expected a bounded integer tile count")
    # Mirror at tile boundaries to avoid seams in repeated fabric and wood samples.
    rgb = np.clip(np.asarray(patch) * gain, 0, 255).astype(np.uint8)
    return np.pad(
        rgb, ((0, height * (tiles[1] - 1)), (0, width * (tiles[0] - 1)), (0, 0)), mode="symmetric"
    )


def _attach(mesh, patch, axes):
    import trimesh as tm

    # Split the UV seam only. Preserve the original vertex normals and transforms.
    front = (mesh.face_normals @ np.cross(*axes)) > 0.97
    if not front.any():
        raise ValueError("No faces match the requested orientation")
    count = len(mesh.vertices)
    keys, indices = np.unique(mesh.faces + count * front[:, None], return_inverse=True)
    source = keys % count
    sample = keys >= count
    vertices = mesh.vertices[source]
    normals = mesh.vertex_normals[source]
    colors = np.full((len(keys), 4), 255, dtype=np.uint8)
    material = tm.visual.material.PBRMaterial(metallicFactor=0, roughnessFactor=0.76)
    if mesh.visual.kind == "vertex":
        colors[:] = mesh.visual.vertex_colors[source]
    else:
        base = mesh.visual.material
        material.emissiveFactor = base.emissiveFactor
        material.roughnessFactor = base.roughnessFactor
        if base.baseColorTexture is not None:
            rgb = np.asarray(base.baseColorTexture).mean(axis=(0, 1))[:3] / 255
            colors[:, :3] = np.rint(rgb**2.2 * 255)
        elif base.baseColorFactor is not None:
            colors[:] = base.baseColorFactor
    colors[sample] = 255
    # A white strip preserves catalog vertex colors away from the chosen face.
    h, w = patch.shape[:2]
    atlas = np.pad(patch, ((4, 4), (4, 4), (0, 0)), mode="edge")
    atlas = np.pad(atlas, ((0, 0), (0, 16), (0, 0)), constant_values=255)
    material.baseColorTexture = Image.fromarray(atlas)
    uv = np.tile([(w + 16) / (w + 24), 0.5], (len(keys), 1))
    local = vertices[sample] @ axes.T
    coords = (local - local.min(0)) / np.ptp(local, axis=0)
    uv[sample] = (4 + coords * [w, h]) / [w + 24, h + 8]
    mesh.faces = indices.reshape(-1, 3)
    mesh.vertices = vertices
    mesh.vertex_normals = normals
    mesh.visual = tm.visual.TextureVisuals(uv=uv, material=material)
    mesh.visual.vertex_attributes["color"] = colors
    return int(front.sum())


def apply_finishes(scene, photo, recipe):
    """Apply one directional sample per mesh. A strip can span a row of assets."""
    if recipe.get("pixels") != list(photo.size) or not recipe.get("samples"):
        raise ValueError("Expected samples matching the reference dimensions")
    report = {}
    for row in recipe["samples"]:
        names = row["objects"]
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ValueError("Expected an ordered list of object names")
        axes = np.array([_axis(row["right"]), _axis(row["up"])])
        if axes[0] @ axes[1]:
            raise ValueError("Sample axes must be perpendicular")
        patch = _sample(photo, row)
        if len(names) > patch.shape[1]:
            raise ValueError("Sample too narrow for the object count")
        for name, strip in zip(names, np.array_split(patch, len(names), axis=1), strict=True):
            if name not in scene.geometry or name in report:
                raise ValueError(f"Unknown or duplicate sample target: {name}")
            report[name] = _attach(scene.geometry[name], strip, axes)
    return report

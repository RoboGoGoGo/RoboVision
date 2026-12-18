"""Build clean hard-surface skins from the very same parts as the native asset."""

import numpy as np
from PIL import Image

from .appearance import _hit_pixels
from .part_preview import _box, _cylinder


def geometry(part):
    if part.profile:
        yield from _revolve(part.profile)
    elif len(part.size) == 2:
        yield from _cylinder(2 * part.half, 2)
    elif part.round_axis:
        yield from _cylinder(part.size, "xyz".index(part.round_axis))
    else:
        yield from _box(part.size)


def _revolve(profile):
    """Keep profile breaks sharp while interpolating normals around each circular band."""
    theta = np.linspace(0, 2 * np.pi, 49)
    radial = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    for (r0, z0), (r1, z1) in zip(profile, profile[1:], strict=False):
        a = radial * r0 + [0, 0, z0]
        b = radial * r1 + [0, 0, z1]
        n = radial * (z1 - z0) + [0, 0, r0 - r1]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        if r0:
            yield (
                np.stack([a[:-1], a[1:], b[1:]], axis=1).reshape(-1, 3),
                np.stack([n[:-1], n[1:], n[1:]], axis=1).reshape(-1, 3),
                None,
            )
        if r1:
            yield (
                np.stack([a[:-1], b[1:], b[:-1]], axis=1).reshape(-1, 3),
                np.stack([n[:-1], n[1:], n[:-1]], axis=1).reshape(-1, 3),
                None,
            )


def skin(asset):
    """One small swatch per finish and high-resolution type for explicit markings."""
    import trimesh
    from roboassets.printing import surface, texture

    parts = {p.name: p for p in asset.parts if p.visible}
    vertices, normals, coords = [], [], []
    width = 1024 if asset.markings else 64
    pitch = 8
    rows = (len(parts) + width // pitch - 1) // (width // pitch)
    y = rows * pitch
    regions, finishes = [], []
    for i, p in enumerate(parts.values()):
        row, col = divmod(i, width // pitch)
        x0, y0 = col * pitch, row * pitch
        color = np.rint(p.finish.rgb).astype(np.uint8)
        regions.append((x0, y0, np.broadcast_to(color, (pitch, pitch, 3))))
        finishes.append((x0, y0, p.finish.roughness, p.finish.metal))
        for positions, directions, _ in geometry(p):
            vertices.append(positions + p.center)
            normals.append(directions)
            coords.append(np.tile([x0 + pitch / 2, y0 + pitch / 2], (len(positions), 1)))
    for mark in asset.markings:
        part = parts[mark.part]
        v, faces, uv, aspect = surface(part, mark)
        patch = texture(mark, aspect, resolution=width - 8)[:, :, :3]
        regions.append((0, y, np.pad(patch, ((4, 4), (4, 4), (0, 0)), mode="edge")))
        triangles = v[faces]
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        vertices.append(triangles.reshape(-1, 3) + part.center)
        normals.append(np.repeat(normal, 3, axis=0))
        coords.append((uv[faces] * patch.shape[1::-1] + [4, y + 4]).reshape(-1, 2))
        y += patch.shape[0] + 8
    atlas = np.zeros((y, width, 3), np.uint8)
    physical = np.full_like(atlas, (255, 166, 0))
    for x0, y0, rough, metal in finishes:
        physical[y0 : y0 + pitch, x0 : x0 + pitch, 1:] = np.rint([rough * 255, metal * 255])
    for x0, y0, patch in regions:
        atlas[y0 : y0 + len(patch), x0 : x0 + patch.shape[1]] = patch
    uv = np.vstack(coords) / [width, y]
    uv[:, 1] = 1 - uv[:, 1]
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(atlas),
        baseColorFactor=[255] * 4,
        metallicRoughnessTexture=Image.fromarray(physical),
        roughnessFactor=1.0,
        metallicFactor=1.0,
    )
    visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    v = np.vstack(vertices)
    # Native markings stand 120 microns proud. Bound the portable skin to
    # the collider, including that offset, without inflating the physics.
    lo, hi = asset.bounds
    ratios = (hi - lo) / np.ptp(v, axis=0)
    if np.any(np.abs(ratios - 1) > 0.05):
        raise ValueError("Visible geometry is too far from the native bounds")
    v = (v - v.min(0)) * ratios + lo
    mesh = trimesh.Trimesh(
        vertices=v,
        faces=np.arange(len(v)).reshape(-1, 3),
        vertex_normals=np.vstack(normals),
        visual=visual,
        process=False,
    )
    return mesh


def glb(mesh):
    mesh.apply_transform([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
    return mesh.export(file_type="glb")


def _bands(rows, panel):
    """Keep a two-color split only when it explains most of the row variation."""
    indices = np.array([i for i, row in enumerate(rows) if row])
    if len(indices) < 0.7 * len(rows):
        return None
    colors = np.array([np.median(rows[i], axis=0) for i in indices])
    error = np.abs(colors - np.median(colors, axis=0)).sum()
    best = None
    for i in range(4, len(colors) - 3):
        low, high = np.median(colors[:i], axis=0), np.median(colors[i:], axis=0)
        if np.linalg.norm(high - low) < 75:
            continue
        loss = np.abs(colors[:i] - low).sum() + np.abs(colors[i:] - high).sum()
        if loss < 0.5 * error and (best is None or loss < best[0]):
            cut = (indices[i - 1] + indices[i] + 1) / (2 * len(rows))
            best = (
                loss,
                {
                    "part": panel.name,
                    "fraction_from_bottom": float(cut),
                    "bottom_srgb": np.rint(low).astype(int).tolist(),
                    "top_srgb": np.rint(high).astype(int).tolist(),
                },
            )
    return best[1] if best else None


def measure(asset, pose, track):
    """Project complete geometry, masking only depth-confirmed foreground occluders."""
    positions, owners, swatches = [], [], {}
    for p in asset.parts:
        if p.visible:
            for v, _, _ in geometry(p):
                positions.append(v + p.center)
                owners.extend([p.name] * (len(v) // 3))
    owners = np.asarray(owners)
    vertices = np.vstack(positions)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    raw, visible, fractions, ranges = [], [], [], []
    panel = next((p for p in asset.parts if p.name in {"panel", "wrap"} and p.visible), None)
    rows = [[] for _ in range(24)]
    for f, camera in zip(track.frames, track.cameras, strict=True):
        projection = camera @ pose
        vertices_cv = vertices @ projection[:3, :3].T + projection[:3, 3]
        if vertices_cv[:, 2].min() <= 0:
            raise ValueError("Model crosses the camera plane")
        face, weights = _hit_pixels(vertices_cv, faces, np.asarray(f.intrinsics), f.mask.shape)
        pred = face >= 0
        raw.append(float((pred & f.mask).sum() / (pred | f.mask).sum()))
        count = pred.sum()
        if count and f.depth is not None:
            z = (vertices_cv[faces[face[pred]], 2] * weights[pred]).sum(1)
            sensor = f.depth[pred]
            valid = (sensor > 0) & np.isfinite(sensor)
            common = valid & f.mask[pred]
            if common.sum() >= 32:
                ranges.append(float(np.median(np.abs(sensor[common] - z[common]))))
            pred[pred] = ~valid | f.mask[pred] | (sensor >= z - 0.008)
        visible.append(float((pred & f.mask).sum() / (pred | f.mask).sum()))
        fractions.append(float(pred.sum() / max(1, count)))
        common = pred & f.mask
        part = owners[face[common]]
        pixels = f.rgb[common]
        for name in np.unique(part):
            region = pixels[part == name]
            if len(region) >= 25:
                swatches.setdefault(str(name), []).append(np.median(region, axis=0))
        if panel:
            xyz = (vertices[faces[face[common]]] * weights[common][:, :, None]).sum(1)
            if panel.name == "panel":
                keep = (part == panel.name) & (xyz[:, 1] < -0.99 * panel.half[1])
            else:
                keep = (part == panel.name) | np.char.startswith(part, "bead_") | (part == "rule")
            index = (
                (0.5 + (xyz[:, 2] - panel.center[2]) / (2 * panel.half[2])) * len(rows)
            ).astype(int)
            for i, row in enumerate(rows):
                values = pixels[keep & (index == i)]
                if len(values) >= 12:
                    row.append(np.median(values, axis=0))
    return {
        "mask_iou": float(np.median(visible)),
        "unoccluded_projection_iou": float(np.median(raw)),
        "visible_fraction": float(np.median(fractions)),
        "per_view_iou": visible,
        "median_depth_error_m": float(np.median(ranges)) if ranges else None,
        "bands": _bands(rows, panel) if panel else None,
        "observed_srgb": {
            name: np.rint(np.median(colors, axis=0)).astype(int).tolist()
            for name, colors in swatches.items()
        },
    }

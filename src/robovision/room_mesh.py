"""Projective signed distance fusion and camera selection for room textures."""

import io
from pathlib import Path

import numpy as np
from PIL import Image

from .recording import Recording, _digest, encode, publish
from .surface import textured_glb
from .world import _camera, _project


def _views(take):
    if take.data["kind"] != "scan" or len(take.data["frames"]) < 2:
        raise ValueError("Use a static scan with at least two cameras")
    shared = (take.data.get("calibration") or {}).get("intrinsics")
    for row in take.data["frames"]:
        k, pose = _camera(row.get("intrinsics") or shared, row.get("world_from_camera"))
        if "depth_m" not in row:
            raise ValueError("Each camera requires axial depth")
        depth = np.load(io.BytesIO(take.read(row["depth_m"])), allow_pickle=False)
        photo = Image.open(io.BytesIO(take.read(row["rgb"]))).convert("RGB")
        if depth.shape != photo.size[::-1] or list(photo.size) != take.data["size"]:
            raise ValueError("Depth must align to the recorded camera")
        yield k, pose, depth, photo


def _bounds(views, resolution):
    points = []
    for k, pose, depth, _ in views:
        y, x = np.nonzero((depth > 0) & np.isfinite(depth))
        step = max(1, len(y) // 12000)
        y, x = y[::step], x[::step]
        xy = (np.column_stack((x, y)) - k[2:]) / k[:2]
        rays = np.column_stack((xy, np.ones(len(x))))
        points.append((rays * depth[y, x, None]) @ pose[:3, :3].T + pose[:3, 3])
    samples = np.vstack(points)
    if len(samples) < 16:
        raise ValueError("Insufficient depth for a surface")
    low, high = np.percentile(samples, [0.2, 99.8], axis=0)
    spacing = float(np.max(high - low) / resolution)
    if not spacing > 1e-6:
        raise ValueError("Degenerate scene bounds")
    shape = np.ceil((high - low) / spacing).astype(int) + 9
    return low - 4 * spacing, spacing, shape


def _field(views, origin, step, shape, inferred):
    # Bound transient memory independently of the scene dimensions.
    field = np.full(int(np.prod(shape)), np.nan, np.float32)
    stride = 131072
    for start in range(0, len(field), stride):
        stop = min(start + stride, len(field))
        grid = np.column_stack(np.unravel_index(np.arange(start, stop), shape))
        points = origin + grid * step
        total = np.zeros(len(grid))
        weight = np.zeros(len(grid))
        if inferred is not None:
            fill = np.zeros(len(grid))
            fill_weight = np.zeros(len(grid))
        for i, (k, pose, z, _) in enumerate(views):
            index, (x, y), d = _project(points, k, pose, z.shape)
            observed = z[y, x]
            diff = observed - d
            valid = (observed > 0) & np.isfinite(observed) & (diff >= -3 * step)
            ids = index[valid]
            # Prefer nearby surfaces. Samples well in front of a depth
            # observation provide weak evidence for free space.
            w = np.where(diff[valid] > 3 * step, 0.25, 1.0)
            value = np.minimum(diff[valid] / (3 * step), 1)
            if inferred is not None:
                patch = inferred[i][y[valid], x[valid]]
                fill[ids[patch]] += w[patch] * value[patch]
                fill_weight[ids[patch]] += w[patch]
                w[patch] = 0
            total[ids] += w * value
            weight[ids] += w
        if inferred is not None:
            missing = weight == 0
            total[missing] = fill[missing]
            weight[missing] = fill_weight[missing]
        np.divide(total, weight, where=weight > 0, out=field[start:stop])
    return field.reshape(shape)


def surface(views, resolution, *, inferred=None):
    from skimage.measure import marching_cubes

    if not 32 <= resolution <= 320:
        raise ValueError("Choose 32 to 320 cells along the longest dimension")
    origin, step, shape = _bounds(views, resolution)
    field = _field(views, origin, step, shape, inferred)
    known = np.isfinite(field)
    if not np.any(field < 0) or not np.any(field > 0):
        raise ValueError("No continuous surface in the depth maps")
    field[~known] = 1
    vertices, faces, _, _ = marching_cubes(field, 0, allow_degenerate=False)
    # Do not close unseen backs by connecting a negative sample to an
    # unobserved voxel. Every crossing must have two measured endpoints.
    ok = (
        known[tuple(np.floor(vertices).astype(int).T)]
        & known[tuple(np.ceil(vertices).astype(int).T)]
    )
    faces = faces[ok[faces].all(axis=1)]
    if not len(faces):
        raise ValueError("No observed crossings")
    return origin + vertices * step, faces, step


def _neighborhood(faces):
    # Average camera scores on the surface, without smoothing across empty space.
    from scipy.sparse import csr_matrix

    ids = np.arange(len(faces))
    corners = csr_matrix((np.ones(faces.size, np.float32), (np.repeat(ids, 3), faces.ravel())))
    degree = np.asarray(corners.sum(axis=0)).ravel()
    weighted = corners.copy()
    weighted.data /= 3 * degree[weighted.indices]
    return weighted @ corners.T


def _coherent_scores(neighbors, quality):
    # Prefer views that also see the surrounding patch. A good neighbor
    # must never make an occluded triangle visible.
    patch = quality
    for _ in range(6):
        patch = neighbors @ patch
    return np.where(quality > 0, 0.12 * quality + 0.88 * patch, 0)


def texture(views, vertices, faces, step, *, inferred=None):
    triangles = vertices[faces]
    centers = triangles.mean(axis=1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    neighbors = _neighborhood(faces)
    scores = np.zeros(len(faces))
    selected = np.full(len(faces), -1, dtype=int)
    measured = np.zeros(len(faces), bool)
    for i, (k, pose, z, _) in enumerate(views):
        ids, (x, y), d = _project(centers, k, pose, z.shape)
        distance = z[y, x]
        delta = abs(distance - d)
        tol = np.maximum(3 * step, 0.035 * d)
        visible = (distance > 0) & (delta <= tol)
        ray = centers[ids] - pose[:3, 3]
        cosine = abs((ray * normals[ids]).sum(axis=1)) / np.linalg.norm(ray, axis=1)
        quality = cosine * k[0] / d * (1 - 0.5 * delta / tol)
        local = np.zeros(len(faces), dtype=np.float32)
        local[ids[visible]] = quality[visible]
        coherent = _coherent_scores(neighbors, local)
        choose = coherent > scores
        if inferred is not None:
            # Rank direct observations ahead of any inferred color.
            direct = np.zeros(len(faces), bool)
            direct[ids] = visible & ~inferred[i][y, x] & (coherent[ids] > 0)
            choose = (direct & ~measured) | (choose & (direct == measured))
            measured |= direct
        selected[choose] = i
        scores[choose] = coherent[choose]

    # Share vertices within a source photo. Duplicate only at texture seams.
    width, height = views[0][3].size
    used = np.unique(selected[selected >= 0])
    if not len(used):
        raise ValueError("No source view for fused surfaces")
    cols = int(np.ceil(np.sqrt(len(used) * height / width)))
    rows = int(np.ceil(len(used) / cols))
    atlas = Image.new("RGB", (cols * (width + 4), rows * (height + 4)))
    pieces, indices, coords = [], [], []
    offset = 0
    for tile, i in enumerate(used):
        k, pose, _, photo = views[i]
        cells = faces[selected == i]
        ids, back = np.unique(cells.ravel(), return_inverse=True)
        points = vertices[ids]
        camera = (points - pose[:3, 3]) @ pose[:3, :3]
        uv = camera[:, :2] / np.maximum(camera[:, 2:], 1e-8) * k[:2] + k[2:]
        uv = np.clip(uv, 0, [width - 1, height - 1])
        left, top = tile % cols * (width + 4), tile // cols * (height + 4)
        atlas.paste(
            Image.fromarray(np.pad(np.asarray(photo), ((2, 2), (2, 2), (0, 0)), mode="edge")),
            (left, top),
        )
        uv = (uv + [left + 2.5, top + 2.5]) / atlas.size
        uv[:, 1] = 1 - uv[:, 1]
        pieces.append(points)
        indices.append(back.reshape(-1, 3) + offset)
        coords.append(uv)
        offset += len(points)
    return atlas, np.vstack(pieces), np.vstack(indices), np.vstack(coords), len(used)


def export(recording, output, resolution=180):
    take = Recording.load(recording)
    with publish(output) as root:
        return _write(take, root, list(_views(take)), resolution)


def _write(take, root, views, resolution, *, inferred=None):
    xyz, faces, step = surface(views, resolution, inferred=inferred)
    atlas, xyz, faces, uv, used = texture(views, xyz, faces, step, inferred=inferred)
    # Align to the first camera, looking along +Y with Z up. The GLB
    # exporter converts this to glTF axes (+Y up, looking along -Z).
    pose = views[0][1]
    camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
    glb = textured_glb(atlas, camera[:, [0, 2, 1]] * [1, 1, -1], faces, uv)
    report = {
        "schema": "robovision/room-mesh/1",
        "recording": take.id,
        "asset": _digest(glb),
        "frames": len(views),
        "texture_views": used,
        "triangles": len(faces),
        "vertices": len(xyz),
        "cell_m": step,
        "frame": "first_camera_gltf",
        "intrinsics": views[0][0].tolist(),
        "image_size": take.data["size"],
    }
    (root / "room.glb").write_bytes(glb)
    (root / "room.json").write_bytes(encode(report))
    return report


def register(commands):
    cmd = commands.add_parser("room-mesh", help="Fuse a recorded scan into a textured room GLB")
    cmd.add_argument("recording", type=Path)
    cmd.add_argument("-o", "--output", type=Path, required=True)
    cmd.add_argument("--resolution", type=int, default=180)

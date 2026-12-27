"""Recover a shared up direction and finite local support patches from a video mesh."""

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _basis(views, normals, prior):
    # A mostly level camera's horizontal axes span the horizontal plane as it pans.
    # Use their least-squares null space to disambiguate walls and work surfaces.
    R = np.asarray([v["R"] for v in views], float) * [1, -1, -1]
    if R.ndim != 3 or R.shape[1:] != (3, 3) or not 3 <= len(R) <= 32 or not np.isfinite(R).all():
        raise ValueError("Invalid survey cameras")
    value, vec = np.linalg.eigh(R[:, 0].T @ R[:, 0] / len(R))
    mean = -R[:, 1].mean(axis=0)
    if np.linalg.norm(mean) < 0.4:
        return None
    mean /= np.linalg.norm(mean)
    if value[1] > 0.012 and value[0] < 0.01 and value[1] > 5 * value[0]:
        axis = vec[:, 0] * np.sign(vec[:, 0] @ mean)
        if axis @ mean < 0.55:
            return None
    elif prior is not None:
        axis = np.asarray(prior["rotation"])[:, 1]
        if axis @ mean < 0.55:
            return None
    else:
        axis = mean
    # Bound angular changes so a large wall cannot dominate the gravity estimate.
    for _ in range(3):
        aligned = normals[np.abs(normals @ axis) > 0.95]
        if len(aligned) < 24 or len(aligned) < 0.02 * len(normals):
            return None
        up = np.linalg.eigh(aligned.T @ aligned)[1][:, -1]
        axis = up * np.sign(up @ axis)
    right = np.cross(axis, [0, 0, 1])
    if np.linalg.norm(right) < 0.15:
        return None
    right /= np.linalg.norm(right)
    return np.column_stack([right, axis, np.cross(right, axis)])


def _refine_basis(points, normals, basis, step):
    """Correct small tilt errors using wide, flat regions of the fused mesh."""
    flat = points[abs(normals @ basis[:, 1]) > 0.9]
    if len(flat) < 200:
        return basis
    flat = flat[:: max(1, len(flat) // 5000)] @ basis
    band = max(step, 0.003)
    # Normals from short triangles can be biased. Score candidate planes by
    # the number of measurements in a single band, independently of height.
    samples = flat[np.random.default_rng(0).integers(len(flat), size=(512, 3))]
    axes = np.cross(samples[:, 1] - samples[:, 0], samples[:, 2] - samples[:, 0])
    valid = (abs(axes[:, 1]) > 0.008) & (
        np.linalg.norm(axes[:, ::2], axis=1) < 0.14 * abs(axes[:, 1])
    )
    if not valid.any():
        return basis
    axes = axes[valid] / axes[valid, 1:2]
    heights = (samples[valid, 0] * axes).sum(axis=1)
    counts = (abs(flat @ axes.T - heights) < band).sum(axis=0)
    index = counts.argmax()
    axis, height = axes[index], heights[index]
    for _ in range(3):
        plane = flat[abs(flat @ axis - height) < band]
        if len(plane) < 0.28 * len(flat):
            return basis
        values, vectors = np.linalg.eigh(np.cov(plane.T))
        if values[1] < 0.05**2 or abs(vectors[1, 0]) < 0.99:
            return basis
        axis = vectors[:, 0] * np.sign(vectors[1, 0])
        height = np.median(plane @ axis)
    # Require a material increase over the best band in the original frame.
    y = np.sort(flat[:, 1])
    previous = (np.searchsorted(y, y + 2 * band) - np.arange(len(y))).max()
    if len(plane) < 1.25 * previous:
        return basis
    up = basis @ axis
    right = np.cross(up, [0, 0, 1])
    if np.linalg.norm(right) < 0.15:
        return basis
    right /= np.linalg.norm(right)
    return np.column_stack([right, up, np.cross(right, up)])


def _shape(points, basis, step):
    # Robust minimum-area rectangle, testing rotations modulo a quarter turn.
    local = points @ basis
    sample = local[:: max(1, len(local) // 2048)]
    best = None
    for angle in np.arange(0, 90, 2):
        a = np.deg2rad(angle)
        u, v = np.cos(a), np.sin(a)
        rotation = np.array([[u, 0, -v], [0, 1, 0], [v, 0, u]])
        width = np.ptp(np.percentile(sample @ rotation, [1, 99], axis=0), axis=0)
        area = width[0] * width[2]
        if best is None or area < best[0]:
            best = area, rotation
    axes = basis @ best[1]
    low, high = np.percentile(points @ axes, [1, 99], axis=0)
    half = np.maximum((high - low) / 2, max(0.005, step / 2))
    return axes @ ((low + high) / 2), half, axes


def _patch(points, center, half, step, extent):
    """Find a locally supported height, then grow only its connected patch."""
    base = center[1] - half[1]
    radius = np.linalg.norm(half[[0, 2]])
    band = max(0.003, step * 1.1)
    limit = min(0.06, 2 * step, 0.7 * half[1] + 0.003)
    lateral = np.linalg.norm(points[:, [0, 2]] - center[[0, 2]], axis=1)
    nearby = (lateral < radius + max(0.065, 3 * step)) & (abs(points[:, 1] - base) <= limit + band)
    samples = points[nearby, 1]
    if len(samples) < 8:
        return None
    # Local mode, using overlapping windows to avoid splitting a noisy flat surface.
    levels = base + np.arange(-limit, limit + band / 2, band / 2)
    counts = np.array([np.count_nonzero(abs(samples - z) < band) for z in levels])
    peak = levels[counts.argmax()]
    near = abs(samples - peak) < band
    if near.sum() < 8 or near.mean() < 0.5:
        return None
    height = float(np.median(samples[near]))
    # A missing bottom strip can leave the last visible face just above
    # the search window. Require a dense, unambiguous plane for that case.
    if height >= center[1] or abs(height - base) > limit:
        if not (
            limit < base - height <= min(0.015, 3 * step, 0.3 * half[1])
            and near.sum() >= 100
            and near.mean() >= 0.8
        ):
            return None
    mask = abs(points[:, 1] - height) < band
    plane = points[mask][:, [0, 2]]
    # Collapse coincident triangles before connecting cells to bound graph size.
    cells, back = np.unique(np.floor(plane / step), axis=0, return_inverse=True)
    tree = cKDTree(cells)
    pairs = tree.query_pairs(2.25, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(cells),) * 2)
    _, group = connected_components(graph, directed=False)
    labels = group[back.ravel()]
    close = nearby[mask]
    if not close.any():
        return None
    winner = np.bincount(labels[close]).argmax()
    selected = labels == winner
    if (selected & close).sum() < 8 or selected.sum() < 24:
        return None
    patch = plane[selected]
    low, high = np.percentile(patch, [1, 99], axis=0)
    low -= step
    high += step
    if min(high - low) < 3 * step:
        return None
    xy = center[[0, 2]]
    if np.min(lateral[mask][selected]) > radius + step:
        return None
    # The object can occlude a strip of its own support. Only infer the missing
    # footprint when nearby, same-height samples surround its center.
    delta = plane[close] - xy
    angles = np.sort(np.arctan2(delta[:, 1], delta[:, 0]))
    surrounds = np.max(np.diff(angles, append=angles[0] + 2 * np.pi)) < np.pi
    if not surrounds and (np.any(xy < low) or np.any(xy > high)):
        return None
    padding = max(0.0, float(max((low - xy + extent).max(), (xy + extent - high).max())))
    if padding > 0 and surrounds and padding <= radius + step:
        low = np.minimum(low, xy - extent - step / 2)
        high = np.maximum(high, xy + extent + step / 2)
    else:
        padding = 0.0
    return height, low, high, np.flatnonzero(mask)[selected], padding, patch


def _landings(patch, surface, center, half, rotation, extent, background, step):
    """Check observed landing quadrants and reject untracked geometry in the descent."""
    xy = center[[0, 2]]
    height = surface["height"]
    side = rotation[np.ix_([0, 2], [0, 2])]
    # The fitted surface is rectangular. Check original measurements for holes
    # and clutter before suggesting any 18 cm transfer on that rectangle.
    radius = 0.18 + np.max(extent) + step
    clutter = background[
        (background[:, 1] > height + max(0.01, 2 * step))
        & (background[:, 1] < height + 2 * half[1] + 0.22)
    ][:, [0, 2]]
    clutter = clutter[(abs(clutter - xy) < radius).all(axis=1)]
    goals = []
    for angle in range(0, 360, 15):
        t = np.deg2rad(angle)
        target = xy + 0.18 * np.array([np.cos(t), np.sin(t)])
        if (target - extent < surface["lo"]).any() or (target + extent > surface["hi"]).any():
            continue
        if (abs((clutter - target) @ side) < half[[0, 2]] + step / 2).all(axis=1).any():
            continue
        delta = (patch - target) @ side / half[[0, 2]]
        nearby = delta[(abs(delta) <= 1).all(axis=1)]
        if len(nearby) >= 8 and len(np.unique(nearby > 0, axis=0)) == 4:
            goals.append(angle)
    return goals


def fit(doc, vertices, faces, labels, views, *, size=None):
    """Update collision proxies in place. Raw geometry and placement deltas stay fixed."""
    step = float(doc["cell_m"])
    vertices = np.asarray(vertices, dtype=float)
    if not 0 < step < 1 or not np.isfinite(vertices).all():
        raise ValueError("Invalid metric mesh")
    if (
        len(labels) != len(faces)
        or len(doc["objects"]) > 24
        or not len(faces)
        or labels.max() > len(doc["objects"])
        or len(faces) != doc.get("triangles", len(faces))
    ):
        raise ValueError("Invalid face labels")
    tri = vertices[faces]
    centers = tri.mean(axis=1)
    bg = tri[labels == 0]
    normals = np.cross(bg[:, 1] - bg[:, 0], bg[:, 2] - bg[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-16)
    basis = _basis(views, normals, doc.get("support"))
    if basis is None:
        for item in doc["objects"]:
            item["contact"] = {"faces": int(np.sum(labels == item["id"])), "support": None}
        return {"status": "insufficient orientation evidence", "matched": 0}
    refined = _refine_basis(centers[labels == 0], normals, basis, step)
    matches, patches = _contacts(doc, centers, labels, normals, basis, step)
    if refined is not basis:
        alternative, surfaces = _contacts(doc, centers, labels, normals, refined, step)

        def supported(items):
            return {i for i, (_, r) in enumerate(items) if r["support"] is not None}

        # A dominant plane may be a sloped floor below a separate shelf.
        # Only switch if the new frame preserves all existing associations.
        if supported(alternative) > supported(matches):
            basis, matches, patches = refined, alternative, surfaces
    result = _publish(doc, matches, patches, basis, step)
    if size is not None:
        from .scan_views import guide

        guide(doc, centers, labels, views, size)
        result["suggested_views"] = sum("position" in item["next_view"] for item in doc["objects"])
    return result


def _contacts(doc, centers, labels, normals, basis, step):
    background = centers[labels == 0] @ basis
    flat = background[abs(normals @ basis[:, 1]) > 0.82]
    patches = []
    matches = []
    for i, item in enumerate(doc["objects"], 1):
        points = centers[labels == i]
        if len(points) < 24 or item["id"] != i:
            raise ValueError("Invalid scan object")
        center, half, axes = _shape(points, basis, step)
        local = center @ basis
        extent = (np.abs(basis.T @ axes) @ half)[[0, 2]]
        result = _patch(flat, local, half, step, extent)
        record = {"faces": len(points), "support": None}
        if result is not None:
            height, lo, hi, indices, padding, patch = result
            count = len(indices)
            gap = local[1] - half[1] - height
            top = local[1] + half[1]
            # Complete or trim only the bottom of the collider, preserving the top.
            half[1] = (top - height) / 2
            local[1] = height + half[1]
            center = basis @ local
            middle = (lo + hi) / 2
            index = len(patches)
            for j, p in enumerate(patches):
                overlap = np.minimum(p["hi"], hi) - np.maximum(p["lo"], lo)
                if (
                    abs(height - p["height"]) < 1.5 * step
                    and np.all(overlap > 0.75 * np.minimum(p["hi"] - p["lo"], hi - lo))
                    and abs(height + gap - p["height"]) <= max(2 * step, min(3 * step, 0.015))
                    and top - p["height"] >= 0.004
                    and np.intersect1d(p["indices"], indices, assume_unique=True).size >= 24
                ):
                    p["lo"] = np.minimum(p["lo"], lo)
                    p["hi"] = np.maximum(p["hi"], hi)
                    p["middle"] = (p["lo"] + p["hi"]) / 2
                    p["count"] = max(count, p["count"])
                    index = j
                    break
            if index == len(patches):
                patches.append(
                    {
                        "height": height,
                        "middle": middle,
                        "lo": lo,
                        "hi": hi,
                        "count": count,
                        "indices": indices,
                    }
                )
            else:
                local[1] = (top + patches[index]["height"]) / 2
                half[1] = top - local[1]
                center = basis @ local
                gap += height - patches[index]["height"]
            goals = _landings(
                patch, patches[index], local, half, basis.T @ axes, extent, background, step
            )
            record.update(
                support=index,
                gap_m=float(gap),
                footprint_extension_m=padding,
                transfer_angles=goals,
            )
        shape = {"center": center.tolist(), "half": half.tolist(), "rotation": axes.tolist()}
        matches.append((shape, record))
    return matches, patches


def _publish(doc, matches, patches, basis, step):
    if not patches:
        doc.pop("supports", None)
        for item, (shape, record) in zip(doc["objects"], matches, strict=True):
            item.update(box=shape, contact=record)
        return {"status": "no local support", "matched": 0}
    supports = []
    for patch in patches:
        x, z = patch["middle"]
        a, b = (patch["hi"] - patch["lo"]) / 2
        thickness = max(0.01, step)
        supports.append(
            {
                "center": (basis @ [x, patch["height"] - thickness / 2, z]).tolist(),
                "half": [float(a), float(thickness / 2), float(b)],
                "rotation": basis.tolist(),
                "faces": patch["count"],
            }
        )
    doc["supports"] = supports
    doc["support"] = max(supports, key=lambda s: s["faces"])
    for item, (shape, record) in zip(doc["objects"], matches, strict=True):
        item.update(box=shape, contact=record)
    return {
        "status": "fitted",
        "matched": sum(r["support"] is not None for _, r in matches),
        "surfaces": len(supports),
        "up": basis[:, 1].tolist(),
    }


def refit(source, output):
    """Refit existing survey ZIPs on CPU without changing pixels or mesh bytes."""
    import trimesh

    source, output = Path(source), Path(output)
    if output.suffix.lower() != ".zip" or output.exists():
        raise ValueError("Choose a new .zip output")
    limit = 220 * 1024**2
    if source.stat().st_size > limit:
        raise ValueError("Expected a survey ZIP up to 220 MiB")
    try:
        with ZipFile(source) as z:
            members = z.infolist()
            if (
                len(members) > 40
                or len(set(z.namelist())) != len(members)
                or sum(f.file_size for f in members) > limit
                or any(f.compress_type or "/" in f.filename or "\\" in f.filename for f in members)
                or z.getinfo("scene.json").file_size > 65536
                or z.getinfo("review.json").file_size > 524288
                or z.getinfo("faces.u8").file_size > 2000000
            ):
                raise ValueError("Unsupported survey archive")
            doc = json.loads(z.read("scene.json"))
            files = {f.filename: z.read(f) for f in members if f.filename != "scene.json"}
            for key, data in files.items():
                if hashlib.sha256(data).hexdigest() != doc["sha256"][key]:
                    raise ValueError("Survey checksum mismatch")
            report = json.loads(files["review.json"])
            if (
                doc["schema"] != "robovision/hybrid/1"
                or doc["frame"] != "first_camera_gltf"
                or doc["units"] != "m"
                or report["schema"] != "robovision/video-survey/1"
                or report["frames"] != doc["input_frames"]
                or len(report["views"]) != len(report["frames"])
            ):
                raise ValueError("Mismatched survey frames")
            mesh = trimesh.load(
                io.BytesIO(files["room.glb"]),
                file_type="glb",
                force="mesh",
                process=False,
                skip_materials=True,
            )
            labels = np.frombuffer(files["faces.u8"], np.uint8)
            summary = fit(
                doc, mesh.vertices, mesh.faces, labels, report["views"], size=report.get("size")
            )
    except (BadZipFile, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("Expected an intact video survey ZIP") from exc
    if not summary["matched"] and not summary.get("suggested_views"):
        raise ValueError(summary["status"])
    manifest = json.dumps(doc, allow_nan=False, separators=(",", ":"))
    if len(manifest) > 65536:
        raise ValueError("Survey metadata exceeds 64 KiB")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "corrected.zip"
        with ZipFile(path, "x") as z:
            z.writestr("scene.json", manifest)
            for k, data in files.items():
                z.writestr(k, data)
        if path.stat().st_size > limit:
            raise ValueError("Survey exceeds 220 MiB")
        output.hardlink_to(path)
    return {
        "output": str(output),
        **summary,
        "objects": [
            {"id": o["id"], **o["contact"], "next_view": o.get("next_view")} for o in doc["objects"]
        ],
    }

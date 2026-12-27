"""An aligned Gaussian, textured triangle and collision representation of one video."""

import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from . import room_mesh
from .camera import MissingSupport, _anchor_scale, _plane, _points
from .gaussian_video import write_scene
from .registration import Registration
from .rgbmap import Sweep
from .segment import Segmenter
from .surface import textured_glb
from .tracking import associate, detections
from .video import Keyframe
from .world import _project

# The PLY uses OpenCV camera coordinates. The GLB, colliders and Studio use glTF.
CV_TO_GL = np.array([1.0, -1.0, -1.0])
SCHEMA = "robovision/hybrid/1"


def rescale(sweep, vertices, anchor, distance=None):
    """Apply one scale to the optimized camera path, depth, splat centers and sigmas."""
    if distance is not None:
        if anchor is not None:
            raise ValueError("Choose one depth or one distance")
        first = sweep.frames[0]
        scale, _ = _anchor_scale(first.depth, [distance], intrinsics=first.intrinsics)
    elif anchor is not None:
        scale = sweep.scale(anchor)
    else:
        return sweep, vertices, 1.0
    frames = tuple(replace(f, depth=f.depth * scale) for f in sweep.frames)
    poses = sweep.poses.copy()
    poses[:, :3, 3] *= scale
    vertices = vertices.copy()
    vertices[:, :3] *= scale
    vertices[:, 7:10] += np.log(scale)
    return Sweep(frames, poses), vertices, float(scale)


def track(sweep, ids, detector):
    keys = [Keyframe(i, f, 0, 1) for i, f in zip(ids, sweep.frames, strict=True)]
    reg = Registration(tuple(np.linalg.inv(sweep.poses)), (), "estimated")
    detected = detections(keys, detector, threshold=0.65)
    tracks = associate(keys, detected, registration=reg)
    # Leave broad supports in the fixed background. Require independent observations.
    candidates = [
        t
        for t in tracks
        if t.label not in {"dining table", "bed", "couch", "person"}
        and len(t.observations.keys() - set(t.recovered)) >= 2
    ]
    return sorted(candidates, key=lambda t: -len(t.observations))[:24]


def label_points(views, points, tracks, step):
    """Depth-gated multiview voting in source pixels, with 0 reserved for background."""
    result = np.zeros(len(points), np.uint8)
    if not tracks:
        return result
    masks = []
    for i, (_, _, z, _) in enumerate(views):
        mask = np.zeros(z.shape, np.uint8)
        items = [(j, t.observations[i]) for j, t in enumerate(tracks, 1) if i in t.observations]
        for j, item in sorted(items, key=lambda pair: pair[1].score):
            mask[item.mask] = j
        masks.append(mask)
    active = np.array([[i in t.observations for i in range(len(views))] for t in tracks])
    for start in range(0, len(points), 100000):
        batch = points[start : start + 100000]
        votes = np.zeros((len(batch), len(tracks) + 1), np.uint8)
        visible = np.zeros((len(batch), len(views)), bool)
        for i, ((k, pose, z, _), mask) in enumerate(zip(views, masks, strict=True)):
            idx, (x, y), d = _project(batch, k, pose, z.shape)
            observed = z[y, x]
            # Reject votes from the other side of a depth discontinuity.
            # The previous 4.5% band let foreground masks paint nearby walls.
            valid = (observed > 0) & (abs(observed - d) < np.maximum(1.5 * step, 0.012 * d))
            visible[idx[valid], i] = True
            votes[idx[valid], mask[y[valid], x[valid]]] += 1
        label = votes[:, 1:].argmax(axis=1) + 1
        score = votes[np.arange(len(batch)), label]
        # Missing detections are common. Require a majority among object
        # observations and independent confirmation for contested surfaces.
        foreground = votes[:, 1:].sum(axis=1)
        observed = (visible & active[label - 1]).sum(axis=1)
        confirmed = (score >= 2) | (visible.sum(axis=1) == 1)
        accepted = confirmed & (2 * score > foreground) & (2 * score >= observed)
        result[start : start + len(batch)] = np.where(accepted, label, 0)
    return result


def support(points, step, first):
    """Fit a finite horizontal support to observed mesh samples below camera zero."""
    try:
        k, _, z, _ = first
        y, x = np.nonzero(np.isfinite(z) & (z > 0))
        lower = y >= z.shape[0] // 2
        normal, height, ratio = _plane(_points(x[lower], y[lower], z[y[lower], x[lower]], k))
    except MissingSupport:
        return None
    up = np.array(normal) * CV_TO_GL
    right = np.cross(up, [0, 0, 1])
    right /= np.linalg.norm(right)
    axes = np.column_stack([right, up, np.cross(right, up)])
    coordinates = (points * CV_TO_GL) @ axes
    patch = coordinates[np.abs(coordinates[:, 1] + height) < max(step * 1.5, 0.012)]
    if len(patch) < max(32, 0.02 * len(points)):
        return None
    height = -np.median(patch[:, 1])
    low, high = np.percentile(patch, [1, 99], axis=0)
    low[1], high[1] = -height - max(step, 0.01), -height
    if np.min(high - low) < 0.001:
        return None
    return {
        "center": (axes @ ((low + high) / 2)).tolist(),
        "half": ((high - low) / 2).tolist(),
        "rotation": axes.tolist(),
        "inlier_fraction": ratio,
    }


def keep_component(points, labels, step):
    """Discard isolated clusters from occluded or mismatched views of the same track."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    for label in np.unique(labels):
        if not label:
            continue
        index = np.flatnonzero(labels == label)
        cells, inverse = np.unique(
            np.floor(points[index] / (1.5 * step)), axis=0, return_inverse=True
        )
        tree = cKDTree(cells)
        graph = tree.sparse_distance_matrix(tree, 1.75, output_type="coo_matrix")
        _, components = connected_components(graph, directed=False)
        groups = components[inverse.ravel()]
        labels[index[groups != np.bincount(groups).argmax()]] = 0


def box(points, basis, step):
    # A robust horizontal oriented box. Trim stray mask pixels from the extent.
    local = points @ basis
    lo, hi = np.percentile(local, [2, 98], axis=0)
    trimmed = local[((local >= lo) & (local <= hi)).all(axis=1)]
    if len(trimmed) < 8:
        return None
    _, eig = np.linalg.eigh(np.cov(trimmed[:, [0, 2]].T))
    x, z = eig[:, -1]
    rotation = basis @ np.array([[x, 0, -z], [0, 1, 0], [z, 0, x]])
    low, high = np.percentile(points @ rotation, [2, 98], axis=0)
    half = np.maximum((high - low) / 2, max(0.005, step / 2))
    return {
        "center": (rotation @ ((low + high) / 2)).tolist(),
        "half": half.tolist(),
        "rotation": rotation.tolist(),
    }


def depth_hashes(sweep):
    return [
        hashlib.sha256(np.asarray(f.depth, dtype="<f8").tobytes()).hexdigest() for f in sweep.frames
    ]


def build(
    output,
    vertices,
    sweep,
    ids,
    *,
    resolution=160,
    anchor=None,
    detector=None,
    distance=None,
    review=False,
    holdout=None,
    refinement=None,
    measured_depth=False,
):
    sweep, vertices, factor = rescale(sweep, vertices, anchor, distance)
    if refinement is not None:
        factor *= refinement[1]["input_scale"]
    views = [
        (np.array(f.intrinsics), p, f.depth, Image.fromarray(f.rgb))
        for f, p in zip(sweep.frames, sweep.poses, strict=True)
    ]
    tracks = track(sweep, ids, detector if detector is not None else Segmenter(device="cuda"))
    xyz, faces, step = room_mesh.surface(views, resolution)
    atlas, xyz, faces, uv, used = room_mesh.texture(views, xyz, faces, step)
    # Filter after float32 conversion to keep GLB and collision indexing identical.
    gl = (xyz * CV_TO_GL).astype(np.float32)
    a, b, c = gl[faces].transpose(1, 0, 2)
    faces = faces[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-10]
    if not len(faces):
        raise ValueError("No usable mesh triangles")
    centers = xyz[faces].mean(axis=1)
    points = np.vstack((centers, vertices[:, :3]))
    labels = label_points(views, points, tracks, step)
    keep_component(points, labels, step)
    tri, gauss = labels[: len(faces)], labels[len(faces) :]
    plane = support(centers[tri == 0], step, views[0])
    basis = np.array(plane["rotation"]) if plane else np.eye(3)
    remap = np.zeros(len(tracks) + 1, np.uint8)
    objects = []
    for j, t in enumerate(tracks, 1):
        points = centers[tri == j] * CV_TO_GL
        if len(points) < 24 or np.count_nonzero(gauss == j) < 24:
            continue
        shape = box(points, basis, step)
        if shape is None:
            continue
        remap[j] = len(objects) + 1
        objects.append(
            {
                "id": len(objects) + 1,
                "track": t.name,
                "label": t.label,
                "views": len(t.observations),
                "box": shape,
            }
        )
    # textured_glb accepts Z-up vertices and rotates them into glTF on export.
    mesh = textured_glb(atlas, xyz[:, [0, 2, 1]] * [1, 1, -1], faces, uv)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        ply = Path(folder) / "scene.ply"
        write_scene(ply, vertices, sweep, ids)
        files = {
            "scene.ply": ply.read_bytes(),
            "room.glb": mesh,
            "faces.u8": remap[tri].tobytes(),
            "splats.u8": remap[gauss].tobytes(),
        }
        summary = {}
        if review:
            from .survey.video import review_files

            review_data, summary = review_files(sweep, ids, holdout, refinement)
            files.update(review_data)
        doc = {
            "schema": SCHEMA,
            "units": "m",
            "frame": "first_camera_gltf",
            "ply_to_gltf": CV_TO_GL.tolist(),
            "scale_source": "anchor" if anchor is not None or distance is not None else "estimated",
            "scale_factor": factor,
            "anchor": anchor,
            "distance": distance,
            "input_frames": ids,
            "gaussians": len(vertices),
            "triangles": len(faces),
            "texture_views": used,
            "cell_m": float(step),
            "objects": objects,
            "support": plane,
            "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
        }
        if measured_depth:
            doc["depth_sha256"] = depth_hashes(sweep)
        if review and objects:
            from .scan_support import fit
            from .survey.video import cameras

            summary["contact_fit"] = fit(
                doc, gl.astype(float), faces, remap[tri], cameras(sweep), size=views[0][3].size
            )
        bundle = Path(folder) / "scene.zip"
        with ZipFile(bundle, "x") as archive:
            manifest = json.dumps(doc, allow_nan=False, separators=(",", ":"))
            if len(manifest) > 65536:
                raise ValueError("Survey metadata exceeds 64 KiB")
            archive.writestr("scene.json", manifest)
            for key, data in files.items():
                archive.writestr(key, data)
        output.hardlink_to(bundle)
    return {
        "triangles": len(faces),
        "objects": len(objects),
        "scale_source": doc["scale_source"],
        "support": doc["support"] is not None,
        **summary,
    }


def collision_scene(path):
    """Return a RoboPhysics static triangle scene with a named surface per track."""
    import trimesh
    from robophysics.mesh import TriangleMesh
    from robophysics.scene import StaticScene

    with ZipFile(path) as archive:

        def read(key, limit):
            entry = archive.getinfo(key)
            if entry.compress_type != 0 or entry.file_size > limit:
                raise ValueError("Unsupported scene entry")
            return archive.read(entry)

        doc = json.loads(read("scene.json", 65536))
        if doc["schema"] != SCHEMA:
            raise ValueError("Invalid scene schema")
        raw = read("room.glb", 128 * 1024 * 1024)
        labels = read("faces.u8", 2000000)
        for key, data in (("room.glb", raw), ("faces.u8", labels)):
            if hashlib.sha256(data).hexdigest() != doc["sha256"][key]:
                raise ValueError("Scene checksum mismatch")
    mesh = trimesh.load(
        io.BytesIO(raw), file_type="glb", force="mesh", process=False, skip_materials=True
    )
    ids = np.frombuffer(labels, dtype=np.uint8)
    names = ["background", *(o["track"] for o in doc["objects"])]
    if len(ids) != len(mesh.faces) or not len(ids) or ids.max() >= len(names):
        raise ValueError("Face labels do not match geometry")
    count = len(names) - 1
    transforms = np.broadcast_to(np.eye(4), (count, 4, 4))
    if "placements" in doc:
        placements = np.asarray(doc["placements"], float)
        if count == 0 and placements.shape == (0,):
            placements = placements.reshape(0, 16)
        if placements.shape != (count, 16) or not np.isfinite(placements).all():
            raise ValueError("Invalid object placements")
        transforms = placements.reshape(count, 4, 4).transpose(0, 2, 1)
    for m in transforms:
        rotation = m[:3, :3]
        if (
            not np.allclose(m[3], [0, 0, 0, 1])
            or np.linalg.det(rotation) < 0
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
        ):
            raise ValueError("Expected rigid placements")
    shapes = []
    for i, name in enumerate(names):
        faces = mesh.faces[ids == i]
        if len(faces):
            used, back = np.unique(faces.ravel(), return_inverse=True)
            vertices = mesh.vertices[used]
            if i:
                m = transforms[i - 1]
                vertices = vertices @ m[:3, :3].T + m[:3, 3]
            shapes.append(TriangleMesh(vertices, back.reshape(-1, 3), name=name))
    return StaticScene(shapes)

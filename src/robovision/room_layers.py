"""Separate stationary objects and a local planar support from one posed scan."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.spatial import ConvexHull, QhullError, cKDTree

from . import room_mesh
from .camera import calibrate
from .movie import assemble
from .recording import Recording, Writer, _digest, encode, publish, world_from_first
from .registration import Frame, Registration
from .scene import Scene
from .segment import Instance, Segmenter
from .tracking import Track, associate, detections
from .validation import validate
from .video import Keyframe


def _aligned(take, views, rows):
    frames = [
        Keyframe(row["frame"], Frame(np.asarray(photo), k, depth=z), 0, 1)
        for row, (k, _, z, photo) in zip(rows, views, strict=True)
    ]
    poses = tuple(np.linalg.inv(pose) @ views[0][1] for _, pose, _, _ in views)
    scale = (take.data.get("calibration") or {}).get("scale_source", "unknown")
    return frames, Registration(poses, (), scale)


def track_room(recording, output, *, device="cpu", threshold=0.65, detector=None):
    """Attach tracks without estimating camera motion or resizing the frames again."""
    take = Recording.load(recording)
    rows = take.data["frames"]
    if take.data["entities"] or "scene.json" in take.data["sha256"]:
        raise ValueError("Use a room scan without existing tracks or scene assets")
    with publish(output) as root:
        views = list(room_mesh._views(take))
        frames, alignment = _aligned(take, views, rows)
        model = Segmenter(device=device) if detector is None else detector
        found = detections(frames, model, threshold=threshold)
        tracks = associate(frames, found, registration=alignment)
        writer = Writer(root, "scan")
        for row in rows:
            item = {**row, "objects": {}}
            for key, suffix in (("rgb", ".png"), ("depth_m", ".npy")):
                name = f"frames/{row['frame']:08d}{suffix}"
                (root / name).write_bytes(take.read(row[key]))
                item[key] = writer.store(name)
            writer.frames.append(item)
        entities = {}
        for track in tracks:
            entities[track.name] = {"label": track.label, "views": len(track.observations)}
            for i, instance in track.observations.items():
                writer.observe(
                    writer.frames[i], track.name, instance, recovered=i in track.recovered
                )
        doc = {
            **take.data,
            "source_recording": take.id,
            "tracking": {
                "method": "maskrcnn" if detector is None else "custom",
                "threshold": threshold,
            },
            "entities": entities,
            "frames": writer.frames,
            "sha256": writer.files,
        }
        (root / "recording.json").write_bytes(encode(doc) + b"\n")
        return {"recording": Recording.load(root).id, "frames": len(rows), "tracks": entities}


def _selection(take, names):
    if (
        not names
        or len(set(names)) != len(names)
        or any(
            not name.isidentifier()
            or name in {"room_background", "world"}
            or name not in take.data["entities"]
            for name in names
        )
    ):
        raise ValueError("Select distinct track IDs from recording.json")
    indices = [
        i for i, row in enumerate(take.data["frames"]) if set(names) <= row["objects"].keys()
    ]
    if len(indices) < 2:
        raise ValueError("Need two or more views with masks for every selected object")
    tracks = []
    for name in names:
        track = Track(name)
        for i, index in enumerate(indices):
            obs = take.data["frames"][index]["objects"][name]
            mask = Image.open(BytesIO(take.read(obs["mask"]))).convert("L")
            if list(mask.size) != take.data["size"]:
                raise ValueError("Object mask does not align with the camera")
            track.observations[i] = Instance(obs["label"], obs["score"], np.asarray(mask) > 0)
        tracks.append(track)
    return indices, tracks


def _support(views, masks, poses):
    # Only observed pixels can donate color. Bound the tree size for large scans.
    points, colors = [], []
    for (k, _, z, photo), mask, p in zip(views, masks, poses, strict=True):
        v, u = np.nonzero(~mask & np.isfinite(z) & (z > 0))
        rays = np.column_stack(((u - k[2]) / k[0], (v - k[3]) / k[1], np.ones(len(v))))
        xyz = (rays * z[v, u, None]) @ p[:3, :3].T + p[:3, 3]
        ids = np.flatnonzero(abs(xyz[:, 2]) < 0.008)
        ids = ids[:: max(1, len(ids) // 25000)]
        points.append(xyz[ids, :2])
        colors.append(np.asarray(photo)[v[ids], u[ids]])
    xy = np.vstack(points)
    if len(xy) < 64:
        raise ValueError("Insufficient visible support near the fitted plane")
    try:
        hull = ConvexHull(xy)
    except QhullError as error:
        raise ValueError("Degenerate support footprint") from error
    return cKDTree(xy), np.vstack(colors), hull.equations


def _clear(view, mask, pose, support):
    """Erase foreground pixels from both depth fusion and the full image atlas."""
    tree, colors, planes = support
    k, original, depth, photo = view
    rgb = np.array(photo)
    z = depth.copy()
    z[mask] = 0
    rgb[mask] = 0
    v, u = np.nonzero(mask)
    rays = np.column_stack(((u - k[2]) / k[0], (v - k[3]) / k[1], np.ones(len(v))))
    directions = rays @ pose[:3, :3].T
    d = -pose[2, 3] / np.minimum(directions[:, 2], -1e-6)
    eligible = (directions[:, 2] < -0.05) & (d > 0)
    observed = depth[v, u]
    eligible &= ~np.isfinite(observed) | (d >= observed - 0.008)
    xy = pose[:2, 3] + d[:, None] * directions[:, :2]
    distance, nearest = tree.query(xy, distance_upper_bound=0.12)
    eligible &= np.isfinite(distance)
    for a, b, c in planes:
        eligible &= a * xy[:, 0] + b * xy[:, 1] + c <= 0
    y, x = v[eligible], u[eligible]
    z[y, x] = d[eligible]
    rgb[y, x] = colors[nearest[eligible]]
    provenance = mask.astype(np.uint8) * 127
    provenance[y, x] = 255
    return (k, original, z, Image.fromarray(rgb)), provenance


def _combined(root, scene):
    """Place each local Y-up GLB in the same Y-up scene without merging nodes."""
    import trimesh

    y_up = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
    camera_from_glb = np.diag([1, -1, -1, 1])
    background = y_up @ world_from_first(scene.camera) @ camera_from_glb
    combined = trimesh.Scene()
    combined.add_geometry(
        trimesh.load_scene(root / "room.glb", process=False).to_geometry(),
        node_name="room_background",
        transform=background,
    )
    for node in scene.nodes:
        visual = trimesh.load_scene(BytesIO(node.visual), file_type="glb", process=False)
        combined.add_geometry(
            visual.to_geometry(), node_name=node.name, transform=y_up @ node.place.root @ y_up.T
        )
    glb = combined.export(file_type="glb")
    (root / "layers.glb").write_bytes(glb)
    return {"asset": _digest(glb), "background_transform": background.tolist()}


def split(
    recording,
    output,
    *,
    select,
    up=None,
    height=None,
    resolution=180,
    object_resolution=48,
    steps=0,
):
    """Recover selected rigid bodies, keeping the masked background out of physics."""
    take = Recording.load(recording)
    with publish(output) as root:
        indices, tracks = _selection(take, select)
        rows = [take.data["frames"][i] for i in indices]
        views = [view for i, view in enumerate(room_mesh._views(take)) if i in indices]
        frames, alignment = _aligned(take, views, rows)
        masks = [
            binary_dilation(np.logical_or.reduce([t.observations[i].mask for t in tracks]))
            for i in range(len(views))
        ]
        k, _, z, photo = views[0]
        camera, _, calibration = calibrate(
            photo, z, intrinsics=k, up=up, height=height, plane_mask=~masks[0]
        )
        scene = assemble(
            frames,
            tracks,
            alignment,
            up=camera.up,
            height=camera.height_m,
            tabletop=True,
            resolution=object_resolution,
            min_views=2,
            budget=0,
        )
        if set(select) != {n.name for n in scene.nodes}:
            raise ValueError(
                f"Cannot extract every selected object: {scene.evidence['rejected_tracks']}"
            )
        scene.evidence.update(
            source="room_split",
            recording=take.id,
            frames=[row["frame"] for row in rows],
            height_source=calibration["height"],
            up=calibration["up"],
            support="ground_plane",
        )
        scene._write(root)
        scene = Scene.load(root)
        check = validate(scene, steps=steps)
        (root / "validation.json").write_bytes(encode(check))
        poses = [world_from_first(camera) @ np.linalg.inv(p) for p in alignment.poses]
        support = _support(views, masks, poses)
        cleared, inferred, changes = [], [], []
        (root / "edits").mkdir()
        for row, view, mask, pose in zip(rows, views, masks, poses, strict=True):
            background, edits = _clear(view, mask, pose, support)
            cleared.append(background)
            inferred.append(edits == 255)
            path = f"edits/{row['frame']:08d}.png"
            Image.fromarray(edits).save(root / path)
            changes.append(
                {
                    "frame": row["frame"],
                    "mask": path,
                    "sha256": _digest((root / path).read_bytes()),
                    "plane_pixels": int((edits == 255).sum()),
                    "unknown_pixels": int((edits == 127).sum()),
                }
            )
        mesh = room_mesh._write(take, root, cleared, resolution, inferred=inferred)
        report = {
            "schema": "robovision/room-layers/1",
            "recording": take.id,
            "scale_source": alignment.scale_source,
            "reference_frame": rows[0]["frame"],
            "omitted_frames": [
                r["frame"] for i, r in enumerate(take.data["frames"]) if i not in indices
            ],
            "objects": list(select),
            "background": mesh["asset"],
            "layers": _combined(root, scene),
            "scene": _digest((root / "scene.json").read_bytes()),
            "validation": _digest((root / "validation.json").read_bytes()),
            "issues": check["issues"],
            "simulation": check["simulation"]["status"],
            "edits": changes,
        }
        (root / "layers.json").write_bytes(encode(report))
        return report


def register(commands):
    track = commands.add_parser("room-tracks", help="Detect and track objects in a posed room scan")
    track.add_argument("--threshold", type=float, default=0.65)
    track.add_argument("--device", default="cpu")
    layers = commands.add_parser("room-split", help="Extract tracked bodies on one flat support")
    layers.add_argument("--select", nargs="+", required=True, help="Track IDs to extract together")
    layers.add_argument("--up", type=float, nargs=3, help="Up in the first shared camera")
    layers.add_argument(
        "--height", type=float, help="First shared camera height above support in metres"
    )
    layers.add_argument("--resolution", type=int, default=180)
    layers.add_argument("--object-resolution", type=int, default=48)
    layers.add_argument("--steps", type=int, default=0, help="Optional RoboPhysics gravity steps")
    for command in (track, layers):
        command.add_argument("recording", type=Path)
        command.add_argument("-o", "--output", type=Path, required=True)

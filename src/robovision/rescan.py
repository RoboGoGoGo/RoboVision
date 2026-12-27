"""Re-fuse calibrated RGB-D captures in a fixed first-camera coordinate system."""

import hashlib
import io
from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import hybrid, room_mesh
from .gaussian_video import seeds
from .recording import Recording
from .registration import Frame
from .rgbmap import Sweep
from .scan_views import Camera, Gaps
from .survey.rebuild import inputs
from .survey.video import _jpeg, cameras


def recording(path):
    take = Recording.load(path)
    ids = [row["frame"] for row in take.data["frames"]]
    if len(ids) < 3 or ids != sorted(set(ids)) or ids[0] < 0 or ids[-1] >= 1800:
        raise ValueError("Use at least three ordered scan frames numbered 0–1799")
    views = list(room_mesh._views(take))
    frames = tuple(Frame(np.asarray(photo), k, depth=z) for k, _, z, photo in views)
    poses = np.stack([pose for _, pose, _, _ in views])
    return Sweep(frames, np.linalg.inv(poses[0]) @ poses), ids


def subset(sweep, ids, selected):
    if (
        len(ids) != len(sweep.frames)
        or ids != sorted(set(ids))
        or not 3 <= len(selected) <= 32
        or selected != sorted(set(selected))
        or selected[0] != ids[0]
        or not set(selected) <= set(ids)
    ):
        raise ValueError("Use 3–32 distinct recorded frames in order, including the first")
    indices = [ids.index(i) for i in selected]
    return Sweep(tuple(sweep.frames[i] for i in indices), sweep.poses[indices])


def build(path, sweep, ids, detector, *, resolution=192):
    """Use measured RGB-D splats for a CPU preview, keeping camera poses and units fixed."""
    if not 3 <= len(ids) <= 32 or len(ids) != len(sweep.frames) or ids != sorted(set(ids)):
        raise ValueError("Expected 3–32 ordered frame IDs")
    size = sweep.frames[0].rgb.shape
    if min(size[:2]) < 8 or max(size) > 768 or any(f.rgb.shape != size for f in sweep.frames):
        raise ValueError("Supply aligned, equal-sized frames with 8–768 pixels per side")
    xyz, rgb, radii = seeds(sweep, 120000)
    vertices = np.zeros((len(xyz), 14), np.float32)
    vertices[:, :3] = xyz
    vertices[:, 3:6] = (rgb - 0.5) / 0.28209479177
    vertices[:, 7:10] = np.log(1.45 * radii[:, None])
    vertices[:, 10] = 1
    z = sweep.frames[0].depth
    y, x = np.nonzero(np.isfinite(z) & (z > 0))
    j = np.argmin((y - z.shape[0] // 2) ** 2 + (x - z.shape[1] // 2) ** 2)
    u, v = int(x[j]), int(y[j])
    patch = z[max(0, v - 5) : v + 6, max(0, u - 5) : u + 6]
    anchor = [u, v, float(np.median(patch[np.isfinite(patch) & (patch > 0)]))]
    return hybrid.build(
        path,
        vertices,
        sweep,
        ids,
        review=True,
        detector=detector,
        resolution=resolution,
        anchor=anchor,
        measured_depth=True,
    )


@dataclass
class Scan:
    doc: dict
    centers: np.ndarray
    labels: np.ndarray
    digest: str

    def gaps(self, target):
        return Gaps(self.doc["objects"][target - 1], self.centers, self.labels, self.doc["cell_m"])


def _read(path, sweep, ids):
    """Reject changed source cameras, images and recorded depths before combining captures."""
    import trimesh

    doc, report, _, held, originals = inputs(path)
    if (
        "placements" in doc
        or held
        or doc["frame"] != "first_camera_gltf"
        or doc["units"] != "m"
        or doc["scale_source"] != "anchor"
        or not np.isclose(doc["scale_factor"], 1)
    ):
        raise ValueError("Expected an unedited calibrated survey in metres")
    if not (0 < doc["cell_m"] < np.inf) or len(doc["objects"]) > 24:
        raise ValueError("Invalid scan geometry")
    for item in doc["objects"]:
        index = item["contact"]["support"]
        if index is not None and (type(index) is not int or not 0 <= index < len(doc["supports"])):
            raise ValueError("Unknown support surface")
    used = subset(sweep, ids, doc["input_frames"])
    for i, (frame, actual, expected) in enumerate(
        zip(used.frames, cameras(used), report["views"], strict=True)
    ):
        if any(not np.allclose(actual[k], expected[k], atol=1e-6, rtol=1e-6) for k in actual):
            raise ValueError("Survey and recording cameras differ")
        if _jpeg(Image.fromarray(frame.rgb)) != originals[f"view-{i}.jpg"]:
            raise ValueError("Survey and recording images differ")
    if "depth_sha256" in doc and doc["depth_sha256"] != hybrid.depth_hashes(used):
        raise ValueError("Recorded depth changed")
    with ZipFile(path) as z:
        digest = hashlib.sha256(z.read("scene.json")).hexdigest()

        def layer(name, limit):
            info = z.getinfo(name)
            if info.compress_type or info.file_size > limit:
                raise ValueError("Unsupported scan layer")
            data = z.read(info)
            if hashlib.sha256(data).hexdigest() != doc["sha256"][name]:
                raise ValueError("Scan checksum mismatch")
            return data

        labels = np.frombuffer(layer("faces.u8", 2000000), np.uint8)
        mesh = trimesh.load(
            io.BytesIO(layer("room.glb", 128 * 1024**2)),
            file_type="glb",
            force="mesh",
            process=False,
            skip_materials=True,
        )
    if (
        len(mesh.faces) != len(labels)
        or len(labels) != doc["triangles"]
        or np.any(labels > len(doc["objects"]))
        or not np.isfinite(mesh.vertices).all()
        or any(o["id"] != i or (labels == i).sum() < 24 for i, o in enumerate(doc["objects"], 1))
    ):
        raise ValueError("Invalid labeled geometry")
    return Scan(doc, mesh.triangles_center, labels, digest)


def read(path, sweep, ids):
    """Load an unedited, support-fitted survey and verify the corresponding recording."""
    try:
        return _read(path, sweep, ids)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("Expected a calibrated survey with contact data") from exc


def _overlap(a, b, radius):
    """Fraction of each labeled surface within one and a half cells of each other track."""
    mask = a.labels != 0
    other = b.labels != 0
    labels = a.labels[mask]
    target = np.r_[b.labels[other], np.uint8(0)]
    _, nearest = cKDTree(b.centers[other]).query(a.centers[mask], distance_upper_bound=radius)
    counts = np.zeros((len(a.doc["objects"]) + 1, len(b.doc["objects"]) + 1), int)
    np.add.at(counts, (labels, target[nearest]), 1)
    return counts[1:, 1:] / np.maximum(1, counts[1:].sum(axis=1, keepdims=True))


def correspond(before, after):
    """Only retry unambiguous mutual matches. Detector order can change on re-fusion."""
    radius = 1.5 * max(before.doc["cell_m"], after.doc["cell_m"])
    fwd = _overlap(before, after, radius)
    rev = _overlap(after, before, radius)
    pairs = {}
    for i, row in enumerate(fwd):
        if not len(row):
            break
        j = int(row.argmax())
        if (
            row[j] < 0.5
            or rev[j, i] < 0.25
            or row[j] - np.delete(row, j).max(initial=0) < 0.15
            or rev[j, i] - np.delete(rev[j], i).max(initial=0) < 0.15
        ):
            continue
        pairs[i + 1] = {"id": j + 1, "retained": float(row[j]), "shared": float(rev[j, i])}
    return pairs


def rank(scan, targets, sweep, ids):
    """Score only camera poses and intrinsics of unused frames, never their colors or depths."""
    poses = {
        i: Camera.recorded(v, sweep.frames[0].rgb.shape[1::-1])
        for i, v in zip(ids, cameras(sweep), strict=True)
    }
    seen = [poses[i] for i in scan.doc["input_frames"]]
    scores = {i: 0.0 for i in ids if i not in scan.doc["input_frames"]}
    for target in sorted(set(targets)):
        gaps = scan.gaps(target)
        for i in scores:
            scores[i] += gaps.score(poses[i], seen)
    return scores


def observed(camera, depth, gaps):
    uv, z = camera.project(gaps.points)
    pixel = np.rint(uv * camera.size)
    valid = (z > 0) & (pixel >= 0).all(axis=1) & (pixel < camera.size).all(axis=1)
    x, y = pixel[valid].astype(int).T
    measured = depth[y, x]
    valid[valid] &= (measured > 0) & (abs(measured - z[valid]) <= gaps.radius)
    return valid


def compare(before, after, sweep, ids):
    """Measure the new labeled mesh at the old world points and original tolerance."""
    pairs = correspond(before, after)
    poses = cameras(sweep)
    extra = set(after.doc["input_frames"]) - set(before.doc["input_frames"])
    background = cKDTree(after.centers[after.labels == 0])
    for source, match in pairs.items():
        gaps = before.gaps(source)
        body = cKDTree(after.centers[after.labels == match["id"]])
        measured = np.zeros(len(gaps.points), bool)
        for i in extra:
            j = ids.index(i)
            frame = sweep.frames[j]
            measured |= observed(
                Camera.recorded(poses[j], frame.rgb.shape[1::-1]), frame.depth, gaps
            )
        for name, tree, region in (
            ("object", body, slice(0, gaps.body)),
            ("surface", background, slice(gaps.body, None)),
        ):
            known = ~gaps.missing[region]
            present = tree.query(gaps.points[region])[0] <= gaps.radius
            added = present & ~known
            match[name] = {
                "samples": len(known),
                "before": int(known.sum()),
                "after": int(present.sum()),
                "added": int(added.sum()),
                "confirmed": int((added & measured[region]).sum()),
                "lost": int((known & ~present).sum()),
            }
    return pairs

"""Registered ARKitScenes supervision. No pose, depth or box is an inference input."""

import argparse
import hashlib
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

H, W = 192, 256
S = 4
Y, X = np.mgrid[:H, :W]
SAMPLE = np.s_[S // 2 :: S, S // 2 :: S]


def rays(intrinsics):
    w, h, fx, fy, cx, cy = intrinsics
    if (h, w) != (H, W) or min(fx, fy) <= 0:
        raise ValueError("Unexpected calibration")
    return np.stack([(X - cx) / fx, (Y - cy) / fy, np.ones_like(X)], -1).astype(np.float32)


def project(points, intrinsics):
    """Project camera points into full-resolution pixel coordinates."""
    _, _, fx, fy, cx, cy = intrinsics
    x, y, z = points.T
    u = np.rint(fx * x / z.clip(0.01) + cx).astype(int)
    v = np.rint(fy * y / z.clip(0.01) + cy).astype(int)
    valid = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u, v, valid


def transfer(a, b):
    """Map camera a to camera b using world-to-camera extrinsics."""
    R = b[:3, :3] @ a[:3, :3].T
    return np.column_stack([R, b[:3, 3] - R @ a[:3, 3]])


def instances(points, pose, boxes):
    """Weak point membership, with smaller boxes taking priority in overlaps."""
    xyz = (points - pose[:3, 3]) @ pose[:3, :3]
    ids = np.zeros(points.shape[:2], np.int16)
    for i, box in enumerate(boxes, 1):
        axes = np.array(box["normalizedAxes"]).reshape(3, 3)
        local = (xyz - box["centroid"]) @ axes.T
        inside = (np.abs(local) <= np.array(box["axesLengths"]) * 0.5 + 0.025).all(-1)
        ids[inside] = i
    ids[points[..., 2] <= 0] = -1
    return ids


def behind(depth, pose, K, others):
    """Find another measured surface behind a first hit. Leave missing cells unknown."""
    rear = np.full((H // S, W // S), np.inf, np.float32)
    for points, other_pose in others:
        valid = points[..., 2] > 0
        T = transfer(other_pose, pose)
        xyz = points[valid] @ T[:, :3].T + T[:, 3]
        u, v, ok = project(xyz, K)
        u, v, z = u[ok] // S, v[ok] // S, xyz[ok, 2]
        hit = depth[v, u]
        keep = (hit > 0) & (z > hit + 0.2)
        np.minimum.at(rear, (v[keep], u[keep]), z[keep])
    rear[~np.isfinite(rear)] = 0
    return rear


def records(archive, count):
    """Read frames from a single archive without extracting user-provided paths."""
    names = archive.namelist()

    def read(suffix):
        return archive.read(next(n for n in names if n.endswith(suffix)))

    ann = json.loads(read("_3dod_annotation.json"))
    boxes = sorted(
        [a["segments"]["obbAligned"] for a in ann["data"]],
        key=lambda b: np.prod(b["axesLengths"]),
        reverse=True,
    )
    traj = np.loadtxt(io.BytesIO(read("lowres_wide.traj")))
    photos = sorted(
        [n for n in names if "/lowres_wide/" in n and n.endswith(".png")],
        key=lambda n: float(Path(n).stem.split("_")[-1]),
    )

    def png(name):
        with Image.open(io.BytesIO(archive.read(name))) as f:
            return np.array(f)

    @lru_cache(maxsize=18)
    def frame(i):
        name = photos[i]
        stamp = float(Path(name).stem.split("_")[-1])
        row = traj[np.abs(traj[:, 0] - stamp).argmin()]
        if abs(row[0] - stamp) > 0.006:
            raise ValueError(f"Missing pose for {name}")
        pose = np.column_stack([Rotation.from_rotvec(row[1:4]).as_matrix(), row[4:]]).astype(
            np.float32
        )
        calibration = name.replace("/lowres_wide/", "/lowres_wide_intrinsics/")[:-4] + ".pincam"
        K = np.fromstring(archive.read(calibration), sep=" ", dtype=np.float32)
        depth = png(name.replace("/lowres_wide/", "/lowres_depth/")).astype(np.float32) * 0.001
        depth[(depth < 0.2) | (depth > 8)] = 0
        return depth[..., None] * rays(K), pose, K

    if len(photos) < count + 12:
        raise ValueError("Too few frames in scan")
    for i in np.linspace(0, len(photos) - 13, count, dtype=int):
        pts, pose, K = frame(i)
        target, other, K2 = frame(i + 12)
        observed = pts[SAMPLE]
        depth = observed[..., 2]
        ids = instances(observed, pose, boxes)
        # Exclude the scoring view from all auxiliary depth targets.
        neighbors = (frame(j)[:2] for j in (i - 40, i - 18, i + 18, i + 40) if 0 <= j < len(photos))
        rear = behind(depth, pose, K, neighbors)
        yield {
            "rgb": png(photos[i])[..., :3],
            "depth": depth,
            "ids": ids,
            "rear": rear,
            "K": K,
            "K2": K2,
            "target": target[..., 2],
            "target_rgb": png(photos[i + 12])[..., :3],
            "transform": transfer(pose, other),
            "source": Path(photos[i]).stem,
            "destination": Path(photos[i + 12]).stem,
        }


def validate(rows):
    if {r["fold"] for r in rows} != {"Training", "Validation"}:
        raise ValueError("Need training and validation visits")
    for key in ("visit", "video", "sha256"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Repeated {key}")
    for r in rows:
        if (
            not r["video"].isdecimal()
            or not r["visit"].isdecimal()
            or r["path"] != f"arkitscenes/{r['fold']}/{r['video']}.zip"
        ):
            raise ValueError("Unexpected scan path or identifier")


def prepare(args):
    root, out, row, count = args
    source = root / row["path"]
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != row["sha256"]:
        raise ValueError(f"Checksum mismatch for {source}")
    with zipfile.ZipFile(source) as archive:
        samples = list(records(archive, count))
    data = {key: np.stack([sample[key] for sample in samples]) for key in samples[0]}
    np.savez(out / (row["video"] + ".npz"), **data)
    print(
        row["video"],
        count,
        "frames, foreground",
        round(float((data["ids"] > 0).mean()), 3),
        "behind",
        round(float((data["rear"] > 0).mean()), 3),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("index", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    rows = json.loads(args.index.read_text())
    validate(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(prepare, ((args.root, args.output, row, args.frames) for row in rows)))
    (args.output / "index.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()

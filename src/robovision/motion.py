"""Propose a one-axis mechanism from a registered 3D feature track."""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import roboassets as ra

from .proposals import describe_controls
from .reconstruction import from_manifest


def marker_path(views):
    """Unproject the median masked point in each calibrated RGB-D view."""
    path = []
    for view in views:
        if view.depth is None or isinstance(view.projection, str):
            raise ValueError("Use a tracked marker mask and aligned pinhole depth")
        projection = view.matrix(None)
        v, u = np.nonzero(view.mask & np.isfinite(view.depth) & (view.depth > 0))
        if len(u) < 8:
            raise ValueError("Missing marker depth")
        pixel = np.stack([u, v, np.ones_like(u)])
        xyz = np.linalg.solve(projection[:, :3], pixel * view.depth[v, u] - projection[:, 3, None])
        path.append(np.median(xyz, axis=1))
    return np.array(path)


@dataclass(frozen=True)
class Motion:
    joint: ra.Joint
    positions: tuple
    rms_m: float


def fit_joint(points, *, tolerance=0.001):
    """Fit one opening stroke. Reject static, reversing and non-rigid paths."""
    p = np.asarray(points, dtype=float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or len(p) < 5
        or not np.isfinite(p).all()
        or not 0 < tolerance < np.inf
    ):
        raise ValueError("Supply five or more finite XYZ samples and a positive tolerance")
    if np.linalg.norm(p[-1] - p[0]) < 5 * tolerance:
        raise ValueError("Insufficient net motion for this tolerance")
    origin = p.mean(axis=0)
    local = p - origin
    _, _, axes = np.linalg.svd(local, full_matrices=False)
    axis = axes[0]
    q = (p - p[0]) @ axis
    if q[-1] < 0:
        q, axis = -q, -axis
    pivot = None
    scale = 1.0
    if np.max(np.linalg.norm(p - p[0] - np.outer(q, axis), axis=1)) > tolerance:
        xy = local @ axes[:2].T
        design = np.column_stack((2 * xy, np.ones(len(p))))
        coeff, _, rank, _ = np.linalg.lstsq(design, np.sum(xy**2, axis=1), rcond=None)
        if rank < 3:
            raise ValueError("Degenerate marker track")
        pivot = origin + coeff[:2] @ axes[:2]
        x, y = (xy - coeff[:2]).T
        angle = np.unwrap(np.arctan2(y, x))
        q = angle - angle[0]
        axis = np.cross(axes[0], axes[1])
        if q[-1] < 0:
            axis, q = -axis, -q
        scale = np.linalg.norm(p[0] - pivot)
        if not 0.15 <= q[-1] <= 2 * np.pi or scale < 3 * tolerance:
            raise ValueError("Insufficient or ambiguous hinge sweep")
    if np.any(np.maximum.accumulate(q) - q > tolerance / scale):
        raise ValueError("Trace a single opening stroke without reversals")
    travel = float(q.max())
    q = q.clip(0, travel)
    joint = ra.Joint(
        "motion",
        tuple(axis),
        travel,
        tuple(p[0]),
        pivot=None if pivot is None else tuple(pivot),
        damping=0.06 if pivot is not None else 2.0,
    )
    predicted = np.array([(joint.transform(t) @ np.r_[p[0], 1])[:3] for t in q])
    error = np.linalg.norm(predicted - p, axis=1)
    if error.max() > tolerance:
        raise ValueError("Motion is inconsistent with a single slide or hinge")
    return Motion(joint, tuple(q.tolist()), float(np.sqrt(np.mean(error**2))))


def articulate(base, moving, motion):
    """Use two scans in the initial pose and common coordinate system."""
    if not np.allclose(base.size, moving.size):
        raise ValueError("Both scans must use the same capture volume")
    joint = motion.joint
    parts = []
    for scan, link in ((base, "fixed"), (moving, joint.name)):
        for p in scan.asset.parts:
            parts.append(
                replace(
                    p,
                    name=f"{link}_{p.name}",
                    link=link,
                    center=tuple(p.center + scan.origin),
                    mass=0 if link == "fixed" else p.mass,
                    mass_source=None if link == "fixed" else p.mass_source,
                )
            )
    visible = [p for p in parts if p.link == joint.name and p.visible]

    def offset(p):
        return (np.asarray(joint.handle) - p.center) / p.half

    def distance(p):
        return np.linalg.norm((offset(p) - offset(p).clip(-1, 1)) * p.half)

    host = min(visible, key=distance)
    if distance(host) > 0.05 * np.linalg.norm(moving.size):
        raise ValueError("Initial marker lies outside the moving part")
    actions = ("press",) if joint.pivot is None and joint.travel <= 0.012 else ("grasp", "pull")
    site = ra.Site("control", host.name, actions, tuple(offset(host).clip(-1, 1)))
    return ra.Asset("tracked_fixture", tuple(parts), (joint,), sites=(site,))


def export_motion(manifest, directory):
    path = Path(manifest)
    doc = json.loads(path.read_text())
    motion = fit_joint(doc["trace_m"], tolerance=doc.get("tolerance_m", 0.001))
    asset = articulate(
        from_manifest(path.parent / doc["fixed"]),
        from_manifest(path.parent / doc["moving"]),
        motion,
    )
    data = ra.ggg.dumps(asset, inline=True)
    report = {
        "source": "observed_stroke",
        "travel_source": "observed range",
        "contact_source": "scan envelopes",
        "actions_source": "heuristic",
        "resistance_source": "simulation default",
        "rms_m": motion.rms_m,
        "positions": motion.positions,
        **describe_controls(asset),
    }
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=False)
    (out / "mechanism.ggg").write_bytes(data)
    (out / "motion.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

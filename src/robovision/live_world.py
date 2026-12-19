"""Bounded, session-local world model for a stationary RGB camera."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .kitchen import _axes, _shelf_limits
from .scene import Node, Scene
from .spatial import box
from .tracking import _appearance


def _foot(node):
    bounds = box(node.place)
    return np.r_[bounds.center[:2], bounds.bottom]


def _angle(value):
    return float(np.arctan2(np.sin(value), np.cos(value)))


def _parents(scene):
    """Prefer the actual seat chosen by the solver, then geometric contacts."""
    contacts = {}
    for edge in scene.relations():
        if edge["relation"] in ("on", "mounted_candidate"):
            contacts.setdefault(edge["subject"], []).append(edge["object"])
    parents = {}
    for node in scene.nodes:
        options = contacts.get(node.name, [])
        parent = node.evidence.get("support")
        if node.role == "wall":
            parent = "ground"
        elif not parent:
            parent = "ground" if "ground" in options else next(iter(options), "world")
        parents[node.name] = parent
    return parents


@dataclass
class _Track:
    node: Node
    parent: str
    local: np.ndarray
    yaw: float
    pixels: np.ndarray | None
    color: np.ndarray | None
    quality: float
    confidence: float
    on_top: bool = False
    hits: int = 1
    missed: int = 0
    pending: str | None = None


def _match(track, node, color):
    """Cost for one assignment. Detector order carries no identity information."""
    if track.node.label != node.label or track.node.role != node.role:
        return 10
    if node.role == "wall":
        return 0
    if color is None or track.color is None:
        # An inferred front has no detection mask. Match by position in the fixed frame.
        if color is not None or track.color is not None:
            return 10
        return float(np.linalg.norm(_foot(track.node) - _foot(node)) / 0.45)
    a, b = track.pixels, np.asarray(node.evidence["mask_xyxy"])
    overlap = np.prod(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])))
    iou = overlap / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - overlap)
    distance = np.linalg.norm(np.subtract(track.node.translation, node.translation))
    similarity = float(track.color @ color)
    fixed = node.role == "support"
    if iou < 0.12 and (fixed or distance > 0.55 or similarity < 0.65):
        return 10
    if iou < 0.45 and similarity < 0.25:
        return 10
    return 0.52 * (1 - iou) + 0.28 * (1 - similarity) + 0.2 * min(1, distance / 0.6)


def _assign(tracks, nodes, colors):
    previous = list(tracks.values())
    costs = np.array([[_match(t, n, colors[n.name]) for t in previous] for n in nodes])
    # A private unmatched option per observation prevents invalid pairs stealing a match.
    costs = np.column_stack((costs, np.full((len(nodes), len(nodes)), 0.78)))
    rows, cols = linear_sum_assignment(costs)
    return {
        nodes[i].name: previous[j].node.name
        for i, j in zip(rows, cols, strict=True)
        if j < len(previous)
    }


def _observe(node, name, parent, host, color, old):
    """Measure a bottom center in the observed parent's local frame."""
    local, yaw = _foot(node), node.yaw
    if host:
        local -= _foot(host)
        local[:2] = local[:2] @ _axes(host.yaw)
        yaw = _angle(yaw - host.yaw)
    info = node.evidence
    score = float(info.get("score", 0))
    quality = score - 0.08 * len(info.get("warnings", []))
    pixels = np.asarray(info["mask_xyxy"]) if color is not None else None
    new = _Track(replace(node, name=name), parent, local, yaw, pixels, color, quality, score)
    if host:
        new.on_top = abs(local[2] - box(host.place).half[2] * 2) < 0.003
    if not old:
        return new
    new.hits = old.hits + 1
    new.confidence = 0.75 * old.confidence + 0.25 * score
    # Keep structural geometry rigid and replace loose objects only on stronger evidence.
    fixed = node.role in ("support", "wall")
    if fixed or quality < old.quality + 0.035:
        new.node, new.quality = old.node, old.quality
    if fixed and info.get("shelf_tops_m") and not old.node.evidence.get("shelf_tops_m"):
        new.node = replace(node, name=name)
    if (fixed and old.parent != "world") or (parent != old.parent and old.pending != parent):
        new.local, new.yaw, new.parent = old.local.copy(), old.yaw, old.parent
        new.on_top = old.on_top
        new.pending = parent
    elif parent == old.parent:
        # Smooth small deviations. A clear move should not slide through obstacles.
        if np.linalg.norm(local - old.local) < 0.12:
            alpha = float(np.clip(score * 0.4, 0.1, 0.35))
            new.local = old.local + alpha * (local - old.local)
            new.yaw = _angle(old.yaw + alpha * _angle(yaw - old.yaw))
    return new


def _resolve(tracks):
    """Compose parent poses before children, including temporarily unseen children."""
    done = set()
    visiting = set()

    def solve(name):
        track = tracks[name]
        if name in done:
            return track.node
        visiting.add(name)
        if track.parent in visiting or (
            track.parent not in tracks and track.parent not in ("ground", "world")
        ):
            track.parent = "world"
            track.local, track.yaw = _foot(track.node), track.node.yaw
        xyz = track.local.copy()
        yaw = track.yaw
        if track.parent in tracks:
            host = solve(track.parent)
            if track.on_top:
                xyz[2] = track.local[2] = 2 * box(host.place).half[2]
            elif host.evidence.get("shelf_tops_m"):
                # A shelf can shift in the new depth estimate. Use the retained cabinet.
                levels = host.evidence["shelf_tops_m"]
                level = min(levels[:-1], key=lambda z: abs(z - xyz[2]))
                half = box(track.node.place).half
                radius = half[:2] @ np.abs(_axes(track.yaw))
                lo, hi = _shelf_limits(box(host.place).half, radius)
                if (lo <= hi).all() and abs(level - xyz[2]) < 0.12:
                    xyz[2] = track.local[2] = level
                    xyz[:2] = track.local[:2] = np.clip(xyz[:2], lo, hi)
            xyz[:2] = _axes(host.yaw) @ xyz[:2]
            xyz += _foot(host)
            yaw = _angle(yaw + host.yaw)
        node = track.node
        info = dict(node.evidence, support=track.parent)
        track.node = Node.aligned(
            name, node.label, node.record, xyz, yaw, role=node.role, evidence=info
        )
        visiting.remove(name)
        done.add(name)
        return track.node

    return tuple(solve(name) for name in tracks)


class FixedCameraWorld:
    """Fuse independent kitchen observations in the first successful camera frame."""

    def __init__(self):
        self.camera = None
        self.reference = None
        self.size = None
        self.tracks = {}
        self.structure = None
        self.room_yaw = None
        self.depth_scale = 1.0
        self.sequence = 0
        self.counter = 0

    @staticmethod
    def _signature(frame):
        gray = np.asarray(frame.convert("L").resize((64, 48)), float)
        gray -= gray.mean()
        return gray / max(1, np.linalg.norm(gray))

    def compatible(self, frame):
        """Guard against a changed view. This is not camera pose estimation."""
        return self.reference is None or (
            frame.size == self.size and np.sum(self._signature(frame) * self.reference) >= 0.72
        )

    def update(self, frame, objects, scene):
        if not self.compatible(frame):
            raise ValueError("Camera moved")
        rgb = np.asarray(frame)
        masks = {f"object_{i:03d}": item.mask for i, item in enumerate(objects)}
        colors = {
            n.name: _appearance(rgb, masks[n.name]) if n.name in masks else None
            for n in scene.nodes
        }
        ids = _assign(self.tracks, scene.nodes, colors)
        for n in scene.nodes:
            if n.name not in ids:
                self.counter += 1
                ids[n.name] = f"track_{self.counter:03d}"
        parents = _parents(scene)
        observed = {n.name: n for n in scene.nodes}
        tracks = {}
        for n in scene.nodes:
            name = ids[n.name]
            parent = parents[n.name]
            tracks[name] = _observe(
                n,
                name,
                ids.get(parent, parent),
                observed.get(parent),
                colors[n.name],
                self.tracks.get(name),
            )
        for name, old in self.tracks.items():
            if name not in tracks and old.missed < 3:
                tracks[name] = replace(old, missed=old.missed + 1, pending=None)
        nodes = _resolve(tracks)
        if self.camera is None:
            self.camera, self.size = scene.camera, frame.size
            self.room_yaw = scene.evidence.get("room_yaw_rad")
            self.depth_scale = scene.evidence.get("worktop_scale", 1.0)
            self.reference = self._signature(frame)
        self.tracks = tracks
        self.sequence += 1
        return Scene(self.camera, nodes, {"scale_source": "estimated"}), ids

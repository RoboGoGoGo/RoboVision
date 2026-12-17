"""Portable scene directories. Pose edits stay independent of binary asset definitions."""

import json
import re
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path

import numpy as np
import roboassets as ra

from .camera import Camera

SCHEMA = "robovision/scene/1"


@dataclass(frozen=True)
class Node:
    name: str
    label: str
    record: bytes
    translation: tuple
    yaw: float = 0.0
    role: str = "object"
    evidence: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.name.isidentifier() or self.name == "ground" or not self.label:
            raise ValueError("Choose a nonempty label and identifier other than ground")
        if self.role not in ("object", "support", "wall", "container"):
            raise ValueError("Unknown scene role")
        if not isinstance(self.record, bytes):
            raise ValueError("Provide a binary GGG record")
        place = self.place
        object.__setattr__(self, "translation", place.center)
        object.__setattr__(self, "yaw", float(self.yaw))

    @property
    def place(self):
        return ra.Place(self.name, ra.ggg.loads(self.record), self.translation, self.yaw)

    @classmethod
    def aligned(cls, name, label, record, bottom, yaw=0.0, **kwargs):
        """Align the center of the asset's bottom bounds to a world XYZ target."""
        origin = ra.Place(name, ra.ggg.loads(record), yaw=yaw)
        xyz = np.asarray(bottom, dtype=float)
        if xyz.shape != (3,):
            raise ValueError("Provide a bottom center XYZ")
        bounds = origin.bounds
        shift = xyz - np.r_[bounds.mean(axis=0)[:2], bounds[0, 2]]
        return cls(name, label, record, tuple(shift), yaw, **kwargs)


@dataclass(frozen=True)
class Scene:
    camera: Camera
    nodes: tuple[Node, ...]
    evidence: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "nodes", tuple(self.nodes))
        if not self.nodes or len({n.name for n in self.nodes}) != len(self.nodes):
            raise ValueError("Provide one or more uniquely named objects")

    @property
    def places(self):
        return tuple(n.place for n in self.nodes)

    def relations(self, *, tolerance=0.005):
        from .spatial import relations

        return relations(self.nodes, tolerance)

    def save(self, directory):
        """Publish a new directory with one file per distinct GGG payload."""
        root = Path(directory)
        assets = {}
        rows = []
        for n in self.nodes:
            key = sha256(n.record).hexdigest()
            assets[key] = n.record
            rows.append(
                {
                    "name": n.name,
                    "label": n.label,
                    "asset": key,
                    "translation_m": n.translation,
                    "yaw_rad": n.yaw,
                    "role": n.role,
                    "evidence": n.evidence,
                }
            )
        manifest = {
            "schema": SCHEMA,
            "camera": asdict(self.camera),
            "evidence": self.evidence,
            "objects": rows,
            "relations": self.relations(),
        }
        data = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        root.mkdir(parents=True, exist_ok=False)
        (root / "assets").mkdir()
        for key, record in assets.items():
            (root / "assets" / f"{key}.ggg").write_bytes(record)
        (root / "scene.json").write_text(data, encoding="utf-8")
        return json.loads(data)

    @classmethod
    def load(cls, directory):
        """Read poses, verifying GGG identities. Edits invalidate cached relations."""
        root = Path(directory)
        doc = json.loads((root / "scene.json").read_text(encoding="utf-8"))
        if doc.get("schema") != SCHEMA:
            raise ValueError("Unsupported scene version")
        nodes = []
        cache = {}
        for row in doc["objects"]:
            key = row["asset"]
            if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
                raise ValueError("Invalid asset digest")
            if key not in cache:
                record = (root / "assets" / f"{key}.ggg").read_bytes()
                if sha256(record).hexdigest() != key:
                    raise ValueError("Scene asset digest mismatch")
                cache[key] = record
            nodes.append(
                Node(
                    row["name"],
                    row["label"],
                    cache[key],
                    row["translation_m"],
                    row["yaw_rad"],
                    row["role"],
                    row["evidence"],
                )
            )
        return cls(Camera(**doc["camera"]), tuple(nodes), doc["evidence"])

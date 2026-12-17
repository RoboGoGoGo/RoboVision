"""Portable scene directories. Pose edits stay independent of binary asset definitions."""

import json
import re
import struct
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import roboassets as ra

from .camera import Camera

SCHEMA = "robovision/scene/1"


def _check_visual(data):
    if not isinstance(data, bytes) or len(data) < 20:
        raise ValueError("Expected a binary GLB skin")
    magic, version, size, n, chunk = struct.unpack_from("<4sIII4s", data)
    if (magic, version, size, chunk) != (b"glTF", 2, len(data), b"JSON") or n > len(data) - 20:
        raise ValueError("Invalid GLB skin header")
    doc = json.loads(data[20 : 20 + n].decode("utf-8"))
    if (
        not isinstance(doc, dict)
        or not doc.get("meshes")
        or any("uri" in entry for kind in ("buffers", "images") for entry in doc.get(kind, []))
    ):
        raise ValueError("Use a self-contained GLB mesh with embedded buffers and images")


@dataclass(frozen=True)
class Node:
    name: str
    label: str
    record: bytes
    translation: tuple
    yaw: float = 0.0
    role: str = "object"
    evidence: dict = field(default_factory=dict)
    visual: bytes | None = field(default=None, repr=False)

    def __post_init__(self):
        if not self.name.isidentifier() or self.name == "ground" or not self.label:
            raise ValueError("Choose a nonempty label and identifier other than ground")
        if self.role not in ("object", "support", "wall", "container"):
            raise ValueError("Unknown scene role")
        if not isinstance(self.record, bytes):
            raise ValueError("Provide a binary GGG record")
        place = self.place
        if self.visual is not None:
            _check_visual(self.visual)
            if place.asset.joints:
                raise ValueError("A GLB skin needs a rigid object")
        object.__setattr__(self, "translation", place.center)
        object.__setattr__(self, "yaw", float(self.yaw))

    @property
    def place(self):
        return ra.Place(self.name, ra.ggg.loads(self.record), self.translation, self.yaw)

    @classmethod
    def from_scan(cls, directory, *, name="object", bottom=(0, 0, 0), yaw=0.0, label=None):
        """Place a saved scan without repeating reconstruction or texture baking."""
        root = Path(directory).resolve()

        def read(filename):
            path = (root / filename).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Scan file outside the scan directory")
            return path.read_bytes()

        manifest = read("scan.json")
        report = json.loads(manifest)
        if report.get("schema") != "robovision/scan/1":
            raise ValueError("Unsupported scan schema")
        files = {key: read(key) for key in ("model.ggg", "model.glb")}
        actual = {key: sha256(raw).hexdigest() for key, raw in files.items()}
        warnings = []
        if "sha256" in report:
            if actual != report["sha256"]:
                raise ValueError("Scan checksum mismatch")
        else:
            warnings.append("unverified_scan_files")
        record = files["model.ggg"]
        asset = ra.ggg.loads(record)
        if not np.allclose(np.ptp(asset.bounds, axis=0), report["size_m"], rtol=1e-5, atol=1e-6):
            raise ValueError("Scan dimensions disagree with the GGG asset")
        label = label or report.get("fusion", {}).get("object_label") or name
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Invalid object label")
        return cls.aligned(
            name,
            label,
            record,
            bottom,
            yaw,
            visual=files["model.glb"],
            evidence={
                "geometry": "scan",
                "scan": report,
                "scan_sha256": sha256(manifest).hexdigest(),
                "warnings": warnings,
            },
        )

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

    def skins(self):
        """Load each distinct embedded GLB once for RoboAssets Visuals."""
        cache = {}
        result = {}
        with TemporaryDirectory() as folder:
            for node in self.nodes:
                if node.visual is None:
                    continue
                if node.visual not in cache:
                    path = Path(folder) / f"mesh_{len(cache)}.glb"
                    path.write_bytes(node.visual)
                    cache[node.visual] = ra.import_mesh(path, name="skin")
                imported = cache[node.visual]
                asset = node.place.asset
                if not np.allclose(imported.skin.bounds, asset.bounds, atol=1e-5):
                    raise ValueError(f"GLB and GGG bounds disagree for {node.name}")
                result[node.name] = replace(imported, asset=asset)
        return result

    def save(self, directory):
        """Publish a new directory with one file per distinct GGG or GLB payload."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=False)
        return self._write(root)

    def _write(self, root):
        assets = {}
        rows = []
        for n in self.nodes:
            key = sha256(n.record).hexdigest()
            assets[key + ".ggg"] = n.record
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
            if n.visual is not None:
                digest = sha256(n.visual).hexdigest()
                assets[digest + ".glb"] = n.visual
                rows[-1]["visual"] = digest
        manifest = {
            "schema": SCHEMA,
            "camera": asdict(self.camera),
            "evidence": self.evidence,
            "objects": rows,
            "relations": self.relations(),
        }
        data = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        (root / "assets").mkdir()
        for filename, record in assets.items():
            (root / "assets" / filename).write_bytes(record)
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

        def read(key, suffix):
            if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
                raise ValueError("Invalid asset digest")
            filename = key + suffix
            if filename not in cache:
                record = (root / "assets" / filename).read_bytes()
                if sha256(record).hexdigest() != key:
                    raise ValueError("Scene asset digest mismatch")
                cache[filename] = record
            return cache[filename]

        for row in doc["objects"]:
            nodes.append(
                Node(
                    row["name"],
                    row["label"],
                    read(row["asset"], ".ggg"),
                    row["translation_m"],
                    row["yaw_rad"],
                    row["role"],
                    row["evidence"],
                    read(row["visual"], ".glb") if "visual" in row else None,
                )
            )
        return cls(Camera(**doc["camera"]), tuple(nodes), doc["evidence"])

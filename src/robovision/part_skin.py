"""Render only the observed front-facing patches, registered to their GGG links."""

import json
import struct
from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .face_capture import Face
from .part_preview import _box, on_front, surface_uv
from .parts import _unique
from .recording import _digest
from .scene import _check_visual


def _atlas(raw):
    """Read the single embedded PNG emitted by preview_glb. Never follow external URIs."""
    _check_visual(raw)
    length = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + length], object_pairs_hook=_unique)
    offset = 20 + length
    if len(doc.get("images", [])) != 1 or len(raw) < offset + 8:
        raise ValueError("Need one embedded surface texture")
    image = doc["images"][0]
    index = image.get("bufferView")
    if (
        image.get("mimeType") != "image/png"
        or type(index) is not int
        or not 0 <= index < len(doc.get("bufferViews", []))
    ):
        raise ValueError("Expected an embedded PNG")
    view = doc["bufferViews"][index]
    start, size = view.get("byteOffset", 0), view.get("byteLength")
    length, kind = struct.unpack_from("<I4s", raw, offset)
    if (
        view.get("buffer") != 0
        or kind != b"BIN\0"
        or length + offset + 8 != len(raw)
        or type(start) is not int
        or type(size) is not int
        or size <= 0
        or not 0 <= start <= length - size
    ):
        raise ValueError("Invalid embedded texture bounds")
    position = offset + 8 + start
    with Image.open(BytesIO(raw[position : position + size]), formats=("PNG",)) as texture:
        if max(texture.size) > 512 or texture.mode != "RGB":
            raise ValueError("Expected a bounded RGB face texture")
        return np.array(texture)


@dataclass(frozen=True)
class PartSkin:
    """The single calibrated texture can be shared by different fixture placements."""

    face: Face
    spec: dict
    image: np.ndarray
    digest: str

    @classmethod
    def load(cls, directory):
        root = Path(directory)
        report = json.loads((root / "discovery.json").read_bytes(), object_pairs_hook=_unique)
        if report.get("schema") != "robovision/discovery/1" or not report.get("preview", {}).get(
            "appearance"
        ):
            raise ValueError("Use a discovery bundle exported with appearance")

        def read(name):
            raw = (root / name).read_bytes()
            if _digest(raw) != report["sha256"][name]:
                raise ValueError(f"Checksum mismatch for {name}")
            return raw

        spec = json.loads(read("parts.json"), object_pairs_hook=_unique)["objects"][
            report["object"]
        ]
        texture = _atlas(read("preview.glb"))
        face = Face(np.asarray(report["bounds_m"], float), spec["face"], texture.shape[:2])
        return cls(face, spec, texture, report["sha256"]["model.ggg"])

    def attach(self, visuals, node):
        """Add at most one textured mesh per visible link. Keep original instance labels."""
        import robographics as rg

        if self.digest != _digest(node.record):
            raise ValueError("Surface texture does not match this fixture")
        place = node.place
        front = self.face.normal * 2 + int(self.face.sign > 0)
        groups = defaultdict(list)
        for part in place.asset.parts:
            if on_front(part, self.face, self.spec):
                xyz = next(v for v, _, i in _box(part.size) if i == front)
                groups[part.link].append(xyz + part.center)
        frames = {}
        for link, patches in groups.items():
            points = np.vstack(patches)
            uv = surface_uv(self.face, points)
            mesh = rg.Mesh(
                points + 0.00006 * self.face.outward,
                np.arange(len(points)).reshape(-1, 3),
                uv=uv,
                texture=self.image,
            )
            ident = visuals.labels[f"{node.name}.{link}"]
            frames[link] = visuals.scene.add(
                mesh, rg.Material((255, 255, 255), 0.85), place.root, instance=ident
            )
        return SurfaceDisplay(place, frames)


class SurfaceDisplay:
    def __init__(self, place, frames):
        self._root = place.root
        self._moving = [
            (joint, frames[joint.name]) for joint in place.asset.joints if joint.name in frames
        ]

    def update(self, positions):
        """Follow the same joint positions as the host Visuals object."""
        for joint, pose in self._moving:
            pose[:] = self._root @ joint.transform(positions[joint.name])

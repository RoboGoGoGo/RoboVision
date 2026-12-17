"""Portable RGB, depth, identity and metric observations shared by the three exporters."""

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

SCHEMA = "robovision/recording/1"


def encode(value):
    return json.dumps(
        value, allow_nan=False, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()


def _digest(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def publish(directory):
    path = Path(directory)
    if path.exists():
        raise ValueError("Use a new output directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        root = Path(temp) / "output"
        root.mkdir()
        yield root
        root.rename(path)


def world_from_first(camera):
    pose = np.eye(4)
    pose[:3, :3] = camera.basis
    pose[2, 3] = camera.height_m
    return pose


class Writer:
    def __init__(self, root, kind):
        self.root = Path(root)
        (self.root / "frames").mkdir()
        self.kind = kind
        self.frames = []
        self.files = {}
        self.timing = []
        self.size = None

    def store(self, name):
        self.files[name] = _digest((self.root / name).read_bytes())
        return name

    def frame(self, index, rgb, *, depth=None, pose=None):
        size = list(rgb.shape[:2][::-1])
        if self.size is not None and size != self.size:
            raise ValueError("Recording resolution changed")
        self.size = size
        name = f"frames/{index:08d}.png"
        Image.fromarray(rgb).save(self.root / name, compress_level=2)
        row = {"frame": index, "rgb": self.store(name), "objects": {}}
        if pose is not None:
            row["world_from_camera"] = np.asarray(pose).tolist()
        if depth is not None:
            self.depth(row, depth)
        self.frames.append(row)
        return row

    def depth(self, row, depth):
        if list(depth.shape[::-1]) != self.size:
            raise ValueError("Depth does not match RGB")
        name = f"frames/{row['frame']:08d}.npy"
        np.save(self.root / name, np.asarray(depth, dtype="<f4"), allow_pickle=False)
        row["depth_m"] = self.store(name)

    def observe(self, row, key, item, *, mask=None, recovered=False):
        if not key.isidentifier():
            raise ValueError("Invalid track name")
        if mask is None:
            mask = f"frames/{row['frame']:08d}_{key}.png"
            Image.fromarray(item.mask).save(self.root / mask)
        v, u = np.nonzero(item.mask)
        if not len(u):
            raise ValueError("Empty observation")
        obs = {
            "mask": self.store(mask),
            "label": item.label,
            "score": float(item.score),
            "box_xyxy": list(item.box),
            "center_px": [float(u.mean()), float(v.mean())],
            "recovered": recovered,
        }
        row["objects"][key] = obs
        return obs

    def finish(self, *, entities, calibration=None, fps=None):
        if not self.frames:
            raise ValueError("No observations")
        if self.kind == "photo":
            times = [0.0]
            clock = "still"
        else:
            times = (
                np.array([self.timing[row["frame"]][0] for row in self.frames])
                if fps is None
                else None
            )
            clock = "decoder"
            if (
                fps is not None
                or not np.isfinite(times).all()
                or times[0] < 0
                or np.any(np.diff(times) <= 0)
            ):
                clock = "supplied_fps" if fps is not None else "container_fps"
                rate = fps if fps is not None else self.timing[0][1]
                if not 0 < rate < np.inf:
                    raise ValueError("Supply a positive frame rate")
                times = [row["frame"] / rate for row in self.frames]
        for row, t in zip(self.frames, times, strict=True):
            row["time_s"] = float(t)
        for name in ("scene.json", "mechanism.ggg", "motion.json", "validation.json"):
            if (self.root / name).is_file():
                self.store(name)
        doc = {
            "schema": SCHEMA,
            "kind": self.kind,
            "size": self.size,
            "clock": clock,
            "frames": self.frames,
            "entities": entities,
            "calibration": calibration,
            "sha256": self.files,
        }
        data = encode(doc)
        (self.root / "recording.json").write_bytes(data + b"\n")
        return {"recording": _digest(data), "frames": len(self.frames), "entities": len(entities)}


@dataclass(frozen=True)
class Recording:
    root: Path
    data: dict

    @classmethod
    def load(cls, directory):
        root = Path(directory).resolve()
        data = json.loads((root / "recording.json").read_bytes())
        if data.get("schema") != SCHEMA or data.get("kind") not in {
            "photo",
            "scan",
            "action",
            "mechanism",
        }:
            raise ValueError("Unsupported recording schema or kind")
        previous = -1
        time = -1
        if not data["frames"]:
            raise ValueError("Empty recording")
        for row in data["frames"]:
            if (
                type(row["frame"]) is not int
                or row["frame"] <= previous
                or not 0 <= row["time_s"] < np.inf
                or row["time_s"] <= time
            ):
                raise ValueError("Frame IDs and timestamps must increase")
            if not row["objects"].keys() <= data["entities"].keys():
                raise ValueError("Observation has no entity")
            previous, time = row["frame"], row["time_s"]
        return cls(root, data)

    @property
    def id(self):
        return _digest(encode(self.data))

    def read(self, name):
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root) or name not in self.data["sha256"]:
            raise ValueError("Invalid recording path")
        payload = path.read_bytes()
        if _digest(payload) != self.data["sha256"][name]:
            raise ValueError(f"Recording checksum failed for {name}")
        return payload

    def nodes(self):
        import roboassets as ra

        from .scene import Node

        if self.data["kind"] == "mechanism":
            motion = json.loads(self.read("motion.json"))
            record = self.read("mechanism.ggg")
            label = ra.ggg.loads(record).name
            return (
                Node(
                    "fixture",
                    label,
                    record,
                    tuple(motion["alignment"]["origin_m"]),
                    evidence={"observed_joint": motion["link"]},
                ),
            )
        return self.scene().nodes

    def scene(self):
        from .scene import Scene

        if "scene.json" not in self.data["sha256"]:
            raise ValueError("Recording has no reconstructed scene")
        self.read("scene.json")
        return Scene.load(self.root)


def entities_for(scene, tracks):
    entities = {k: {"label": label} for k, label in tracks}
    for n in scene.nodes:
        entities.setdefault(n.name, {"label": n.label}).update(
            role=n.role, asset_sha256=_digest(n.record)
        )
    return entities

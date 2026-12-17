"""Time-aligned visual episodes with explicit separation of observations and commands."""

import json
from collections import deque
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .graph import SceneGraph
from .recording import Recording, _digest, encode, publish


def _changes(before, after):
    """Adjacent observations only. Never interpolate across lost identities."""
    changes = {}
    for key, x in before["objects"].items():
        y = after["objects"].get(key)
        if not y or y.get("recovered"):
            continue
        row = {}
        for name in ("center_px", "stabilized_px", "surface_world_m", "control_px", "control_m"):
            if name == "stabilized_px" and after.get("stabilization", {}).get("status") == "reset":
                continue
            if name in x and name in y:
                row["delta_" + name] = np.subtract(y[name], x[name]).tolist()
        if "q" in x and x.get("joint") == y.get("joint") and x.get("unit") == y.get("unit"):
            row.update(joint=x["joint"], unit=x["unit"], delta_q=y["q"] - x["q"])
        if row:
            changes[key] = row
    return changes


def _channels(names):
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(k, str) and k.strip() for k in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Use distinct nonempty channel names with units")
    return len(names)


def _numeric(value, shape):
    data = np.asarray(value)
    if data.shape != shape or data.dtype.kind not in "fiu" or not np.isfinite(data).all():
        raise ValueError(f"Expected finite numeric measurements with shape {shape}")
    return data


def _controls(take, controls):
    if controls is None:
        return None, None
    if isinstance(controls, (str, Path)):
        controls = json.loads(Path(controls).read_bytes())
    if controls["recording"] != take.id:
        raise ValueError("Control log belongs to another recording")
    if controls["source"] not in ("robot", "simulation"):
        raise ValueError("Label commands as robot or simulation")
    if not isinstance(controls["controller"], str) or not controls["controller"].strip():
        raise ValueError("Name the controller")
    d = _channels(controls["action_names"])
    s = _channels(controls["state_names"])
    rows = controls["samples"]
    frames = take.data["frames"]
    if len(rows) != len(frames):
        raise ValueError("Supply one state per retained observation")
    count = controls.get("commands_per_step", 1)
    if type(count) is not int or count < 1:
        raise ValueError("Expected a positive command count")
    for i, (row, frame) in enumerate(zip(rows, frames, strict=True)):
        if type(row["frame"]) is not int or row["frame"] != frame["frame"]:
            raise ValueError("Robot log is out of frame order")
        _numeric(row["state"], (s,))
        if i + 1 < len(rows):
            if row.get("next_frame") != frames[i + 1]["frame"]:
                raise ValueError("Action must target the next retained frame")
            _numeric(row["actions"], (count, d))
        elif row.get("actions") is not None or row.get("next_frame") is not None:
            raise ValueError("Last observation must have no future command")
    spec = {k: controls[k] for k in ("controller", "source", "action_names", "state_names")}
    return {**spec, "commands_per_step": count}, rows


def export_demonstration(recording, output, *, instruction, controls=None, graph=None):
    """Write a standalone episode. Each command interval starts at the current RGB observation."""
    take = Recording.load(recording)
    frames = take.data["frames"]
    if len(frames) < 2:
        raise ValueError("An episode needs at least two video observations")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Supply the task instruction")
    spec, commands = _controls(take, controls)
    summary = {
        "schema": "robovision/episode/1",
        "recording": take.id,
        "instruction": instruction.strip(),
        "kind": take.data["kind"],
        "clock": take.data["clock"],
        "size": take.data["size"],
        "entities": take.data["entities"],
        "calibration": take.data["calibration"],
        "controls": spec,
        "steps": len(frames),
        "duration_s": frames[-1]["time_s"] - frames[0]["time_s"],
    }
    if graph is not None:
        annotations = SceneGraph.load(graph, take)
        summary["graph"] = annotations.summary()
    with publish(output) as root:
        (root / "observations").mkdir()

        def copy(name):
            data = take.read(name)
            if Path(name).suffix not in (".png", ".npy"):
                raise ValueError("Unexpected observation file type")
            dest = "observations/" + _digest(data) + Path(name).suffix
            if not (root / dest).exists():
                (root / dest).write_bytes(data)
            return dest

        with (root / "steps.jsonl").open("wb") as stream:
            for i, frame in enumerate(frames):
                last = i + 1 == len(frames)
                nxt = None if last else frames[i + 1]
                row = {
                    **frame,
                    "step": i,
                    "is_first": i == 0,
                    "is_last": last,
                    "rgb": copy(frame["rgb"]),
                    "dt_s": None if last else nxt["time_s"] - frame["time_s"],
                    "observed_change": {} if last else _changes(frame, nxt),
                    "state": None if commands is None else commands[i]["state"],
                    "actions": None if last or commands is None else commands[i]["actions"],
                    "action_valid": not last and commands is not None,
                }
                if graph is not None:
                    state = annotations.data["states"][i]
                    row["relations"] = state["relations"]
                    row["joint_states"] = {
                        k: v for k, v in state["observations"].items() if "joint" in v
                    }
                if "depth_m" in row:
                    row["depth_m"] = copy(row["depth_m"])
                row["objects"] = {
                    key: {**obs, "mask": copy(obs["mask"])} if "mask" in obs else obs
                    for key, obs in frame["objects"].items()
                }
                stream.write(encode(row) + b"\n")
        summary["steps_sha256"] = _digest((root / "steps.jsonl").read_bytes())
        (root / "episode.json").write_bytes(encode(summary) + b"\n")
    return {k: summary[k] for k in ("recording", "steps", "duration_s", "controls")}


class Episode:
    """Open once and stream current-frame observations with future action targets."""

    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.info = json.loads((self.root / "episode.json").read_bytes())
        if self.info["schema"] != "robovision/episode/1":
            raise ValueError("Unsupported episode schema")
        data = (self.root / "steps.jsonl").read_bytes()
        if _digest(data) != self.info["steps_sha256"]:
            raise ValueError("Episode step checksum failed")
        self.steps = [json.loads(line) for line in data.splitlines()]
        if len(self.steps) != self.info["steps"]:
            raise ValueError("Incorrect step count")

    def read(self, name):
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root) or path.suffix not in (".npy", ".png"):
            raise ValueError("Invalid episode path")
        data = path.read_bytes()
        if _digest(data) != path.stem:
            raise ValueError("Observation checksum failed")
        if path.suffix == ".npy":
            return np.load(BytesIO(data), allow_pickle=False)
        with Image.open(BytesIO(data)) as image:
            return np.array(image)

    def training_windows(self, horizon=1):
        """Yield RGB, language, state and action chunks. No padding or inferred labels."""
        if not self.info["controls"]:
            raise ValueError("Observation-only episode has no robot action supervision")
        if type(horizon) is not int or horizon < 1:
            raise ValueError("Choose a positive horizon in frame intervals")
        window = deque(maxlen=horizon)
        for row in self.steps:
            if not row["action_valid"]:
                window.clear()
                continue
            window.append(row)
            if len(window) == horizon:
                start = window[0]
                yield {
                    "frame": start["frame"],
                    "rgb": self.read(start["rgb"]),
                    "instruction": self.info["instruction"],
                    "state": np.asarray(start["state"]),
                    "actions": np.concatenate([s["actions"] for s in window]),
                    "dt_s": np.array([s["dt_s"] for s in window]),
                }

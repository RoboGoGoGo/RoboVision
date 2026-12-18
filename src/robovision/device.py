"""Execute learned, visible responses on new joint states and RoboPhysics rollouts."""

import json
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import roboassets as ra

from .face_capture import Face
from .indicators import compile_responses
from .part_skin import PartSkin
from .parts import _unique
from .recording import _digest
from .response import Response
from .scene import Node


class _Channel:
    def __init__(self, row):
        self.rule = Response(**row["rule"])
        self.initial = np.asarray(row["initial_rgb"], float)
        self.change = np.asarray(row["active_rgb"]) - self.initial
        self.gates = dict.fromkeys(self.rule.inputs, False)
        self.output = 0.0
        self.pending = deque()
        self.level = 0.0

    def update(self, inputs, tick):
        rule = self.rule
        key = rule.inputs[0]
        edges = []
        for driver in rule.inputs:
            high = self.gates[driver]
            level = inputs[driver]
            self.gates[driver] = level > rule.low if high else level >= rule.high
            edges.append(self.gates[driver] and not high)
        if rule.kind == "proportional":
            self.output = inputs[key] ** rule.exponent
        elif rule.kind == "level":
            self.output = float(self.gates[key])
        elif rule.kind == "toggle":
            if edges[0]:
                self.output = 1 - self.output
        elif edges[1]:
            self.output = 0.0
        elif edges[0]:
            self.output = 1.0
        self.pending.append((tick + rule.lag_frames, self.output))
        while self.pending and self.pending[0][0] <= tick + 1e-9:
            _, self.level = self.pending.popleft()

    def rgb(self, level):
        return tuple(np.rint(self.initial + level * self.change).clip(0, 255).astype(int).tolist())


class Device:
    """A stateful controller for one observed fixture. Use a new instance per world.

    Each sample represents one frame of the observation clock. Pass source_fps
    when advancing a simulation at a different frequency.
    """

    def __init__(self, node, *, source_fps=None):
        report = node.evidence.get("functional", {})
        data = report.get("responses", {})
        if not data.get("outputs"):
            raise ValueError("The fixture has no checked visible responses")
        if source_fps is not None and not 0 < source_fps < np.inf:
            raise ValueError("Supply a positive, finite capture frequency")
        self.source_fps = source_fps
        self.node = node
        self.place = node.place
        self.skin = None
        self.face = report["face"]
        self.evidence = data["evidence"]
        self._outputs = data["outputs"]
        self._parts = {p.name: p for p in self.place.asset.parts}
        self._travel = {j.name: j.travel for j in self.place.asset.joints}
        self.reset()
        self.inputs = sorted({k for c in self._channels.values() for k in c.rule.inputs})
        if (
            not set(self.inputs) <= self._travel.keys()
            or not self._outputs.keys() <= self._parts.keys()
        ):
            raise ValueError("Response does not match fixture geometry")

    @classmethod
    def load(cls, directory, *, source_fps=None):
        """Check the discovery files and rebuild the controller in local coordinates."""
        root = Path(directory)
        report = json.loads((root / "discovery.json").read_bytes(), object_pairs_hook=_unique)
        if report.get("schema") != "robovision/discovery/1" or not report.get("responses", {}).get(
            "outputs"
        ):
            raise ValueError("Need a discovery bundle with checked visible outputs")

        def read(name):
            raw = (root / name).read_bytes()
            if _digest(raw) != report["sha256"][name]:
                raise ValueError(f"Checksum mismatch for {name}")
            return raw

        doc = json.loads(read("parts.json"), object_pairs_hook=_unique)
        name = report["object"]
        if doc.get("schema") != "robovision/parts/2" or set(doc["objects"]) != {name}:
            raise ValueError("Expected a single matching parts/2 plan")
        spec = doc["objects"][name]
        record = read("model.ggg")
        asset = ra.ggg.loads(record)
        face = Face(np.asarray(report["bounds_m"], float), spec["face"], ())
        parts, _, responses = compile_responses(
            face, spec["controls"], spec["responses"], panel=spec.get("panel_m")
        )
        joints = {j.name: j for j in asset.joints}
        if (
            spec["asset_sha256"] != report["asset_sha256"]
            or set(joints) != set(spec["controls"])
            or any(
                abs(joints[k].travel - max(row["positions"])) > 1e-7
                for k, row in spec["controls"].items()
            )
            or any(p not in asset.parts for p in parts)
        ):
            raise ValueError("Incompatible model, responses and parts plan")
        functional = {"face": face.name, "responses": responses}
        node = Node(name, "fixture", record, (0.0, 0.0, 0.0), evidence={"functional": functional})
        device = cls(node, source_fps=source_fps)
        if report.get("preview", {}).get("appearance"):
            device.skin = PartSkin.load(root)
        return device

    def reset(self):
        """Reset output memory and delay queues when returning to the initial pose."""
        self._channels = {k: _Channel(v) for k, v in self._outputs.items()}
        self._tick = 0.0
        self.positions = dict.fromkeys(self._travel, 0.0)

    @property
    def levels(self):
        return {k: c.level for k, c in self._channels.items()}

    @property
    def colors(self):
        return {k: c.rgb(c.level) for k, c in self._channels.items()}

    def sample(self, positions):
        """Apply one frame of actual control positions in metres or radians."""
        return self._update(positions, 1.0)

    def _update(self, positions, elapsed):
        if not set(self.inputs) <= positions.keys():
            raise ValueError("Supply every input joint at each sample")
        inputs = {}
        for key in self._travel.keys() & positions.keys():
            value = positions[key] / self._travel[key]
            if not -1e-6 <= value <= 1 + 1e-6:
                raise ValueError(f"Input {key} outside the fitted stroke")
            inputs[key] = min(1.0, max(0.0, float(value)))
        self.positions.update({k: v * self._travel[k] for k, v in inputs.items()})
        self._tick += elapsed
        for c in self._channels.values():
            c.update(inputs, self._tick)
        return self.levels

    def advance(self, world, actions=None, *, steps=1):
        """Advance one world and sample each physics tick, including short presses."""
        if type(steps) is not int or steps < 1:
            raise ValueError("Supply a positive step count")
        keys = {key: world.key(f"{self.node.name}.{key}", "q") for key in self._travel}
        elapsed = 1.0 if self.source_fps is None else world.dt * self.source_fps
        for _ in range(steps):
            state = world.step(actions)
            self._update({k: state[v] for k, v in keys.items()}, elapsed)
        return state

    def snapshot(self):
        """Return a RoboAssets fixture with the current indicator colors."""
        colors = self.colors

        def color(p):
            if p.name not in colors:
                return p
            return replace(p, finish=replace(p.finish, rgb=colors[p.name]))

        return replace(self.place.asset, parts=tuple(map(color, self.place.asset.parts)))

    def observe(self, world, state):
        """Read one physics tick without advancing the world, for multi-device scenes."""
        positions = {k: state[world.key(f"{self.node.name}.{k}", "q")] for k in self._travel}
        elapsed = 1.0 if self.source_fps is None else world.dt * self.source_fps
        return self._update(positions, elapsed)

    def attach(self, visuals):
        """Attach reusable indicator overlays to an existing RoboAssets Visuals scene."""
        return IndicatorDisplay(self, visuals)


class IndicatorDisplay:
    """Update only part transforms. No new GPU meshes are needed between frames."""

    def __init__(self, device, visuals):
        import robographics as rg

        self._device = device
        self._skin = device.skin.attach(visuals, device.node) if device.skin is not None else None
        self._layers = {}
        ident = visuals.labels.get(f"{device.node.name}.fixed")
        if ident is None:
            raise ValueError("Include this fixture in the supplied visuals")
        direction = Face(device.place.asset.bounds, device.face, ()).outward
        for key, channel in device._channels.items():
            part = device._parts[key]
            # Reuse the fixed housing's instance label for the visual overlays.
            count = 16 if channel.rule.kind == "proportional" else 1
            mesh = rg.box(part.size)
            step = direction * max(0.0003, abs(direction @ part.half))
            front = device.place.root @ rg.pose(part.center + step)
            back = device.place.root @ rg.pose(part.center - 2 * step)
            layers = [
                visuals.scene.add(mesh, rg.Material(channel.rgb(i / count)), back, instance=ident)
                for i in range(1, count + 1)
            ]
            self._layers[key] = layers, front, back
        self.update()

    def update(self):
        """Select the nearest of 17 colors for analog outputs or either binary state."""
        if self._skin is not None:
            self._skin.update(self._device.positions)
        for key, level in self._device.levels.items():
            layers, front, back = self._layers[key]
            visible = round(level * len(layers))
            for i, pose in enumerate(layers, 1):
                pose[:] = front if i == visible else back

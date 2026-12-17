"""Part hierarchies and time-indexed spatial evidence from a portable recording."""

import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .interaction import interactions, relations
from .panel import bindings
from .proposals import describe_controls
from .recording import Recording, encode, publish

SCHEMA = "robovision/graph/1"


@dataclass(frozen=True)
class SceneGraph:
    data: dict

    def at(self, frame):
        """Look up an original source frame without interpolating dropped frames."""
        for state in self.data["states"]:
            if state["frame"] == frame:
                return state
        raise KeyError(frame)

    def position(self, part, frame):
        """Return the world position of a model part or interaction site in metres."""
        node = self.data["nodes"][part]
        owner = node["owner"]
        row = self.at(frame)
        obs = row["observations"].get(owner, {})
        if node["link"] == "fixed":
            pose = self.data["nodes"][owner]["initial_world_from_asset"]
        elif node["link"] == "body":
            if self.data["kind"] == "action" and row is not self.data["states"][0]:
                raise ValueError("No rigid body pose for this frame")
            pose = self.data["nodes"][owner]["initial_world_from_asset"]
        elif node["link"] == obs.get("joint"):
            pose = obs["world_from_link"]
        else:
            raise ValueError("No observation of that link")
        return (np.asarray(pose) @ np.r_[node.get("point_m", node.get("center_m")), 1])[:3]

    def summary(self):
        """Static hierarchy and timed events, excluding individual frame observations."""
        return {k: v for k, v in self.data.items() if k != "states"}

    def save(self, directory):
        with publish(directory) as root:
            (root / "graph.json").write_bytes(encode(self.data) + b"\n")

    @classmethod
    def load(cls, directory, recording=None):
        doc = json.loads((Path(directory) / "graph.json").read_bytes())
        if doc["schema"] != SCHEMA:
            raise ValueError("Unsupported scene graph schema")
        if recording is not None:
            take = recording if isinstance(recording, Recording) else Recording.load(recording)
            if doc["recording"] != take.id or [
                (s["frame"], s["time_s"]) for s in doc["states"]
            ] != [(r["frame"], r["time_s"]) for r in take.data["frames"]]:
                raise ValueError("Graph and recording do not match")
        return cls(doc)


def _hierarchy(node, nodes, edges):
    key = node.name
    place = node.place
    asset = place.asset
    controls = describe_controls(asset)
    nodes[key].update(
        initial_world_from_asset=place.root.tolist(), model=asset.name, movable=asset.movable
    )

    def add(kind, name, owner, **fields):
        child = f"{key}.{kind}.{name}"
        nodes[child] = {"type": kind, "owner": key, "name": name, **fields}
        edges.append({"subject": child, "relation": "part_of", "object": owner})

    for j in controls["joints"]:
        add("joint", j["name"], key, parameters=j)
    for part in asset.parts:
        parent = key if part.link in ("fixed", "body") else f"{key}.joint.{part.link}"
        add(
            "part",
            part.name,
            parent,
            link=part.link,
            center_m=part.center,
            half_extents_m=part.half.tolist(),
            visible=part.visible,
            collider=part.collision,
        )
    for site in controls["sites"]:
        add(
            "site",
            site["site"],
            f"{key}.part.{site['part']}",
            actions=site["actions"],
            point_m=site["point_m"],
            link=site["link"],
        )


def _joint_state(key, obs, place):
    name = obs["joint"]
    q = float(obs["q"])
    if not np.isfinite(q) or obs["unit"] not in ("m", "rad"):
        raise ValueError("Expected a finite joint observation in metres or radians")
    result = {"joint": name, "q": q, "unit": obs["unit"]}
    if place is None:
        return result
    joint = next((j for j in place.asset.joints if j.name == name), None)
    if joint is None or obs["unit"] != ("m" if joint.pivot is None else "rad"):
        raise ValueError(f"Joint does not match the model of {key}")
    # Some functional templates retain their full stop despite small fit overshoot.
    if not -0.01 * joint.travel <= q <= 1.01 * joint.travel:
        raise ValueError("Joint outside template limits")
    limited = float(np.clip(q, 0, joint.travel))
    pose = place.root @ joint.transform(limited)
    progress = limited / joint.travel
    actions = {
        action
        for site in describe_controls(place.asset)["sites"]
        if site["link"] == name
        for action in site["actions"]
    }
    if "press" in actions:
        ends = ("released", "pressed")
    elif any(word in name for word in ("door", "drawer", "lid", "gate")):
        ends = ("closed", "open")
    else:
        ends = ("low", "high")
    result.update(
        fraction=progress,
        world_from_link=pose.tolist(),
        handle_world_m=(pose @ np.r_[joint.handle, 1])[:3].tolist(),
        state=ends[0] if progress <= 0.1 else ends[1] if progress >= 0.8 else "partial",
    )
    return result


def _strokes(states, key):
    """Use opposite stop bands, require a continuous track, and exclude leading dwell."""
    anchor = last = None
    for row in states:
        item = row["observations"].get(key, {})
        if item.get("recovered") or item.get("fraction") is None or item["joint"] != last:
            anchor = None
        last = item.get("joint")
        if item.get("state") in (None, "partial"):
            continue
        if anchor is not None:
            start = anchor["observations"][key]
            if item["state"] != start["state"]:
                yield {
                    "event": {
                        "closed": "close",
                        "open": "open",
                        "pressed": "press",
                        "released": "release_button",
                        "low": "decrease",
                        "high": "increase",
                    }[item["state"]],
                    "object": key,
                    "joint": last,
                    "start_frame": anchor["frame"],
                    "end_frame": row["frame"],
                    "start_s": anchor["time_s"],
                    "end_s": row["time_s"],
                    "delta_q": item["q"] - start["q"],
                    "unit": item["unit"],
                    "evidence": "joint_fraction",
                }
        anchor = row


def _geometry(take, row):
    depth = None
    if "depth_m" in row:
        depth = np.load(BytesIO(take.read(row["depth_m"])), allow_pickle=False)
        if depth.shape != tuple(reversed(take.data["size"])):
            raise ValueError("Depth dimensions do not match RGB")
    masks = {}
    for name, obs in row["objects"].items():
        if "mask" in obs:
            with Image.open(BytesIO(take.read(obs["mask"]))) as image:
                mask = np.array(image.convert("L")) > 0
            if mask.shape != tuple(reversed(take.data["size"])) or not mask.any():
                raise ValueError("Invalid observation mask")
            masks[name] = mask
    return depth, masks


def _points(mask, depth, k, pose):
    v, u = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if len(u) < 16:
        return np.empty((0, 3))
    fx, fy, cx, cy = k
    xyz = np.column_stack([(u - cx) / fx, (v - cy) / fy, np.ones(len(u))]) * depth[v, u, None]
    return xyz @ pose[:3, :3].T + pose[:3, 3]


def build_graph(recording, *, links=None):
    """Build a graph from saved measurements. No decoding, segmentation or model downloads."""
    take = recording if isinstance(recording, Recording) else Recording.load(recording)
    entities = take.data["entities"]
    nodes = {k: {"type": "object", **v} for k, v in entities.items()}
    edges = []
    models = ()
    initial = []
    if "scene.json" in take.data["sha256"]:
        scene = take.scene()
        models = scene.nodes
        initial = scene.relations()
        nodes["ground"] = {"type": "plane", "label": "ground"}
    elif take.data["kind"] == "mechanism":
        models = take.nodes()
    places = {n.name: n.place for n in models}
    for node in models:
        _hierarchy(node, nodes, edges)
    calibration = take.data.get("calibration") or {}
    k = calibration.get("intrinsics")
    containers = {
        n.name: (np.linalg.inv(places[n.name].root), *places[n.name].asset.bounds)
        for n in models
        if n.role == "container" and not places[n.name].asset.movable
    }
    panels = bindings(links, places, nodes)
    if panels and (
        k is None
        or not any("depth_m" in f and "world_from_camera" in f for f in take.data["frames"])
    ):
        raise ValueError("Panel fitting requires posed RGB-D with intrinsics")
    states = []
    for f in take.data["frames"]:
        depth, masks = _geometry(take, f)
        obs = {}
        for key, raw in f["objects"].items():
            item = {name: value for name, value in raw.items() if name != "mask"}
            if "q" in raw:
                item.update(_joint_state(key, raw, places.get(key)))
            if (
                "surface_world_m" not in item
                and depth is not None
                and key in masks
                and k is not None
                and "world_from_camera" in f
            ):
                points = _points(masks[key], depth, k, np.asarray(f["world_from_camera"]))
                if len(points):
                    item["surface_world_m"] = np.median(points, axis=0).tolist()
            obs[key] = item
        for key, panel in panels.items():
            if panel.track not in masks or depth is None or "world_from_camera" not in f:
                continue
            if "q" in obs.get(key, {}):
                raise ValueError("Cannot replace existing joint observations")
            pose = np.asarray(f["world_from_camera"])
            points = _points(masks[panel.track], depth, k, pose)
            fit = panel.estimate(points, pose[:3, 3])
            if fit is not None:
                item = obs.setdefault(key, {})
                item.update(fit)
                item.update(_joint_state(key, fit, places[key]))
                item["recovered"] = item.get("recovered", False) or obs[panel.track].get(
                    "recovered", False
                )
        states.append(
            {
                "frame": f["frame"],
                "time_s": f["time_s"],
                "observations": obs,
                **({"stabilization": f["stabilization"]} if "stabilization" in f else {}),
                "relations": list(relations(nodes, obs, masks, depth, k, containers)),
            }
        )
    events = [event for key in places for event in _strokes(states, key)]
    if take.data["kind"] == "action":
        previous = set()
        persistent = set()
        for row in states:
            pairs = {
                (r["subject"], r["object"])
                for r in row["relations"]
                if r["relation"] == "part_of_candidate"
                and not any(
                    row["observations"][k].get("recovered") for k in (r["subject"], r["object"])
                )
            }
            persistent.update(previous & pairs)
            previous = pairs
        edges.extend(
            {"subject": a, "object": b, "relation": "part_of_candidate"}
            for a, b in sorted(persistent)
        )
        events.extend(
            interactions(states, take.data["size"], calibration.get("fixed_camera"), nodes)
        )
    return SceneGraph(
        {
            "schema": SCHEMA,
            "recording": take.id,
            "kind": take.data["kind"],
            "nodes": nodes,
            "edges": edges,
            "initial_relations": initial,
            "states": states,
            "events": sorted(events, key=lambda e: e["start_frame"]),
        }
    )


def export_graph(recording, output, *, links=None):
    graph = build_graph(recording, links=links)
    graph.save(output)
    return {k: len(graph.data[k]) for k in ("nodes", "edges", "states", "events")}

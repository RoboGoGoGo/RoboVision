"""Inspect recorded room meshes and replay two stability checks on saved scene assets."""

import argparse
import json
from hashlib import sha256
from math import isclose
from pathlib import Path

from robovision import Scene, validate
from robovision.recording import Recording


def room(root):
    import trimesh

    take = Recording.load(root)
    meta = json.loads((root / "mesh/room.json").read_bytes())
    path = root / "mesh/room.glb"
    if meta["recording"] != take.id or meta["asset"] != sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"Room does not match its recording or GLB at {root}")
    model = trimesh.load_scene(path, process=False)
    return {
        "recording": take.id,
        "asset": meta["asset"],
        "frames": len(take.data["frames"]),
        "scale": take.data["calibration"]["scale_source"],
        "entities": len(take.data["entities"]),
        "mesh_nodes": len(model.graph.nodes_geometry),
        "triangles": sum(len(mesh.faces) for mesh in model.geometry.values()),
    }


def check(scene, steps):
    result = validate(scene, steps=steps)
    sim = result["simulation"]
    elapsed = sim.get("seconds", 0)
    complete = (
        sim["status"] == "simulated"
        and sim["steps"] == steps
        and isclose(elapsed, steps * 0.005)
        and bool(sim["peak_displacement_m"])
    )
    return {
        "passed": complete and result["ok"],
        "status": sim["status"],
        "seconds": elapsed,
        "issues": result["issues"],
        "max_m": max(sim.get("peak_displacement_m", {}).values(), default=None),
        "max_rad": max(sim.get("peak_rotation_rad", {}).values(), default=None),
    }


def replay(root):
    scene = Scene.load(root)
    return {
        "manifest": sha256((root / "scene.json").read_bytes()).hexdigest(),
        "scale": scene.evidence.get("scale_source"),
        "nodes": len(scene.nodes),
        "movable": sum(p.asset.movable for p in scene.places),
        "glb_skins": sum(n.visual is not None for n in scene.nodes),
        "short": check(scene, 100),
        "long": check(scene, 1000),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rooms", nargs="+", type=Path, default=[])
    parser.add_argument("--scenes", nargs="+", type=Path, default=[])
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.rooms or args.scenes):
        parser.error("Supply at least one room recording or scene directory")
    report = {}
    for group, paths, inspect in [("rooms", args.rooms, room), ("scenes", args.scenes, replay)]:
        report[group] = {}
        for path in paths:
            print(path, flush=True)
            report[group][str(path)] = inspect(path)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()

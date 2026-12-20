"""Independent gravity, impulse, drop and toss trials in RoboPhysics."""

import argparse
import json
from pathlib import Path

import numpy as np

from .native import DT, NativeRoom


def trial(room, name, action):
    room.reset()
    body = room.bodies[name]
    start = {k: b.authored_pose()[0] for k, b in room.bodies.items()}
    if action == "drop":
        body.position[2] += 0.10
    elif action == "toss":
        body.apply_impulse([0, 0, body.mass * np.sqrt(2 * 9.81 * 0.25)])
    elif action == "push":
        candidates = [p - start[name] for k, p in start.items() if k != name]
        direction = min(candidates, key=np.linalg.norm, default=np.array([1.0, 0, 0]))
        direction[2] = 0
        if not np.linalg.norm(direction):
            direction[0] = 1
        body.apply_impulse(1.8 * body.mass * direction / np.linalg.norm(direction))
    elif action != "gravity":
        raise ValueError("Unexpected trial")
    peak = rise = neighbor = 0.0
    for _ in range(round((5 if action == "gravity" else 2) / DT)):
        room.step()
        for key, b in room.bodies.items():
            delta = b.authored_pose()[0] - start[key]
            distance = float(np.linalg.norm(delta))
            if not np.isfinite(distance):
                raise FloatingPointError(f"Invalid displacement of {key}")
            if key == name:
                peak = max(peak, distance)
                rise = max(rise, float(delta[2]))
                final = distance
                height = float(delta[2])
            else:
                neighbor = max(neighbor, distance)
    if action == "gravity":
        passed = peak < 0.01
    elif action == "push":
        passed = peak > 0.03 and height > -0.05
    else:
        passed = final < 0.03 and (action == "drop" or rise > 0.22)
    return {
        "peak_m": peak,
        "rise_m": rise,
        "final_m": final,
        "neighbor_m": neighbor,
        "pass": passed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    room = NativeRoom(json.loads(args.manifest.read_text()))
    report = {}
    for name in room.bodies:
        report[name] = {
            action: trial(room, name, action) for action in ("gravity", "push", "drop", "toss")
        }
    print(json.dumps({"engine": "RoboPhysics", "bodies": report}, indent=2))
    if not report or not all(test["pass"] for row in report.values() for test in row.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

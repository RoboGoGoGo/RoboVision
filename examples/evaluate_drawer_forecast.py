"""Forecast partial pulls, a miss and a hold on a reconstructed drawer in native physics."""

import argparse
import json
from pathlib import Path

import numpy as np
import roboassets as ra
from drawer_task import gantry

from robovision.forecast import slide
from robovision.recording import Recording


def trial(asset, link, distance, above):
    joint = next(j for j in asset.joints if j.name == link)
    pull = next(p for p in asset.parts if p.name == link + "_pull")
    if not np.allclose(joint.axis, [0, -1, 0]):
        raise ValueError("Expected the example upper drawer sliding along -Y")
    _, y, z = joint.handle
    # Start the fingertips behind the handle. Each pad extends 6+5 mm along Y.
    start = np.array([0, y + 0.026, z + above, 0, 0])
    u = np.minimum(np.arange(501) / 350, 1.0)
    target = np.tile(start, (len(u), 1))
    target[:, 1] -= distance * (3 * u * u - 2 * u**3)
    expected = np.zeros(len(u))
    if abs(above) <= pull.half[2] + 0.005:
        gap = 0.026 - pull.half[1] - 0.011
        expected = -slide(target[:, :3], joint.axis, gap, joint.travel)[:, 1]

    robot = gantry()
    world = ra.make_world(
        [ra.Place("case", asset)],
        dt=0.003,
        arm=robot.arm,
        q=start,
        spheres=robot.spheres,
        limits=robot.limits,
        speed_limits=robot.speed,
        iterations=8,
    )
    state = world.observe()
    drawer = world.key(f"case.{link}", "q")
    measured = [float(state[drawer])]
    for goal in target[1:]:
        effort = [2200, 2200, 2000, 850, 850] * (goal - state["arm.q"]) - [
            62,
            58,
            48,
            16,
            16,
        ] * state["arm.v"]
        effort[2] += 9.81 * 0.3
        state = world.step({"arm.effort": np.clip(effort, -robot.effort, robot.effort)})
        if state[world.key(f"case.{link}", "effort")] != 0:
            raise ValueError("Drawer must be passive")
        measured.append(float(state[drawer]))
    return {
        "command_m": distance,
        "above_m": above,
        "prediction_m": float(expected[-1]),
        "observed_m": measured[-1],
        "mean_error_m": float(np.mean(abs(expected - measured))),
        "end_error_m": float(abs(expected[-1] - measured[-1])),
    }


def evaluate(source):
    take = Recording.load(source)
    link = json.loads(take.read("motion.json"))["link"]
    asset = ra.ggg.loads(take.read("mechanism.ggg"))
    trials = [
        trial(asset, link, d, z)
        for d, z in [(0, 0), (0.04, 0), (0.12, 0), (0.20, 0), (0.27, 0), (0.20, 0.05)]
    ]
    return {"recording": take.id, "trials": trials}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.source)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result, indent=2))

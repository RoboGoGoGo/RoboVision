"""Capture clean simulated RGB and exact commands. Verify them by replaying the episode."""

import argparse
import json
from pathlib import Path

import numpy as np
import roboassets as ra
from drawer_task import Frames, rollout

import robovision as rv
from robovision.recording import Writer, publish


class Log:
    def __init__(self, root, link):
        self.writer = Writer(root, "action")
        self.camera = Frames(None, link)
        self.samples = []
        self.pending = []
        self.link = link

    def __call__(self, places, world, state, command):
        if command is not None:
            self.pending.append(command.tolist())
            if len(self.pending) < 10:
                return
            self.samples[-1].update(actions=self.pending, next_frame=len(self.samples))
            self.pending = []
        self.world = world
        image = self.camera.render(places, world, state).resize((480, 320))
        i = len(self.samples)
        frame = self.writer.frame(i, np.asarray(image))
        self.writer.timing.append((world.time, 1 / (10 * world.dt)))
        frame["objects"]["case"] = {
            "joint": self.link,
            "unit": "m",
            "q": float(state[world.key("case." + self.link, "q")]),
        }
        self.samples.append({"frame": i, "state": np.r_[state["arm.q"], state["arm.v"]].tolist()})

    def finish(self, source):
        if self.pending:
            raise ValueError("Incomplete final command interval")
        take = self.writer.finish(
            entities={"case": {"label": "cabinet", "source_recording": source}},
            fps=1 / (10 * self.world.dt),
        )
        axes = ("x", "y", "z", "left", "right")
        return {
            "recording": take["recording"],
            "source": "simulation",
            "controller": "gantry_joint_effort",
            "action_names": [f"{a}_N" for a in axes],
            "state_names": [f"{a}_{unit}" for unit in ("m", "m_s") for a in axes],
            "commands_per_step": 10,
            "samples": self.samples,
        }


def verify(episode, world):
    state = world.reset()
    commands = 0
    for step in episode.steps:
        np.testing.assert_allclose(
            np.r_[state["arm.q"], state["arm.v"]], step["state"], rtol=0, atol=1e-8
        )
        if step["actions"] is not None:
            for action in step["actions"]:
                state = world.step({"arm.effort": np.asarray(action)})
                commands += 1
    return commands


def build(recording, output):
    source = rv.Recording.load(recording)
    link = json.loads(source.read("motion.json"))["link"]
    asset = ra.ggg.loads(source.read("mechanism.ggg"))
    with publish(output) as root:
        capture = root / "recording"
        capture.mkdir()
        log = Log(capture, link)
        outcome = rollout(asset, link, log=log)
        if not outcome["success"]:
            raise RuntimeError("Drawer retrieval failed")
        controls = log.finish(source.id)
        (root / "controls.json").write_text(json.dumps(controls, allow_nan=False))
        rv.export_demonstration(
            capture,
            root / "episode",
            controls=controls,
            instruction="Open the upper drawer, place the block beside the cabinet and close the drawer.",
        )
        episode = rv.Episode(root / "episode")
        outcome["replayed_commands"] = verify(episode, log.world)
        outcome["frames"] = len(episode.steps)
        (root / "outcome.json").write_text(json.dumps(outcome, indent=2))
    return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.recording, args.output), indent=2))

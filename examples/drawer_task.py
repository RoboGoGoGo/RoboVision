"""Pick a block from an exported upper drawer with a force-controlled Cartesian gripper."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import roboassets as ra
from robophysics.urdf import load_urdf


def gantry():
    links = ['<robot name="picker"><link name="base"/>']
    for name, parent, axis, offset in [
        ("x", "base", "1 0 0", 0),
        ("y", "x", "0 1 0", 0),
        ("z", "y", "0 0 1", 0),
        ("left", "z", "1 0 0", -0.036),
        ("right", "z", "-1 0 0", 0.036),
    ]:
        lower, upper = (-1, 1) if not offset else (0, 0.03)
        pads = (
            "".join(
                f'<collision><origin xyz="0 {y} 0"/><geometry><sphere radius="0.005"/></geometry></collision>'
                for y in (-0.006, 0.006)
            )
            if offset
            else ""
        )
        links.append(f"""
        <link name="{name}">
          <inertial><mass value="0.1"/>
            <inertia ixx="0.0001" iyy="0.0001" izz="0.0001" ixy="0" ixz="0" iyz="0"/>
          </inertial>{pads}
        </link>
        <joint name="{name}" type="prismatic">
          <parent link="{parent}"/><child link="{name}"/>
          <origin xyz="{offset} 0 0"/><axis xyz="{axis}"/>
          <limit lower="{lower}" upper="{upper}" effort="50" velocity="2"/>
        </joint>""")
    return load_urdf(ElementTree.fromstring("".join(links) + "</robot>"))


def rollout(asset, link, record=None, *, mass=0.035, offset=0, log=None):
    """Use the simulated block position once after opening. Only the robot receives commands."""
    joint = next(j for j in asset.joints if j.name == link)
    if not 0.2 <= joint.travel <= 0.35 or not np.allclose(joint.axis, [0, -1, 0]):
        raise ValueError("Use an upper drawer pulling along -Y with 20 to 35 cm of travel")
    bottom = next(p for p in asset.parts if p.name == link + "_bottom")
    tray = bottom.center[2] + bottom.half[2]
    block = ra.Asset(
        "payload",
        (
            ra.Part(
                "block",
                (0, 0, 0),
                (0.04, 0.04, 0.04),
                ra.Finish((252, 110, 31)),
                "body",
                mass,
                friction=1.0,
                bevel=0.002,
            ),
        ),
    )
    places = [ra.Place("case", asset), ra.Place("item", block, (offset, -0.088, tray + 0.0202))]
    robot = gantry()
    _, y, z = joint.handle
    high = asset.bounds[1][2] + 0.085
    start = np.array([0, y + 0.026, high, 0, 0])
    dt = 0.003
    world = ra.make_world(
        places,
        dt=dt,
        arm=robot.arm,
        q=start,
        spheres=tuple(replace(s, friction=1.0) for s in robot.spheres),
        limits=robot.limits,
        speed_limits=robot.speed,
        iterations=8,
    )
    pos = world.key("item.body", "position")
    drawer = world.key(f"case.{link}", "q")
    state = world.observe()
    k = np.array([2200, 2200, 2000, 850, 850])
    d = np.array([62, 58, 48, 16, 16])
    gravity = np.array([0, 0, 9.81 * 0.3, 0, 0])
    tick = 0
    if log:
        log(places, world, state, None)

    def move(label, seconds, x, y, z, close=0):
        nonlocal state, start, tick
        target = np.array([x, y, z, close, close])
        steps = round(seconds / dt)
        for i in range(steps):
            t = (i + 1) / steps
            desired = start + (target - start) * (3 - 2 * t) * t * t
            effort = k * (desired - state["arm.q"]) - d * state["arm.v"] + gravity
            command = np.clip(effort, -robot.effort, robot.effort)
            state = world.step({"arm.effort": command})
            if log:
                log(places, world, state, command)
            tick += 1
            if record and tick % 10 == 0:
                record(places, world, state, label)
        start = target
        if state[world.key(f"case.{link}", "effort")] != 0:
            raise RuntimeError("Drawer drive must be passive")

    move("Engage", 0.45, 0, y + 0.026, z)
    pull = y - joint.travel + 0.017
    move("Pull", 1.05, 0, pull, z)
    move("Release", 0.14, 0, pull + 0.01, z)
    move("Clear", 0.4, 0, pull + 0.01, high)
    opened = state[drawer]
    x0, y0, z0 = state[pos]
    move("Locate", 0.45, x0, y0, high)
    move("Reach", 0.55, x0, y0, z0)
    grip = 0.015
    move("Grasp", 0.24, x0, y0, z0, grip)
    move("Lift", 0.56, x0, y0, high, grip)
    lifted = state[pos][2]
    drop = asset.bounds[1][0] + 0.14
    move("Transfer", 0.8, drop, y0, high, grip)
    move("Lower", 0.95, drop, y0, 0.024, grip)
    move("Deposit", 0.24, drop, y0, 0.024)
    move("Retract", 0.85, drop, y0, high)
    push = y - state[drawer] - 0.035
    move("Return", 0.72, 0, push, high)
    move("Engage", 0.4, 0, push, z)
    move("Push", 1.0, 0, y - 0.016, z)
    move("Release", 0.14, 0, y - 0.03, z)
    move("Finish", 0.42, 0, y - 0.03, high)
    error = np.linalg.norm(state[pos] - [drop, y0, 0.020])
    passed = (
        opened >= 0.98 * joint.travel
        and lifted > asset.bounds[1][2] + 0.02
        and state[drawer] < 0.001
        and error < 0.025
    )
    return {
        "success": bool(passed),
        "placement_error_m": float(error),
        "opened_m": float(opened),
        "closed_m": float(state[drawer]),
        "lifted_z_m": float(lifted),
        "final_position_m": state[pos].tolist(),
        "steps": tick,
    }


class Frames:
    """Render the measured poses. Only the four fingertip spheres participate in contact."""

    def __init__(self, directory, link):
        self.directory = directory
        self.link = link
        self.index = 0
        if directory is not None:
            directory.mkdir(parents=True)

    def setup(self, places):
        import robographics as rg

        self.visuals = ra.Visuals(
            places, light=rg.Light((0.45, -0.7, 1.25), (0, -0.15, 0.23), 0.84, 4.6)
        )
        scene = self.visuals.scene
        self.renderer = rg.Renderer(1080, 720, shadow_size=1536)
        self.camera = rg.Camera((0.66, -0.98, 1.36), (0.075, -0.19, 0.229), fovy=35)
        self.live = []
        scene.add(
            rg.box((20, 20, 0.02)),
            rg.Material((162, 175, 185), 0.65),
            rg.pose((0, 0, -0.01)),
            instance=101,
        )
        drop = places[0].asset.bounds[1][0] + 0.14
        front = next(j.travel for j in places[0].asset.joints if j.name == self.link)
        # Outline the drop zone on the floor.
        for sign in (-1, 1):
            for dx, dy in [(0, 0.062), (0.062, 0)]:
                scene.add(
                    rg.box((0.125 if dy else 0.004, 0.125 if dx else 0.004, 0.0001)),
                    rg.Material((243, 207, 109)),
                    rg.pose((drop + sign * dx, -0.088 - front + sign * dy, 0)),
                    instance=102,
                )
        steel = rg.Material((179, 198, 212), 0.27, 0.8)
        rubber = rg.Material((29, 36, 43), 0.73)
        blue = rg.Material((33, 108, 183), 0.32, 0.25)

        def attach(mesh, material, xyz, finger=0):
            self.live.append((scene.add(mesh, material, instance=103), xyz, finger))

        attach(rg.cylinder(0.015, 1.22, 0.001), steel, (0, 0, 0.765))
        attach(rg.cylinder(0.028, 0.046, 0.002), rubber, (0, 0, 0.149))
        attach(rg.cylinder(0.029, 0.009, 0.001), steel, (0, 0, 0.164))
        attach(rg.box((0.116, 0.048, 0.043), 0.004), blue, (0, 0, 0.11))
        attach(rg.box((0.106, 0.043, 0.012), 0.0015), steel, (0, 0, 0.084))
        for side in (-1, 1):
            attach(rg.box((0.023, 0.038, 0.016), 0.002), rubber, (0, 0, 0.073), side)
            attach(rg.box((0.009, 0.018, 0.067), 0.001), steel, (0, 0, 0.035), side)
            attach(rg.box((0.009, 0.021, 0.018), 0.001), rubber, (0, 0, 0.009), side)
            for y in (-0.006, 0.006):
                attach(rg.sphere(0.005), rubber, (0, y, 0), side)

    def render(self, places, world, state):
        from PIL import Image

        if not hasattr(self, "visuals"):
            self.setup(places)
        self.visuals.update(world, state)
        q = state["arm.q"]
        for matrix, offset, side in self.live:
            matrix[:3, 3] = q[:3] + offset
            if side:
                matrix[0, 3] += side * (0.036 - q[3 if side < 0 else 4])
        return Image.fromarray(self.renderer.rgb(self.visuals.scene, self.camera))

    def __call__(self, places, world, state, label):
        from PIL import ImageDraw, ImageFont

        image = self.render(places, world, state)
        draw = ImageDraw.Draw(image)

        def font(size):
            try:
                return ImageFont.truetype("DejaVuSans.ttf", size)
            except OSError:
                return ImageFont.load_default(size)

        draw.rounded_rectangle((24, 24, 288, 155), radius=14, fill="#102334")
        draw.text((43, 38), "ROBOPHYSICS   /   SIM", font=font(16), fill="#91d7ee")
        draw.text((42, 65), label, font=font(31), fill="white")
        distance = state[world.key(f"case.{self.link}", "q")]
        draw.text((43, 115), f"Drawer   {1000 * distance:.0f} mm", font=font(20), fill="#e7eef1")
        self.index += 1
        image.save(self.directory / f"{self.index:04d}.png", compress_level=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--frames", type=Path, help="Render PNGs to a new directory at 100/3 fps")
    args = parser.parse_args()
    result = json.loads((args.directory / "motion.json").read_text())
    frames = Frames(args.frames, result["link"]) if args.frames else None
    report = rollout(ra.import_asset(args.directory / "mechanism.ggg"), result["link"], frames)
    print(json.dumps(report, indent=2))
    if not report["success"]:
        raise SystemExit(1)

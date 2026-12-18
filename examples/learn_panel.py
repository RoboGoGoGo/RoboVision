"""Learn a working control panel from rendered RGB-D, then apply new actions."""

import json

import numpy as np
import roboassets as ra
import robographics as rg

import robovision as rv

# Coordinates are local to the reference design. They are never used to seed
# detection. Logged probe points are consumed only after motion recovery.
PADS = {"a": (-0.087, 0.072), "b": (0.0, 0.072), "d": (0.087, 0.072)}
LIGHTS = {
    "held": (-0.087, 0.132, (44, 242, 193)),
    "memory": (0.0, 0.132, (255, 156, 36)),
    "gain": (0.087, 0.132, (74, 172, 255)),
    "interlock": (-0.034, 0.017, (249, 86, 124)),
}
TRAVEL = {"a": 0.007, "b": 0.006, "d": 3.3}
OFF = (23, 35, 43)
CASE = (41, 57, 72)
LIGHT = rg.Light((-0.3, -0.95, 0.5), (0, 0, 0.09), 0.32, 3.6)
WIDTH, HEIGHT = 512, 320
K = np.array([[590.0, 0.0, 255.5], [0.0, 590.0, 159.5], [0.0, 0.0, 1.0]])
POSE = np.array([[1, 0, 0, 0.012], [0, 0, 1, -0.44], [0, -1, 0, 0.094], [0, 0, 0, 1.0]])
FPS = 25


def console():
    """Independently authored tactile controls and indicator housings."""
    parts = []
    printings = []
    drives = []

    def block(
        name, x, y, z, w, d, h, color=CASE, *, link="fixed", trim=0.0, solid=False, round_=False
    ):
        parts.append(
            ra.Part(
                name,
                (x, y, z),
                (w, d, h),
                ra.Finish(color),
                link,
                mass=(0.015 if link != "fixed" and solid else 0.0),
                collision=solid,
                bevel=trim,
                round_axis="y" if round_ else None,
            )
        )

    block("body", 0, 0.008, 0.09, 0.288, 0.078, 0.18, CASE, solid=True, trim=0.006)
    block("inset", 0, -0.032, 0.09, 0.275, 0.002, 0.166, (58, 73, 87), trim=0.0008)
    block("rail", 0, -0.0335, 0.158, 0.224, 0.001, 0.0015, (131, 148, 155))
    for i, x in enumerate((-0.127, 0.127)):
        for j, z in enumerate((0.017, 0.163)):
            block(f"bolt_{i}_{j}", x, -0.034, z, 0.007, 0.002, 0.007, (142, 154, 170), round_=True)
            block(f"notch_{i}_{j}", x, -0.0351, z, 0.005, 0.0002, 0.001, CASE)
    for key, (x, z) in PADS.items():
        tag = "tag_" + key
        block(tag, x, -0.0335, 0.031, 0.058, 0.001, 0.013)
        text = {"a": "HOLD", "b": "TOGGLE", "d": "LEVEL"}[key]
        printings.append(ra.Marking("label_" + key, tag, text, style="key"))
        if key == "d":
            block("collar", x, -0.035, z, 0.054, 0.004, 0.054, (24, 32, 39), round_=True)
            block(
                "knob",
                x,
                -0.045,
                z,
                0.045,
                0.016,
                0.045,
                (182, 191, 199),
                link=key,
                solid=True,
                round_=True,
            )
            block("pointer", x, -0.054, z + 0.0125, 0.004, 0.002, 0.013, (247, 74, 15), link=key)
            drives.append(
                ra.Joint(
                    key, (0, -1, 0), TRAVEL[key], (x, -0.053, z + 0.0125), pivot=(x, -0.036, z)
                )
            )
        else:
            block("surround_" + key, x, -0.035, z, 0.065, 0.004, 0.043, (17, 28, 35), trim=0.0015)
            color = (81, 193, 178) if key == "a" else (241, 165, 66)
            block(
                "pad_" + key,
                x,
                -0.044,
                z,
                0.056,
                0.012,
                0.034,
                color,
                link=key,
                solid=True,
                trim=0.002,
            )
            drives.append(ra.Joint(key, (0, 1, 0), TRAVEL[key], (x, -0.05, z)))
    for name, (x, z, _) in LIGHTS.items():
        block("frame_" + name, x, -0.034, z, 0.052, 0.002, 0.016, (20, 29, 34), trim=0.0008)
        block(name, x, -0.0355, z, 0.046, 0.001, 0.010, OFF)
    return ra.Asset("panel", tuple(parts), tuple(drives), markings=tuple(printings))


class Logic:
    """Reference controller for generating observations and scoring new sequences."""

    def __init__(self):
        self.a = self.b = self.memory = self.interlock = False

    def update(self, a, b, d):
        if a >= 0.65 and not self.a:
            self.a = True
            self.interlock = True
        if b >= 0.65 and not self.b:
            self.b = True
            self.memory = not self.memory
            self.interlock = False
        if a <= 0.25:
            self.a = False
        if b <= 0.25:
            self.b = False
        return {
            "held": float(self.a),
            "memory": float(self.memory),
            "gain": float(d),
            "interlock": float(self.interlock),
        }


class Reference:
    def __init__(self, model):
        self.visuals = ra.Visuals([ra.Place("unit", model)], light=LIGHT)
        self.logic = Logic()
        scene = self.visuals.scene
        self.layers = {}
        for name, (x, z, color) in LIGHTS.items():
            n = 24 if name == "gain" else 1
            mesh = rg.box((0.046, 0.0008, 0.010))
            layers = []
            for i in range(1, n + 1):
                rgb = np.array(OFF) + np.subtract(color, OFF) * i / n
                layers.append(
                    scene.add(mesh, rg.Material(tuple(rgb)), rg.pose((x, -0.032, z)), instance=11)
                )
            self.layers[name] = layers

    def set(self, inputs):
        for key, position in inputs.items():
            self.visuals.set_joint("unit", key, position * TRAVEL[key])
        states = self.logic.update(**inputs)
        for name, layers in self.layers.items():
            active = round(states[name] * len(layers))
            for i, part in enumerate(layers, 1):
                part[1, 3] = -0.0366 if i == active else -0.032
        return states


def protocol():
    """Isolated interventions, with the schedule rearranged in the holdout."""
    pulse = np.sin(np.linspace(0, np.pi, 17)) ** 2
    frames = []
    trials = []
    fit, check = "ab_dadb_", "db_a_bda"
    for key in fit + check:
        i = len(frames)
        for q in pulse:
            frames.append({k: float(q) if key == k else 0.0 for k in PADS})
        trials.append({"start": i, "stop": len(frames), "target_m": PADS.get(key)})
    return frames, {"trials": trials, "check_start": len(fit) * len(pulse)}


def setup(model):
    bounds = model.bounds
    box = ra.Part(
        "proxy",
        tuple(bounds.mean(axis=0)),
        tuple(np.ptp(bounds, axis=0)),
        ra.Finish(CASE),
        "body",
        mass=1.3,
    )
    record = ra.ggg.dumps(ra.Asset("scan", (box,)), inline=True)
    return rv.Node("station", "object", record, (0, 0, 0))


def probe(device, preview=None):
    """Press and release using only forces applied to a Cartesian carriage."""
    from dataclasses import replace

    from drawer_task import gantry

    device.reset()
    robot = gantry()
    joint = next(j for j in device.place.asset.joints if j.name == "control")
    x, y, z = joint.handle
    radius = 0.008
    tip = replace(
        robot.spheres[0], body=robot.body_names.index("z"), center=(0, 0, 0), radius=radius
    )
    start = np.array([x, y - radius - 0.026, z, 0.0, 0.0])
    world = ra.make_world(
        [device.place],
        dt=0.0025,
        arm=robot.arm,
        q=start,
        spheres=(tip,),
        speed_limits=robot.speed,
        limits=robot.limits,
        iterations=12,
    )
    q = world.key("station.control", "q")
    force = world.key("station.control", "effort")
    current = world.key("station.load", "current")
    state = world.observe()
    load = np.array([0.0, 0.0, 9.81 * 0.3, 0.0, 0.0])
    travel = active = 0.0
    for step in range(480):
        target = start.copy()
        k = np.clip(min((step - 36) / 136, (390 - step) / 136), 0, 1)
        target[1] += (0.026 + joint.travel + 0.007) * k * k * (3 - 2 * k)
        command = 2600 * (target - state["arm.q"]) - 62 * state["arm.v"] + load
        state = world.step({"arm.effort": np.clip(command, -robot.effort, robot.effort)})
        device.observe(world, state)
        if state[force] != 0:
            raise RuntimeError("Unexpected direct effort on switch")
        travel = max(travel, float(state[q]))
        active = max(active, float(state[current]))
        if preview is not None and step % 8 == 0:
            preview(device, world, state)
    if (
        travel < 0.95 * joint.travel
        or abs(state[q]) > 1e-5
        or active < 1e-5
        or abs(state[current]) > 1e-8
    ):
        raise RuntimeError("The passive button did not switch on and return after contact")
    return {
        "peak_m": travel,
        "limit_m": joint.travel,
        "returned_m": float(state[q]),
        "peak_current_a": active,
        "released_current_a": float(state[current]),
        "direct_switch_effort_n": 0.0,
        "steps": step + 1,
    }


def capture(model, node, actions, *, noise=0.0, save=None):
    """Stream the sensor frames. Save a native action recording only when requested."""
    import robovision.recording as recording

    renderer = rg.Renderer(WIDTH, HEIGHT, shadow_size=512)
    camera = rg.Camera(
        tuple(POSE[:3, 3]), (0.012, 0.0, 0.094), intrinsics=(590.0, 590.0, 255.5, 159.5)
    )
    panel = Reference(model)
    rng = np.random.default_rng(284)
    intrinsics = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
    if save:
        scene = rv.Scene(rv.Camera(intrinsics, (0, -0.44, 0.094), 0.20), (node,))
        scene.save(save)
        writer = recording.Writer(save, "action")
    for i, action in enumerate(actions):
        panel.set(action)
        frame = renderer.render(panel.visuals.scene, camera)
        depth = frame.depth
        if noise:
            depth = np.where(depth > 0, depth + rng.normal(0, noise, depth.shape), 0).astype(
                np.float32
            )
            depth[rng.random(depth.shape) < 0.02] = np.nan
        if save:
            writer.frame(i, frame.rgb, depth=depth, pose=POSE)
        yield frame.rgb, depth
    if save:
        writer.finish(
            entities=recording.entities_for(scene, []),
            calibration={"fixed_camera": True, "intrinsics": intrinsics},
            fps=FPS,
        )


def match(points, measured, max_distance):
    """One-to-one spatial pairing for evaluation only."""
    from scipy.optimize import linear_sum_assignment

    names = list(points)
    detected = list(measured)
    if len(names) != len(detected):
        raise RuntimeError(f"Expected {len(names)} items, recovered {len(detected)}")
    distances = np.linalg.norm(
        np.array(list(points.values()))[:, None] - np.array(list(measured.values())), axis=2
    )
    i, j = linear_sum_assignment(distances)
    if distances[i, j].max() > max_distance:
        raise RuntimeError("Discovered locations do not match the test panel")
    return {names[k]: detected[index] for k, index in zip(i, j, strict=True)}


def mapping(device):
    asset = device.place.asset
    inputs = match(
        PADS, {j.name: np.array(j.pivot or j.handle)[[0, 2]] for j in asset.joints}, 0.006
    )
    outputs = match(
        {k: (x, z) for k, (x, z, _) in LIGHTS.items()},
        {p.name: np.array(p.center)[[0, 2]] for p in asset.parts if p.name in device.levels},
        0.006,
    )
    return inputs, outputs


def sequence():
    """Overlapping actions, partial turns and a new order, absent from capture."""
    t = np.arange(144)

    def pulse(at):
        return np.sin(np.clip((t - at) / 22, 0, 1) * np.pi) ** 2

    a = pulse(13) + pulse(87)
    b = pulse(43) + pulse(101)
    d = np.interp(t, [0, 10, 29, 61, 84, 112, 138], [0, 0, 0.36, 0.36, 1, 0.76, 0])
    return [{"a": float(x), "b": float(y), "d": float(z)} for x, y, z in zip(a, b, d, strict=True)]


def observed_gain():
    """Indicator intensity from the fixed RGB camera on the new action sequence."""
    reference = Reference(console())
    renderer = rg.Renderer(WIDTH, HEIGHT, shadow_size=512)
    camera = rg.Camera(
        tuple(POSE[:3, 3]), (0.012, 0.0, 0.094), intrinsics=(590.0, 590.0, 255.5, 159.5)
    )
    # Measure an independent render at the gain indicator. The mechanical
    # dial position and normalized pixel intensity can be different.
    x, z, _ = LIGHTS["gain"]
    u, v, _ = K @ np.array([(x - POSE[0, 3]) / 0.404, (POSE[2, 3] - z) / 0.404, 1])
    pixels = []
    for action in sequence():
        reference.set(action)
        image = renderer.rgb(reference.visuals.scene, camera)
        pixels.append(
            np.median(image[int(v) - 3 : int(v) + 4, int(u) - 8 : int(u) + 9], axis=(0, 1))
        )
    delta = np.subtract(pixels, pixels[0])
    contrast = delta[np.argmax(np.linalg.norm(delta, axis=1))]
    if np.linalg.norm(contrast) < 50:
        raise RuntimeError("Could not see the reference dial indicator")
    observed = delta @ contrast / (contrast @ contrast)
    return observed


def evaluate(device):
    inputs, outputs = mapping(device)
    joints = {j.name: j for j in device.place.asset.joints}
    device.reset()
    observed = observed_gain()
    estimated = []
    errors = {k: [] for k in LIGHTS}
    reference = Logic()
    for action in sequence():
        expected = reference.update(**action)
        values = device.sample(
            {link: joints[link].travel * action[name] for name, link in inputs.items()}
        )
        estimated.append(values[outputs["gain"]])
        for k, output in outputs.items():
            errors[k].append(abs(values[output] - expected[k]))
    result = {
        k: {"mae": float(np.mean(err)), "max": float(np.max(err))} for k, err in errors.items()
    }
    brightness_mae = float(np.mean(abs(observed - estimated)))
    if any(row["max"] > 0.01 for k, row in result.items() if k != "gain") or brightness_mae > 0.12:
        raise RuntimeError("A learned response failed on new actions")
    return {
        "frames": len(sequence()),
        "gain_visible_mae": brightness_mae,
        "normalized_level_error": result,
        "travel_error": {k: abs(joints[v].travel - TRAVEL[k]) for k, v in inputs.items()},
    }


def run(destination, *, noise=0.0, save_capture=False):
    from robovision.recording import publish

    if not 0 <= noise < np.inf:
        raise ValueError("Supply finite nonnegative noise")
    model = console()
    node = setup(model)
    actions, trials = protocol()
    with publish(destination) as root:
        output = root / "discovery"
        samples = capture(
            model, node, actions, noise=noise, save=root / "take" if save_capture else None
        )
        result = rv.discover_parts(
            node,
            samples,
            intrinsics=K,
            world_from_camera=POSE,
            resolution=216,
            tolerance_m=max(0.001, 3 * noise),
            trials=trials,
            signal=True,
            appearance=True,
        )
        info = result.save(output, validate=True, preview=True, fps=FPS)
        (root / "trials.json").write_text(json.dumps(trials, indent=2) + "\n")
        device = rv.Device.load(output, source_fps=FPS)
        summary = {
            "frames": len(actions),
            "check_start": trials["check_start"],
            "noise_m": noise,
            "mechanisms": len(info["controls"]),
            "outputs": [
                {"rule": row["rule"], "check_error": row["check_error"]}
                for row in info["responses"]["outputs"].values()
            ],
            "new_sequence": evaluate(device),
            "probe": probe(device),
        }
        if save_capture:
            rv.export_assets(root / "take", root / "panel.ggg", parts=output / "parts.json")
            rv.export_scenario(root / "take", root / "room", parts=output / "parts.json")
            (fixture,) = rv.Scenario.load(root / "room").scene.nodes
            if (
                fixture.record != result.node.record
                or (root / "panel.ggg").read_bytes() != result.node.record
            ):
                raise RuntimeError("Asset or scenario did not retain the learned mechanism")
        (root / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--noise", type=float, default=0.0, help="Gaussian depth standard deviation in metres"
    )
    parser.add_argument(
        "--save-capture",
        action="store_true",
        help="Also write RGB-D frames and check the asset and scenario exports",
    )
    args = parser.parse_args()
    result = run(args.output, noise=args.noise, save_capture=args.save_capture)
    print(json.dumps(result, indent=2))

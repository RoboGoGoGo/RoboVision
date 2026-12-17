"""Drive a reconstructed tray under load. Use slide effort or a contact-only probe."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import roboassets as ra


def draw(places, *, probe=False):
    import robographics as rg
    from PIL import Image, ImageDraw, ImageFont

    # Color the moving proxy for inspection without changing its physics.
    model = places[0].asset
    parts = tuple(
        replace(
            p,
            finish=ra.Finish((36, 145, 155) if p.link == model.joints[0].name else (206, 214, 221)),
        )
        for p in model.parts
    )
    case = replace(places[0], asset=replace(model, parts=parts))
    vis = ra.Visuals([case, places[1]], light=rg.Light((0.3, -0.35, 1.6), (0, -0.14, 0.23), 1, 4.3))
    vis.scene.add(
        rg.box((12, 12, 0.02)),
        rg.Material((100, 119, 139), 0.72),
        rg.pose((0, 0, -0.01)),
        instance=104,
    )
    renderer = rg.Renderer(900, 600, shadow_size=1024)
    camera = rg.Camera((0.62, -0.72, 1.55), (0, -0.112, 0.18), fovy=34)
    font = ImageFont.load_default(size=21)

    if probe:
        marker = vis.scene.add(rg.sphere(0.005), rg.Material((241, 56, 68), 0.38), instance=105)
        detail = rg.Renderer(280, 192, shadow_size=512)
        joint = model.joints[0]

    def render(world, state, q):
        vis.update(world, state)
        if probe:
            marker[:3, 3] = state["arm.q"][:3]
        image = Image.fromarray(renderer.rgb(vis.scene, camera))
        pen = ImageDraw.Draw(image)
        if probe:
            center = np.asarray(joint.handle) + np.asarray(joint.axis) * q
            closeup = rg.Camera(tuple(center + [0.038, -0.033, -0.135]), tuple(center), fovy=34)
            crop = Image.fromarray(detail.rgb(vis.scene, closeup))
            pen.rectangle((9, 9, 292, 204), fill="#0d2335")
            image.paste(crop, (11, 11))
            pen.rectangle((9, 204, 292, 240), fill="#0d2335")
            pen.text((20, 210), "Contact probe", font=font, fill="#ff858c")
        pen.rectangle((0, 544, 900, 600), fill="#0d2335")
        pen.text((24, 560), "Reconstructed slide", font=font, fill="#64ded9")
        pen.text((290, 560), f"{q * 100:4.1f} cm", font=font, fill="white")
        pen.text((575, 560), "40 g free payload", font=font, fill="#ffb95c")
        return image

    return render


def _probe(places, preview):
    from drawer_task import gantry

    robot = gantry()
    asset = places[0].asset
    (joint,) = asset.joints
    if joint.pivot is not None or joint.axis[1] > -0.999:
        raise ValueError("The probe example requires a front-facing slide along -Y")
    bar = next(p for p in asset.parts if p.name == asset.sites[0].part)
    x, _, z = joint.handle
    radius = 0.005
    behind = bar.center[1] + bar.half[1] + 2 * radius
    below = bar.center[2] - bar.half[2] - 3 * radius
    front = asset.bounds[0, 1] - 0.03
    origin = np.array([x, front, below, 0.0, 0.0])
    # Use a single spherical probe on the Cartesian carriage.
    tip = replace(
        robot.spheres[0], body=robot.body_names.index("z"), center=(0, 0, 0), radius=radius
    )
    world = ra.make_world(
        places,
        dt=0.003,
        arm=robot.arm,
        q=origin,
        spheres=(tip,),
        speed_limits=robot.speed,
        limits=robot.limits,
        iterations=8,
    )
    position = world.key("cargo.body", "position")
    slide = world.key(f"case.{joint.name}", "q")
    drive = world.key(f"case.{joint.name}", "effort")
    gravity = np.array([0, 0, 9.81 * 0.3, 0, 0])
    state = world.step({"arm.effort": gravity}, steps=40)
    cargo = state[position].copy()
    peak = slip = 0.0
    ticks = 40
    render = draw(places, probe=True) if preview else None
    frames = []

    def move(seconds, target_y, target_z):
        nonlocal origin, state, peak, slip, ticks
        target = np.array([x, target_y, target_z, 0.0, 0.0])
        steps = round(seconds / world.dt)
        for k in range(steps):
            t = (k + 1) / steps
            desired = origin + (target - origin) * (3 - 2 * t) * t * t
            command = 2200 * (desired - state["arm.q"]) - 60 * state["arm.v"] + gravity
            state = world.step({"arm.effort": np.clip(command, -robot.effort, robot.effort)})
            ticks += 1
            if state[drive] != 0:
                raise RuntimeError("The slide must remain passive")
            q = float(state[slide])
            if render and (ticks - 40) % 15 == 0:
                frames.append(render(world, state, q))
            peak = max(peak, q)
            slip = max(
                slip, float(np.linalg.norm(state[position] - cargo - np.asarray(joint.axis) * q))
            )
        origin = target

    move(0.3, behind, below)
    move(0.2, behind, z)
    if np.linalg.norm(state["arm.q"][:3] - [x, behind, z]) > 0.004:
        raise RuntimeError("Probe failed to reach the gap behind the pull")
    if abs(state[slide]) > 0.001:
        raise RuntimeError("Probe disturbed the drawer before pulling")
    move(1.3, behind - joint.travel - radius - 0.001, z)
    opened = float(state[slide])
    move(0.18, behind - opened, z)
    move(0.18, behind - opened, below)
    move(0.3, front - opened, below)
    move(0.2, front - opened, z)
    move(1.5, bar.center[1] - bar.half[1] - radius + 0.001, z)
    move(0.25, front, z)
    q = float(state[slide])
    if opened < 0.95 * joint.travel or q > 0.005 or slip > 0.01:
        raise RuntimeError(f"Probe failed {opened=}, {q=}, {slip=}")
    if frames:
        frames[0].save(
            preview, save_all=True, append_images=frames[1:], duration=45, loop=0, quality=86
        )
    return {
        "steps": ticks,
        "peak_m": peak,
        "final_m": q,
        "max_relative_drift_m": slip,
        "slide_effort_N": 0.0,
    }


def run(library, preview=None, *, probe=False):
    with ra.ObservationLibrary(library) as items:
        asset = ra.ggg.loads(next(iter(items)).record())
    (joint,) = asset.joints
    block = ra.Asset(
        "block",
        (
            ra.Part(
                "box",
                (0, 0, 0),
                (0.04,) * 3,
                ra.Finish((250, 119, 28)),
                "body",
                0.04,
                friction=1,
                bevel=0.002,
            ),
        ),
    )
    # Find the floor under the center of the moving assembly. Reject a solid panel.
    moving = [p for p in asset.parts if p.link == joint.name and p.collision]
    low = np.min([p.center - p.half for p in moving], axis=0)
    high = np.max([p.center + p.half for p in moving], axis=0)
    xy = (low + high)[:2] / 2
    floor = max(
        p.center[2] + p.half[2]
        for p in moving
        if np.all(abs(xy - p.center[:2]) < p.half[:2] + 0.02)
    )
    if floor + 0.0402 > high[2]:
        raise ValueError("No room for a 40 mm block in the moving tray")
    places = [ra.Place("case", asset), ra.Place("cargo", block, (*xy, floor + 0.0202))]
    if probe:
        return _probe(places, preview)
    world = ra.make_world(places)
    render = draw(places) if preview else None
    frames = []
    force = world.key(f"case.{joint.name}", "effort")
    slide = world.key(f"case.{joint.name}", "q")
    speed = world.key(f"case.{joint.name}", "v")
    position = world.key("cargo.body", "position")
    state = world.step(steps=40)
    start = state[position].copy()
    peak = slip = 0.0
    for i in range(90):
        # Smooth reference motion with effort feedback from the slide alone.
        phase = min(1, (i % 45 + 0.5) / 38)
        sign = 1 if i < 45 else -1
        omega = np.pi / (38 * 10 * world.dt)
        target = joint.travel * 0.5 * (1 - sign * np.cos(np.pi * phase))
        velocity = sign * joint.travel * 0.5 * omega * np.sin(np.pi * phase)
        effort = float(np.clip(50 * (target - state[slide]) + 7 * (velocity - state[speed]), -1, 1))
        state = world.step({force: effort}, steps=10)
        q = float(state[slide])
        peak = max(peak, q)
        relative = state[position] - start - np.asarray(joint.axis) * q
        slip = max(slip, float(np.linalg.norm(relative)))
        if render:
            frames.append(render(world, state, q))
    if peak < 0.9 * joint.travel or q > 0.01 or slip > 0.005:
        raise RuntimeError(f"Loaded slide check failed {peak=}, {q=}, {slip=}")
    if frames:
        frames[0].save(
            preview, save_all=True, append_images=frames[1:], duration=50, loop=0, quality=86
        )
    return {"steps": 940, "peak_m": peak, "final_m": q, "max_relative_drift_m": slip}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--preview", type=Path)
    parser.add_argument(
        "--probe", action="store_true", help="Use only probe contact to open and close the tray"
    )
    args = parser.parse_args()
    print(json.dumps(run(args.library, args.preview, probe=args.probe), indent=2))

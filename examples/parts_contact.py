"""Drive a reconstructed tray under load. Only its slide receives effort."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import roboassets as ra


def draw(places):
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

    def render(world, state, q):
        vis.update(world, state)
        image = Image.fromarray(renderer.rgb(vis.scene, camera))
        pen = ImageDraw.Draw(image)
        pen.rectangle((0, 544, 900, 600), fill="#0d2335")
        pen.text((24, 560), "Reconstructed slide", font=font, fill="#64ded9")
        pen.text((290, 560), f"{q * 100:4.1f} cm", font=font, fill="white")
        pen.text((575, 560), "40 g free payload", font=font, fill="#ffb95c")
        return image

    return render


def run(library, preview=None):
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
    args = parser.parse_args()
    print(json.dumps(run(args.library, args.preview), indent=2))

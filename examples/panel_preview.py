"""Render synchronized reference and reconstruction views and a contact replay."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import roboassets as ra
import robographics as rg
from learn_panel import Reference, console, mapping, observed_gain, probe, sequence
from PIL import Image, ImageDraw, ImageFont

import robovision as rv

INK = "#f3f6f8"
SUB = "#a2b5ca"
BASE = "#0d1520"
LINE = "#25364a"
MINT = "#50e5bb"
AMBER = "#ffb75a"
BLUE = "#69bffc"
PINK = "#ff8792"
COLORS = (MINT, AMBER, BLUE, PINK)
LIGHT = rg.Light((-0.54, -1.15, 0.52), (0, 0, 0.10), 0.62, 2.1)


@lru_cache
def font(size, weight):
    face = {"bold": "DejaVuSans-Bold", "normal": "DejaVuSans", "mono": "DejaVuSansMono"}[weight]
    try:
        return ImageFont.truetype(face + ".ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def text(pen, x, y, label, size=17, color=INK, weight="normal", anchor="lm"):
    pen.text((x, y), label, font=font(size, weight), fill=color, anchor=anchor)


def stage(visuals):
    scene = visuals.scene
    scene.light = LIGHT
    scene.add(
        rg.box((6, 6, 0.016)),
        rg.Material((31, 42, 57), 0.92),
        rg.pose((0, 0, -0.008)),
        instance=134,
    )
    scene.add(
        rg.box((6, 0.01, 3)),
        rg.Material((44, 62, 83), 0.95),
        rg.pose((0, 0.095, 0.25)),
        instance=135,
    )


def readout(pen, left, levels):
    for i, ((key, value), color) in enumerate(zip(levels.items(), COLORS, strict=True)):
        x = left + 30 + 134 * i
        pen.ellipse((x, 418, x + 13, 431), fill=color if value > 0.01 else LINE)
        label = {
            "held": "Hold",
            "memory": "Toggle",
            "interlock": "Set/reset",
            "gain": f"Light {value * 100:.0f}%",
        }[key]
        text(pen, x + 22, 425, label, 18, color if value > 0.01 else SUB)


def plot(pen, area, values, current, color):
    x, y, w, h = area
    end = len(values) - 1
    pen.line((x, y + h, x + w, y + h), fill=LINE, width=1)
    points = [(round(x + w * i / end), round(y + h * (1 - v))) for i, v in enumerate(values)]
    pen.line(points, fill="#43566b", width=2)
    if current:
        pen.line(points[: current + 1], fill=color, width=3)
    px, py = points[current]
    pen.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color)


def compare(device):
    device.reset()
    reference = Reference(console())
    rebuilt = ra.Visuals([device.place])
    stage(reference.visuals)
    stage(rebuilt)
    display = device.attach(rebuilt)
    inputs, lights = mapping(device)
    renderer = rg.Renderer(576, 336, shadow_size=1024)
    travel = {j.name: j.travel for j in device.place.asset.joints}
    frames = sequence()
    measured = observed_gain()
    for i, action in enumerate(frames):
        expected = reference.set(action)
        expected["gain"] = float(measured[i])
        q = {k: travel[k] * action[n] for n, k in inputs.items()}
        levels = device.sample(q)
        for key, value in q.items():
            rebuilt.set_joint(device.node.name, key, value)
        display.update()
        actual = {k: levels[n] for k, n in lights.items()}
        if i % 2:
            continue
        frame = Image.new("RGB", (1184, 606), BASE)
        pen = ImageDraw.Draw(frame)
        left = 12
        for vis, label, states, direction in [
            (reference.visuals, "Reference panel", expected, -1),
            (rebuilt, "Reconstructed panel", actual, 1),
        ]:
            phase = 2 * np.pi * i / len(frames)
            camera = rg.Camera(
                (
                    direction * (0.102 + 0.052 * np.cos(phase)),
                    -0.482,
                    0.169 + 0.021 * np.sin(phase),
                ),
                (0, -0.012, 0.087),
                fovy=26.9,
                exposure=0.94,
            )
            pixels = renderer.rgb(vis.scene, camera)
            frame.paste(Image.fromarray(pixels), (left, 57))
            text(pen, left + 16, 30, label, 24, INK, "bold")
            text(
                pen,
                left + 558,
                30,
                "Measured" if direction < 0 else "Predicted",
                16,
                SUB,
                "normal",
                "rm",
            )
            readout(pen, left, states)
            left += 584
        pen.line((18, 454, 1166, 454), fill=LINE)
        text(pen, 28, 480, "New actions", 20, INK, "bold")
        text(pen, 1152, 480, f"{i / 25:4.2f} s", 18, SUB, "mono", "rm")
        for j, (key, label) in enumerate((("a", "Hold"), ("b", "Toggle"), ("d", "Dial"))):
            y = 511 + j * 34
            text(pen, 28, y + 6, label, 16, SUB)
            plot(pen, (132, y - 4, 1018, 18), [a[key] for a in frames], i, COLORS[j])
        cursor = round(132 + 1018 * i / (len(frames) - 1))
        pen.line((cursor, 500, cursor, 596), fill=INK, width=1)
        yield frame


def contact(device):
    vis = ra.Visuals([device.place])
    stage(vis)
    display = device.attach(vis)
    tip = vis.scene.add(rg.sphere(0.008), rg.Material((245, 111, 66), 0.37), instance=148)
    shaft = vis.scene.add(
        rg.cylinder(0.004, 0.22),
        rg.Material((201, 208, 224), 0.3, 0.7),
        rg.pose(rotation=np.roll(np.eye(3), 2, axis=0)),
        instance=149,
    )
    renderer = rg.Renderer(736, 432, shadow_size=1024)
    camera = rg.Camera((-0.334, -0.282, 0.173), (-0.064, -0.042, 0.087), fovy=33, exposure=0.86)
    images = []
    travel = []
    amps = []

    def capture(device, world, state):
        vis.update(world, state)
        display.update()
        tip[:3, 3] = state["arm.q"][:3]
        shaft[:3, 3] = tip[:3, 3] - [0, 0.115, 0]
        images.append(Image.fromarray(renderer.rgb(vis.scene, camera)))
        travel.append(float(state[world.key("station.control", "q")]) * 1000)
        amps.append(float(state[world.key("station.load", "current")]) * 1000)

    stats = probe(device, capture)
    for i, image in enumerate(images):
        out = Image.new("RGB", (1120, 472), BASE)
        out.paste(image, (20, 20))
        pen = ImageDraw.Draw(out)
        text(pen, 786, 46, "Contact test", 27, INK, "bold")
        text(pen, 786, 85, "Only the robot is driven", 18, SUB)
        for y, label, values, unit, col in [
            (143, "Button travel", travel, "mm", MINT),
            (269, "Circuit current", amps, "mA", AMBER),
        ]:
            text(pen, 786, y, label, 17, SUB)
            text(pen, 1090, y, f"{values[i]:.1f} {unit}", 21, col, "mono", "rm")
            plot(pen, (786, y + 24, 304, 53), np.array(values) / max(values), i, col)
        pen.line((786, 385, 1090, 385), fill=LINE, width=1)
        text(pen, 786, 418, "Switch command", 17, SUB)
        text(pen, 1090, 418, f"{stats['direct_switch_effort_n']:.1f} N", 20, INK, "mono", "rm")
        yield out


def save(frames, destination, duration, *, inspect=False):
    if inspect:
        frame = next(frame for i, frame in enumerate(frames) if i == 26)
        frame.save(destination.with_suffix(".png"))
        return
    first = next(frames)
    first.save(
        destination,
        save_all=True,
        append_images=list(frames),
        loop=0,
        duration=duration,
        quality=88,
        method=5,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    device = rv.Device.load(args.bundle, source_fps=25)
    save(compare(device), args.output / "learned-panel.webp", 80, inspect=args.inspect)
    save(contact(device), args.output / "panel-contact.webp", 40, inspect=args.inspect)

"""Render a scripted transfer, estimate the hinge and infer interaction intervals."""

import argparse
from pathlib import Path

import numpy as np
import roboassets as ra
import robographics as rg
from PIL import Image, ImageDraw, ImageFont

import robovision as rv
from robovision.recording import Writer, entities_for, publish, world_from_first

FPS = 12
LABELS = {"panel": "cabinet door", "cup": "cup", "tool": "robot gripper"}
START = (0.29, 0.81, 0)
CASE = (-0.035, 1.19, 0)


def phase(i, start, end):
    t = np.clip((i - start) / (end - start), 0, 1)
    return float(t * t * (3 - 2 * t))


def gripper(gap):
    metal = ra.Finish((60, 72, 92), 0.35, 0.5)
    shell = ra.Finish((242, 158, 45), 0.34, 0.2)
    pads = ra.Finish((32, 40, 49))
    parts = [
        ra.Part("motor", (0, 0, 0.155), (0.118, 0.058, 0.048), shell, bevel=0.007),
        ra.Part("rail", (0, 0, 0.127), (0.174, 0.034, 0.012), metal, bevel=0.002),
        ra.Part("cap", (0, 0, 0.188), (0.064, 0.046, 0.018), metal, bevel=0.004),
    ]
    for sign, side in ((1, "right"), (-1, "left")):
        parts.extend(
            [
                ra.Part(
                    side,
                    (sign * (gap + 0.011), 0, 0.088),
                    (0.014, 0.028, 0.078),
                    metal,
                    bevel=0.003,
                ),
                ra.Part(
                    side + "_pad",
                    (sign * (gap + 0.002), 0, 0.072),
                    (0.004, 0.031, 0.045),
                    pads,
                    bevel=0.001,
                ),
            ]
        )
    return ra.Asset("gripper", tuple(parts))


def render(take):
    camera = rv.Camera((565, 565, 399.5, 239.5), (0, -0.966, -0.26), 0.49)
    cabinet = ra.storage(width=0.48, depth=0.4, height=0.58, shelves=0)
    cup = ra.reference("mug")
    scene = rv.Scene(
        camera,
        (
            rv.Node("case", "cabinet", ra.ggg.dumps(cabinet, inline=True), CASE, role="container"),
            rv.Node("cup", "cup", ra.ggg.dumps(cup, inline=True), START, yaw=-1.13),
        ),
        evidence={"source": "scripted RGB-D with known templates"},
    )
    room = ra.Asset(
        "room",
        (
            ra.Part(
                "bench", (0, 1, -0.022), (4, 3, 0.044), ra.Finish((210, 192, 165), 0.54, 0, "oak")
            ),
            ra.Part("wall", (0, 1.55, 0.65), (4, 0.04, 1.3), ra.Finish((195, 204, 213))),
            ra.Part(
                "trim", (0, 1.516, 0.05), (4, 0.028, 0.1), ra.Finish((246, 244, 235)), bevel=0.004
            ),
        ),
    )
    renderer = rg.Renderer(800, 480, shadow_size=1024)
    light = rg.Light((0.45, -0.68, 1), (0, 1, 0.25), 1.45, 4.0)
    truth = []
    with publish(take) as root:
        scene._write(root)
        writer = Writer(root, "action")
        for i in range(92):
            angle = cabinet.joints[0].travel * (phase(i, 19, 35) - phase(i, 71, 87))
            truth.append(angle)
            pos = np.array(START) + [
                -0.30 * phase(i, 35, 47),
                0.355 * phase(i, 47, 57),
                0.155 * phase(i, 9, 19) - 0.059 * phase(i, 57, 61),
            ]
            gap = 0.044 + 0.032 * (1 - phase(i, 2, 8) + phase(i, 62, 65))
            wrist = pos + [
                0,
                -0.53 * phase(i, 67, 75),
                0.09 * (1 - phase(i, 0, 4)) + 0.097 * phase(i, 64, 67),
            ]
            wrist[0] += 0.68 * phase(i, 73, 84)
            vis = ra.Visuals(
                [
                    ra.Place("room", room),
                    ra.Place("case", cabinet, CASE),
                    ra.Place("cup", cup, pos, yaw=-1.13),
                    ra.Place("tool", gripper(gap), wrist),
                ],
                light=light,
            )
            vis.set_joint("case", "door", angle)
            frame = renderer.render(vis.scene, camera.render_camera())
            row = writer.frame(i, frame.rgb, depth=frame.depth, pose=world_from_first(camera))
            for track, label in (
                ("panel", "case.door"),
                ("cup", "cup.body"),
                ("tool", "tool.fixed"),
            ):
                mask = frame.instance == vis.labels[label]
                if mask.any():
                    writer.observe(row, track, rv.Instance(LABELS[track], 1.0, mask))
        writer.finish(
            entities=entities_for(scene, LABELS.items()),
            fps=FPS,
            calibration={
                "intrinsics": camera.intrinsics,
                "fixed_camera": True,
                "source": "renderer",
            },
        )
    return truth


def preview(take, graph, destination):
    """Annotate the measured angle and detected milestones after inference."""
    frames = []
    font = ImageFont.load_default(size=19)
    milestones = {
        "pick_up_candidate": "Lift?",
        "open": "Open",
        "place_inside_candidate": "Inside?",
        "close": "Close",
    }
    ends = {e["event"]: e["end_frame"] for e in graph.data["events"]}
    for row in graph.data["states"]:
        index = row["frame"]
        angle = row["observations"].get("case", {}).get("q")
        frame = Image.new("RGB", (800, 554), "#11283b")
        with Image.open(take / f"frames/{index:08d}.png") as rgb:
            frame.paste(rgb)
        draw = ImageDraw.Draw(frame)
        text = "Door angle unknown" if angle is None else f"Door  {np.degrees(angle):.1f} deg"
        draw.text((26, 505), text, fill="white", font=font)
        for j, (event, title) in enumerate(milestones.items()):
            x = 230 + 140 * j
            active = index >= ends.get(event, np.inf)
            draw.rounded_rectangle(
                (x, 496, x + 120, 537), 9, fill="#7ce1c0" if active else "#253f55"
            )
            draw.text(
                (x + 60, 516),
                title,
                anchor="mm",
                font=font,
                fill="#11283b" if active else "#c0cedd",
            )
        frames.append(frame)
    frames[0].save(
        destination,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / FPS),
        loop=0,
        quality=79,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    root = parser.parse_args().output
    take = root / "recording"
    truth = render(take)
    graph = rv.build_graph(take, links=["case.door_panel=panel"])
    graph.save(root / "graph")
    errors = [
        abs(row["observations"]["case"]["q"] - truth[row["frame"]])
        for row in graph.data["states"]
        if "case" in row["observations"]
    ]
    print(
        f"Hinge fits {len(errors)}/{len(truth)}, maximum error {np.degrees(max(errors)):.2f} degrees"
    )
    for event in graph.data["events"]:
        print(event["event"], event["object"], event["start_frame"], event["end_frame"])
    assert len(errors) == len(truth) and np.degrees(max(errors)) < 2
    assert [
        e["event"]
        for e in graph.data["events"]
        if e["event"] not in ("contact_candidate", "carry_candidate")
    ] == ["pick_up_candidate", "open", "release_candidate", "place_inside_candidate", "close"]
    preview(take, graph, root / "preview.webp")
    opts = {"graph": root / "graph"}
    print(rv.export_assets(take, root / "library", **opts))
    scenario = rv.export_scenario(take, root / "scenario", steps=100, **opts)
    print(scenario)
    assert scenario["validation"]["ok"]
    print(
        rv.export_demonstration(
            take,
            root / "episode",
            instruction="Put the cup in the cabinet and close the door",
            **opts,
        )
    )


if __name__ == "__main__":
    main()

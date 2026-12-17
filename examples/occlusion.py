"""Measure mask association and camera compensation on a scripted tabletop pan."""

import argparse
from pathlib import Path

import numpy as np
import roboassets as ra
import robographics as rg
from PIL import Image, ImageDraw, ImageFont

import robovision as rv
from robovision.stabilization import Stabilizer
from robovision.tracking import assign


def views():
    table = ra.Asset(
        "workbench",
        (
            ra.Part(
                "top", (0, 0, -0.018), (2, 1.6, 0.036), ra.Finish((196, 161, 130), 0.48, 0, "oak")
            ),
            ra.Part("wall", (0, 0.46, 0.30), (2, 0.035, 0.6), ra.Finish((217, 223, 232))),
            ra.Part(
                "rail", (0, 0.428, 0.04), (2, 0.025, 0.08), ra.Finish((248, 244, 235)), bevel=0.003
            ),
        ),
    )
    props = [ra.Place("station", table)]
    for i, (name, x, y, yaw) in enumerate(
        (
            ("bottle", -0.37, 0.22, 0),
            ("jar", -0.27, 0.25, -0.4),
            ("book", 0.29, 0.24, 0.14),
            ("vase", 0.445, 0.25, 0),
            ("carton", -0.039, -0.16, 0),
            ("carton", 0.039, -0.16, 0),
            ("can", 0.29, 0.24, 0),
            ("bottle", 0.17, 0.28, 0),
            ("jar", -0.46, 0.17, 0),
        )
    ):
        props.append(
            ra.Place(f"prop{i}", ra.load(name), (x, y, 0.027 if name == "can" else 0), yaw)
        )
    props.append(
        ra.Place("still", ra.item("cup", finish=ra.Finish((47, 124, 166))), (-0.235, -0.17, 0))
    )
    renderer = rg.Renderer(800, 448, shadow_size=1024)
    light = rg.Light((-0.45, -0.6, 1), (0, 0, 0.1), 1.15, 3.7)
    for i in range(60):
        t = np.clip((i - 5) / 48, 0, 1)
        x = -0.337 + 0.674 * t
        pan = -0.084 + 0.168 * i / 59
        camera = rg.Camera((pan, -1, 0.43), (pan, 0, 0.086), ortho_height=0.51)
        moving = ra.Place("moving", ra.item("cup", finish=ra.Finish((224, 67, 42))), (x, 0, 0))
        vis = ra.Visuals([*props, moving], light=light)
        image = renderer.render(vis.scene, camera)
        items = []
        for name in ("still", "moving"):
            mask = image.instance == vis.labels[name + ".body"]
            # Simulate a detector dropping heavily truncated proposals.
            if mask.sum() > 2700:
                items.append(rv.Instance("cup", 1.0, mask))
        if i % 3 == 1:
            items.reverse()
        yield rv.Keyframe(i, rv.Frame.capture(image.rgb), 0, 1), items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    camera = Stabilizer()
    font = ImageFont.load_default(size=18)
    frames = []
    missing = []
    recovered = []
    raw, stable = [], []
    for view, tracks in assign(views(), dynamic=True, max_gap=16, stabilizer=camera):
        frame = Image.new("RGB", (800, 542), "#11283b")
        frame.paste(Image.fromarray(view.frame.rgb))
        draw = ImageDraw.Draw(frame)
        if len(tracks) < 2:
            missing.append(view.index)
        for key, item, found in tracks:
            # Identify the two ground truth instances independently of detector order.
            j = int(view.frame.rgb[item.mask][:, 0].mean() > view.frame.rgb[item.mask][:, 2].mean())
            if found:
                recovered.append((key, view.index))
            if key != f"object_{j + 1:03d}":
                raise ValueError(f"Identity changed in frame {view.index} to {key}")
            x, y, r, b = item.box
            color = ("#66ddff", "#ffbe67")[j]
            if j == 0:
                center = np.array([(x + r) / 2, (y + b) / 2])
                raw.append(center)
                stable.append(camera.center(center))
            draw.rounded_rectangle((x - 3, y - 3, r + 3, b + 3), 6, outline=color, width=3)
            draw.rounded_rectangle((x - 3, y - 30, x + 50, y - 5), 5, fill=color)
            draw.text((x + 23, y - 18), f"ID {j + 1}", font=font, anchor="mm", fill="#092031")
        status = "Recovered" if recovered else "No detection" if len(tracks) < 2 else "Tracked"
        draw.text((25, 462), "Blue cup   /   Apparent motion", font=font, fill="#82def8")
        draw.text(
            (25, 496),
            f"Raw  {np.linalg.norm(raw[-1] - raw[0]):.1f} px      Stabilized  {np.linalg.norm(stable[-1] - stable[0]):.1f} px",
            font=font,
            fill="white",
        )
        draw.text((480, 462), "Red cup   /   ID 2", font=font, fill="#ffbe67")
        draw.text((480, 496), status, font=font, fill="white")
        frames.append(frame)
    print("Missing", missing, "recovered", recovered)
    print(
        "Camera segments",
        camera.segment + 1,
        "raw drift",
        np.linalg.norm(raw[-1] - raw[0]),
        "corrected",
        np.linalg.norm(stable[-1] - stable[0]),
    )
    assert missing and recovered == [("object_002", missing[-1] + 1)]
    assert not camera.segment and np.linalg.norm(stable[-1] - stable[0]) < 4
    frames[0].save(
        output / "preview.webp",
        save_all=True,
        append_images=frames[1:],
        duration=90,
        loop=0,
        quality=80,
    )


if __name__ == "__main__":
    main()

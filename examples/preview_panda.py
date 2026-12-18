"""Replay a recorded simulation at display resolution with measured lift and contact."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from roboscenario import panda_physics as pp
from roboscenario import vla

from robovision.panda_bench import ProductRig
from robovision.panda_data import load_panda


def font(size, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def preview(path, key, output, rollout=None):
    doc, payload = load_panda(path)
    row = doc["episodes"][key]
    source = "Scripted control" if not row["control"] else "Weak grasp control"
    if rollout:
        results = json.loads((rollout.parent.parent / "scores.json").read_bytes())
        index = int(rollout.parent.name.removeprefix("dataset-"))
        if results["evaluations"][index]["manifest_sha256"] != pp.digest(path / "manifest.json"):
            raise ValueError("This policy run belongs to a different recording")
        attempt = json.loads((rollout / "outcomes.json").read_bytes())[key]
        source = {"rgb_language": "RGB + language policy", "language": "Language policy"}[
            rollout.name
        ]
        trace = vla._archive(rollout, ".", key, attempt["sha256"])
    else:
        trace = vla._archive(path, "physics", key, row["sha256"])
    cases = pp.plan(doc["schedule"]["seed"], **doc["schedule"]["layouts"])
    case = next(c for c in cases if c["id"] == row["case"])
    env = payload.robot()
    scene, _ = payload.reset(env, case["layout"])
    result = payload.measure(trace, scene, row["goal"], env.floor)
    rig = ProductRig(env, scene["targets"], payload, 352)
    lift = 1000 * (trace["object"][:, 2] - trace["object"][0, 2])
    grip = trace["forces"][:, :2].min(1)
    blue, green, ink, muted = "#2d69cd", "#058063", "#172f46", "#50647b"
    base = Image.new("RGB", (780, 625), "#f2f6fb")
    draw = ImageDraw.Draw(base)
    draw.text((28, 19), row["instruction"], font=font(24, True), fill=ink)
    title = f"Panda simulation   /   {source}   /   {case['split']}   /   {key}"
    draw.text((28, 56), title, font=font(17), fill=muted)
    draw.text((28, 95), "Front", font=font(18, True), fill=ink)
    draw.text((400, 95), "Wrist", font=font(18, True), fill=ink)
    for y in (514, 559, 604):
        draw.line([(249, y), (751, y)], fill="#cad7e5")
    frames = []
    for t in range(0, len(lift), 2):
        obs = {k: trace[k][t] for k in ("q", "v", "object", "rotation")}
        rgb = rig.capture(obs)["rgb"]
        frame = base.copy()
        for i, x in enumerate((28, 400)):
            frame.paste(Image.fromarray(rgb[i]), (x, 124))
        draw = ImageDraw.Draw(frame)
        for name, series, unit, ys, color in (
            ("Lift", lift, "mm", 514, blue),
            ("Min. pad force", grip, "N", 559, green),
        ):
            value = round(float(series[t]), 1) or 0.0
            draw.text((28, ys - 20), f"{name}   {value:.1f} {unit}", font=font(16), fill=color)
            scale = 31 / max(1, series.max())
            points = [
                (249 + j * 502 / (len(lift) - 1), ys - max(0, value) * scale)
                for j, value in enumerate(series[: t + 1])
            ]
            if t:
                draw.line(points, fill=color, width=3)
            x, y = points[-1]
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
        draw.text((28, 582), f"{trace['time'][t]:.2f} s   /   25 Hz", font=font(16, True), fill=ink)
        draw.line([(249, 604), (x, 604)], fill=ink, width=3)
        if t == len(lift) - 1:
            text = "Success" if result["success"] else "Failure"
            if "target_error_m" in result:
                text += f"    /    Target error   {result['target_error_m'] * 1000:.1f} mm"
            draw.text((751, 578), text, anchor="ra", font=font(17, True), fill=ink)
        frames.append(frame)
    with output.open("xb") as f:
        frames[0].save(
            f,
            "WEBP",
            save_all=True,
            append_images=frames[1:],
            loop=0,
            quality=85,
            duration=[80] * (len(frames) - 1) + [1500],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("key")
    parser.add_argument(
        "--rollout", type=Path, help="An evaluated policy folder with outcomes.json"
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    preview(**vars(parser.parse_args()))

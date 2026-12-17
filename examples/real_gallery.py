"""Build an offline review of every YCB-V target and its original, unaligned scores."""

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import roboassets as ra
import robographics as rg
from evaluate_real import photo
from evaluate_surfaces import pose, target_camera
from PIL import Image, ImageDraw, ImageFont
from real_capture import camera_k
from real_metrics import overlap
from scipy import ndimage

import robovision as rv

BG = (238, 242, 244)
INK = "#102738"
TEAL = "#067263"
AMBER = "#ad481e"


def thumb(image, mask, margin=0.15, side=288):
    y, x = np.nonzero(mask)
    if not len(x):
        return Image.new("RGB", (side, side), BG)
    w = max(np.ptp(x) + 1, np.ptp(y) + 1)
    size = round(w * (1 + 2 * margin))
    left = round((x.min() + x.max() + 1 - size) * 0.5)
    top = round((y.min() + y.max() + 1 - size) * 0.5)
    result = Image.new("RGB", (size, size), BG)
    result.paste(image, (-left, -top))
    return result.resize((side, side), Image.Resampling.LANCZOS)


def outline(rgb, mask, color, iterations=2):
    edge = ndimage.binary_dilation(mask, iterations=iterations) & ~mask
    return Image.fromarray(np.where(edge[:, :, None], np.array(color, np.uint8), np.asarray(rgb)))


def compare(truth, visible):
    # Full field of view. White is agreement, orange excess and blue missing.
    image = np.full((*truth.shape, 3), [28, 43, 58], np.uint8)
    image[truth] = [80, 161, 249]
    image[visible] = [255, 138, 62]
    image[truth & visible] = [254, 254, 254]
    return Image.fromarray(image).resize((320, 240), Image.Resampling.LANCZOS)


def inspect(renderer, full_renderer, camera, item, node, source, target, k, truth, score):
    place = item.place(center=node.translation, yaw=node.yaw)
    bounds = place.bounds
    center = bounds.mean(axis=0)
    diameter = np.linalg.norm(np.ptp(bounds, axis=0))
    view = target_camera(camera, source, target, k)
    skin = item.skin()
    model = ra.Visuals([place], skins={place.name: skin} if skin else {})
    original = full_renderer.render(model.scene, view)
    visible = original.instance > 0
    if abs(overlap(visible, truth) - score) > 1e-3:
        raise ValueError("Re-rendered silhouette disagrees with held-out score")
    comparison = compare(truth, visible)

    # Use the reference direction only for a separate centered view of shape.
    r0, _ = pose(source)
    r1, t1 = pose(target)
    basis = camera.basis @ r0 @ r1.T
    direction = -basis @ t1 / np.linalg.norm(t1)
    lighting = rg.Light(
        tuple(direction + np.array([-0.15, 0, 0.45])), tuple(center), diameter * 1.5, 4.0
    )
    preview = ra.Visuals([place], light=lighting, skins={place.name: skin} if skin else {})
    side = rg.Camera(
        tuple(center + direction * diameter * 2),
        tuple(center),
        up=tuple(-basis[:, 1]),
        ortho_height=diameter * 1.05,
    )
    rendered = renderer.render(preview.scene, side)
    keep = rendered.instance > 0
    image = Image.fromarray(np.where(keep[:, :, None], rendered.rgb, np.array(BG, np.uint8)))
    return thumb(image, keep, 0.085), comparison


def encode(im):
    stream = BytesIO()
    im.save(stream, "WEBP", quality=87, method=4)
    return "data:image/webp;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def decode(url):
    return Image.open(BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGB")


def load(path, mode):
    doc = json.loads((Path(path) / "scores.json").read_bytes())
    return {r["scene"]: r for r in doc["rows"] if r["mode"] == mode}


def data(archive, runs):
    by_mode = [load(output, mode) for capture, output, mode, label in runs]
    if not by_mode[0] or any(rows.keys() != by_mode[0].keys() for rows in by_mode):
        raise ValueError("Choose runs with the same YCB-V scenes")
    renderer = rg.Renderer(448, 448, shadow_size=512)
    full = rg.Renderer(640, 480, shadow_size=512)
    for root in sorted(by_mode[0]):
        sid = Path(root).name
        camera, poses = [
            json.loads(archive.read(f"{root}/{key}.json")) for key in ("scene_camera", "scene_gt")
        ]
        key = by_mode[0][root]["source"]
        original = photo(archive, f"{root}/rgb/{int(key):06d}.png").convert("RGB")
        rows = []
        for t in by_mode[0][root]["targets"]:
            j = t["instance"]
            second = t.get("held_out")
            if second is None:
                raise ValueError("This gallery needs one held-out view per target")
            real = photo(archive, f"{root}/rgb/{int(second):06d}.png").convert("RGB")
            mask = np.asarray(photo(archive, f"{root}/mask_visib/{int(key):06d}_{j:06d}.png")) > 0
            truth = np.asarray(photo(archive, f"{root}/mask/{int(second):06d}_{j:06d}.png")) > 0
            row = {
                "scene": int(sid),
                "id": t["id"],
                "source": int(key),
                "other": int(second),
                "angle": round(t["angle_deg"], 1),
                "photo": encode(thumb(outline(original, mask, (35, 245, 194)), mask, 0.23)),
                "held": encode(thumb(real, truth, 0.23)),
                "results": [],
                "validation": [],
            }
            rows.append(row)
        for (capture, _output, mode, _label), report in zip(runs, by_mode, strict=True):
            r = report[root]
            if r["source"] != key or len(rows) != len(r["targets"]):
                raise ValueError("Source frames or target counts disagree")
            steps = r.get("physics_steps", 0)
            result = {"clean": r["clean"], "steps": steps} if steps else None
            for row in rows:
                row["validation"].append(result)
            if r.get("error"):
                for row in rows:
                    row["results"].append(None)
                continue
            directory = Path(capture) / sid / mode
            take = rv.Recording.load(directory / "recording")
            scene = take.scene()
            nodes = {n.name: n for n in scene.nodes}
            with ra.ObservationLibrary(directory / "library") as library:
                for row, t in zip(rows, r["targets"], strict=True):
                    j = t["instance"]
                    second = t["held_out"]
                    if int(second) != row["other"] or t["id"] != row["id"]:
                        raise ValueError("Different test view or object")
                    if "track" not in t:
                        row["results"].append(None)
                        continue
                    truth = (
                        np.asarray(photo(archive, f"{root}/mask/{int(second):06d}_{j:06d}.png")) > 0
                    )
                    item = library.get(take.id, t["track"])
                    shape, field = inspect(
                        renderer,
                        full,
                        scene.camera,
                        item,
                        nodes[item.track],
                        poses[key][j],
                        poses[second][j],
                        camera_k(camera[second], 1),
                        truth,
                        t["test_iou"],
                    )
                    row["results"].append({**t, "shape": encode(shape), "overlay": encode(field)})
        print(sid, len(rows), flush=True)
        yield from rows


def font(size, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def poster(rows, labels, targets):
    selection = [next(r for r in rows if (r["scene"], r["id"]) == key) for key in targets]
    side = 230
    pad = 24
    width = pad * 2 + (side + 12) * (2 + len(labels)) - 12
    height = 158 + len(selection) * (side + 63) + 83
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    def line(x, y, text, size=18, color=INK, bold=False):
        draw.text((x, y), text, font=font(size, bold), fill=color)

    def column(i):
        return pad + i * (side + 12)

    line(pad, 16, "RoboVision   /   From a real camera to a 3D asset", 34, bold=True)
    line(
        pad,
        69,
        "Each row compares the same YCB-Video object. Models are centered for inspection. Scores use the original placement.",
        20,
    )
    for i, name in enumerate(["Input photograph", "Unseen photograph", *labels]):
        line(column(i), 114, name, 19, bold=True)
    for n, row in enumerate(selection):
        y = 151 + n * (side + 63)
        for j, name in enumerate(("photo", "held")):
            canvas.paste(
                decode(row[name]).resize((side, side), Image.Resampling.LANCZOS), (column(j), y)
            )
        line(pad, y + side + 7, f"Scene {row['scene']}   ·   ID {row['id']:02d}", 17, bold=True)
        line(column(1), y + side + 7, f"{row['angle']:.1f}° view change", 17)
        for j, r in enumerate(row["results"]):
            x = column(j + 2)
            if r is None:
                draw.rectangle((x, y, x + side, y + side), fill=BG)
                line(x + 36, y + 98, "No matched asset", 16, AMBER, True)
                continue
            canvas.paste(decode(r["shape"]).resize((side, side), Image.Resampling.LANCZOS), (x, y))
            value = r["test_iou"]
            line(x, y + side + 7, f"IoU {value:.2f}", 17, TEAL if value >= 0.5 else AMBER, True)
            line(x + 99, y + side + 7, f"Size Δ {r['size_error']:.0%}", 17)
    line(
        pad,
        height - 78,
        "IoU measures silhouette overlap in the unseen view. Size Δ is absolute diameter error. Green outlines mark the target.",
        18,
    )
    line(
        pad,
        height - 45,
        "YCB-Video imagery and derived textures © 2017 Yu Xiang, MIT license. Examples selected to illustrate successes and failures.",
        16,
    )
    return canvas


def html(doc):
    here = Path(__file__).resolve().parent
    template = (here / "real_gallery.html").read_text(encoding="utf-8")
    data = {**doc, "license": (here.parent / "LICENSE-YCBV").read_text(encoding="utf-8")}
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("__GALLERY_JSON__", payload)


def pages(output, doc):
    index = output / "index.html"
    index.write_text(html(doc), encoding="utf-8")
    with ZipFile(output / "real-review.zip", "w", compression=ZIP_DEFLATED) as z:
        z.write(index, "index.html")
        z.write(Path(__file__).resolve().parents[1] / "LICENSE-YCBV", "LICENSE-YCBV")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--run",
        action="append",
        nargs=4,
        metavar=("CAPTURE", "SCORES", "MODE", "TITLE"),
        required=True,
    )
    parser.add_argument("--target", action="append", nargs=2, type=int)
    parser.add_argument("--methods", help="Describe custom inputs in the offline report")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.archive) as archive:
        rows = list(data(archive, args.run))
    labels = [r[-1] for r in args.run]
    doc = {"labels": labels, "rows": rows, "methods": args.methods}
    (args.output / "gallery.json").write_text(json.dumps(doc))
    pages(args.output, doc)
    selected = args.target or [(50, 15), (51, 3), (53, 13), (57, 18)]
    poster(rows, labels, [tuple(k) for k in selected]).save(
        args.output / "comparison.webp", quality=94, method=5
    )


if __name__ == "__main__":
    main()

"""Keyframe previews and optional synchronized RoboGraphics/RoboPhysics comparison."""

import json
from dataclasses import replace

import numpy as np
import roboassets as ra

from .registration import _cv
from .scene import Scene


def _overlay(views, tracks, accepted):
    cv = _cv()
    palette = [(57, 224, 186), (255, 181, 64), (99, 188, 255), (250, 105, 157), (169, 145, 255)]
    for i, view in enumerate(views):
        rgb = view.frame.rgb.copy()
        for n, track in enumerate(tracks):
            if i not in track.observations:
                continue
            item = track.observations[i]
            color = palette[n % len(palette)] if track.name in accepted else (179, 180, 181)
            edges, _ = cv.findContours(
                item.mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
            )
            cv.drawContours(rgb, edges, -1, color, 2)
            x, y, _, _ = item.box
            text = f"{track.name.split('_')[-1]} {track.label}"
            for c, thickness in [((12, 24, 35), 3), (color, 1)]:
                cv.putText(
                    rgb,
                    text,
                    (x, max(16, y - 3)),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    c,
                    thickness,
                    cv.LINE_AA,
                )
        yield rgb


def _comparison(scene, views, cameras):
    import robographics as rg

    width, height = scene.evidence["image_size"]
    bounds = np.vstack([p.bounds for p in scene.places])
    center = (bounds.min(axis=0) + bounds.max(axis=0)) * 0.5
    span = np.linalg.norm(np.ptp(bounds, axis=0))
    light = rg.Light(tuple(center + [-0.4, -0.65, 1]), tuple(center), max(0.8, 2 * span), 3.7)
    model = ra.Visuals(scene.places, skins=scene.skins(), light=light)
    raised = [replace(p, center=tuple(np.asarray(p.center) + [0, 0, 0.08])) for p in scene.places]
    world = ra.make_world(raised)
    blocks = ra.Visuals(raised, light=light)
    for visuals in (model, blocks):
        visuals.scene.add(
            rg.box((8, 8, 0.02)),
            rg.Material((206, 219, 229), 0.9),
            rg.pose((center[0], center[1], -0.01)),
            instance=999,
        )
    renderer = rg.Renderer(width, height, shadow_size=1024)
    world_from_first = np.asarray(cameras["world_from_first"])
    cv = _cv()
    elapsed = 0
    for i, view in enumerate(views):
        pose = world_from_first @ np.linalg.inv(cameras["camera_from_first"][i])
        eye = pose[:3, 3]
        camera = rg.Camera(
            tuple(eye),
            tuple(eye + pose[:3, 2]),
            up=tuple(-pose[:3, 1]),
            intrinsics=scene.camera.intrinsics,
        )
        mesh = renderer.rgb(model.scene, camera).copy()
        for j in range(4):
            target = round((i * 4 + j) * 80 / (len(views) * 4 - 1))
            if target > elapsed:
                world.step(steps=target - elapsed)
                elapsed = target
            blocks.update(world)
            proxy = renderer.rgb(blocks.scene, camera)
            image = np.hstack([view.frame.rgb, mesh, proxy])
            result = cv.copyMakeBorder(image, 52, 0, 0, 0, cv.BORDER_CONSTANT, value=(15, 31, 45))
            for panel, label in enumerate(
                ["Source keyframe", "Reconstructed mesh", f"Proxy drop   {world.time:.2f} s"]
            ):
                x = panel * width
                cv.rectangle(result, (x + 12, 16), (x + 16, 35), (73, 221, 183), -1)
                cv.putText(
                    result,
                    label,
                    (x + 30, 33),
                    cv.FONT_HERSHEY_SIMPLEX,
                    min(0.72, width / 400),
                    (245, 249, 253),
                    1,
                    cv.LINE_AA,
                )
            yield result


def movie(root, views, tracks, *, simulate=False):
    """Write an MP4 of selected observations. The drop is a separate synthetic experiment."""
    cv = _cv()
    scene = Scene.load(root)
    if simulate:
        cameras = json.loads((root / "cameras.json").read_text())
        frames = _comparison(scene, views, cameras)
    else:
        frames = _overlay(views, tracks, {n.name for n in scene.nodes})
    writer = None
    try:
        for rgb in frames:
            h, w = rgb.shape[:2]
            if writer is None:
                writer = cv.VideoWriter(
                    str(root / "preview.mp4"),
                    cv.VideoWriter_fourcc(*"mp4v"),
                    8 if simulate else 2,
                    (w + w % 2, h + h % 2),
                )
                if not writer.isOpened():
                    raise RuntimeError("MP4 encoding unavailable. Try --preview none")
            padded = cv.copyMakeBorder(rgb, 0, h % 2, 0, w % 2, cv.BORDER_REPLICATE)
            writer.write(cv.cvtColor(padded, cv.COLOR_RGB2BGR))
    finally:
        if writer is not None:
            writer.release()

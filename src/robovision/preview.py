"""Optional RoboGraphics preview of a saved scene."""

import numpy as np
import roboassets as ra
from PIL import Image


def render(scene, *, overview=False, proxies=False):
    import robographics as rg

    width, height = scene.evidence.get("image_size", (960, 640))
    if not (
        type(width) is int
        and type(height) is int
        and min(width, height) > 0
        and max(width, height) <= 8192
    ):
        raise ValueError("Invalid render dimensions")
    places = scene.places
    bounds = np.vstack([p.bounds for p in places])
    center = (bounds.max(axis=0) + bounds.min(axis=0)) / 2
    size = float(np.linalg.norm(np.ptp(bounds, axis=0)))
    camera = scene.camera.render_camera()
    if overview:
        camera = rg.Camera(
            tuple(center + size * np.array([0.66, -0.72, 0.65])),
            tuple(center),
            ortho_height=size * 1.05 * max(1, height / width),
        )
    lighting = rg.Light((-0.25, -0.6, 1), tuple(center), size * 1.2, 4.0)
    visuals = ra.Visuals(
        places, light=lighting, label_resolution=256, skins=None if proxies else scene.skins()
    )
    frame = rg.Renderer(width, height, shadow_size=1024).render(visuals.scene, camera)
    return Image.fromarray(
        np.where((frame.instance != 0)[:, :, None], frame.rgb, np.array([233, 239, 244], np.uint8))
    )

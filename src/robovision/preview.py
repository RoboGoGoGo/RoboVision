"""Camera-aligned scan comparisons and optional RoboGraphics overviews."""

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
    if scene.evidence.get("floor_rgb") and not overview:
        # The physics ground remains implicit. This visible finish is for comparison only.
        width_m = max(4.0, 2 * float(np.max(np.abs(bounds[:, 0]))) + 1)
        length = max(3.0, float(np.max(bounds[:, 1])) + 1)
        floor = ra.Part(
            "floor",
            (0, 0, -0.025),
            (width_m, length, 0.05),
            ra.Finish(tuple(scene.evidence["floor_rgb"])),
        )
        places = (
            *places,
            ra.Place("preview_floor", ra.Asset("floor", (floor,)), (0, length / 2, 0)),
        )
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


def _mesh(glb):
    from io import BytesIO

    import trimesh

    mesh = trimesh.load(BytesIO(glb), file_type="glb", force="mesh", process=False)
    # Restore the Z-up asset basis before applying the capture camera.
    mesh.apply_transform([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    return mesh


def _capture(mesh, fusion, view, source=None, *, crop=None, edge=384):
    """Frame a retained camera's projection and optional masked input in one crop."""
    from .appearance import project_base_color

    if type(view) is not int or view < 0:
        raise ValueError("Invalid preview camera index")
    try:
        pose = (
            np.asarray(fusion["camera_from_first"][view], float) @ fusion["first_camera_from_asset"]
        )
        k = np.asarray(fusion["intrinsics"][view], float)
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise ValueError("Invalid scan camera") from exc
    if (
        pose.shape != (4, 4)
        or k.shape != (4,)
        or not np.isfinite(pose).all()
        or not np.isfinite(k).all()
        or min(k[:2]) <= 0
    ):
        raise ValueError("Invalid scan camera")
    xyz = mesh.vertices @ pose[:3, :3].T + pose[:3, 3]
    if (xyz[:, 2] <= 1e-6).any():
        raise ValueError("Scan falls behind this camera. Use --overview")
    uv = xyz[:, :2] / xyz[:, 2:] * k[:2] + k[2:]
    lo, hi = uv.min(0) - 0.5, uv.max(0) + 0.5
    if source is not None:
        bounds = Image.fromarray(source.mask).getbbox()
        if bounds is None:
            raise ValueError("Empty preview mask")
        left, top, right, bottom = bounds
        lo = np.minimum(lo, [left - 0.5, top - 0.5])
        hi = np.maximum(hi, [right - 0.5, bottom - 0.5])
    scale = edge / (1.08 * max(hi - lo))
    center = (lo + hi) / 2
    calibrated = np.r_[k[:2] * scale, (k[2:] - center) * scale + (edge - 1) / 2]
    if crop is not None:
        calibrated = np.asarray(crop, float)
    rgb, mask = project_base_color(mesh, pose, calibrated, (edge, edge))
    if not mask.any():
        raise ValueError("No visible scan in this camera. Use --overview")
    model = Image.fromarray(np.dstack([rgb, mask.astype(np.uint8) * 255]))
    if source is None:
        return model, None, calibrated
    # Discard the background before resampling. Pillow transforms use pixel corners.
    origin = center + 0.5 - edge / (2 * scale)
    rgba = np.zeros((*source.mask.shape, 4), np.uint8)
    rgba[source.mask, :3] = source.rgb[source.mask]
    rgba[source.mask, 3] = 255
    photo = Image.fromarray(rgba).transform(
        (edge, edge),
        Image.Transform.AFFINE,
        (1 / scale, 0, origin[0], 0, 1 / scale, origin[1]),
        resample=Image.Resampling.BICUBIC,
    )
    return model, photo, calibrated


def save_pair(root, scan, glb):
    """Create explicitly requested Studio thumbnails from one registered input."""
    from hashlib import sha256

    fusion = scan.fusion or {}
    if not len(fusion.get("camera_from_first", ())):
        raise ValueError("Input previews require registered pinhole cameras")
    sweep = fusion.get("sweep", {})
    retained = sweep.get("retained", range(len(scan.views)))

    def quality(i):
        mask = scan.views[i].mask
        scores = sweep.get("agreement", ())
        agreement = scores[retained[i]] if len(scores) > retained[i] else 1
        clipped = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
        return np.sqrt(mask.mean()) * agreement * (0.35 if clipped else 1)

    idx = max(range(len(scan.views)), key=quality)
    model, photo, k = _capture(_mesh(glb), fusion, idx, scan.views[idx])
    source_id = int(retained[idx])
    info = {"view": idx, "input": source_id, "crop_intrinsics": k.tolist()}
    predicted = np.asarray(model.getchannel("A")) >= 128
    target = np.asarray(photo.getchannel("A")) >= 128
    info["input_iou"] = float((predicted & target).sum() / (predicted | target).sum())
    if "video_frames" in sweep:
        info["frame"] = sweep["video_frames"][source_id]
    for name, image in (("preview", model), ("source", photo)):
        path = root / (name + ".webp")
        image.save(path, quality=92)
        info[name + "_sha256"] = sha256(path.read_bytes()).hexdigest()
    return info


def render_scan(directory, *, overview=False, proxies=False):
    """Preview an existing scan without rerunning the camera or segmentation models."""
    from pathlib import Path

    from .scene import Node

    node = Node.from_scan(directory)
    report = node.evidence["scan"]
    fusion = report.get("fusion", {})
    if not (overview or proxies) and fusion.get("camera_from_first") and report.get("texture"):
        info = report.get("preview", {})
        if not isinstance(info, dict):
            raise ValueError("Invalid preview record")
        return _capture(
            _mesh(node.visual), fusion, info.get("view", 0), crop=info.get("crop_intrinsics")
        )[0]

    from dataclasses import replace

    import robographics as rg

    place = node.place
    size = float(np.linalg.norm(np.ptp(place.bounds, axis=0)))
    center = place.bounds.mean(0)
    skins = None
    if not proxies:
        model = ra.import_mesh(Path(directory) / "model.glb", name="scan")
        if not np.allclose(model.skin.bounds, place.asset.bounds, atol=1e-5):
            raise ValueError("Visual and physics bounds disagree")
        skins = {place.name: replace(model, asset=place.asset)}
    lighting = rg.Light((0.25, -0.9, 1), tuple(center), size * 1.3, 4.0)
    visuals = ra.Visuals([place], light=lighting, skins=skins)
    camera = rg.Camera(
        tuple(center + size * np.array([0.7, -1.2, 0.75])), tuple(center), ortho_height=size * 1.04
    )
    frame = rg.Renderer(512, 512, shadow_size=512).render(visuals.scene, camera)
    image = Image.fromarray(np.dstack([frame.rgb, (frame.instance > 0).astype(np.uint8) * 255]))
    return image.crop(image.getbbox())

"""Fit one stationary turned product to overlapping views of a moving camera."""

from dataclasses import dataclass, replace

import numpy as np
import roboassets as ra
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from .product_pose import _outer, _rings
from .registration import _cv
from .twin_geometry import Shape, Track, cylinder, tangent_planes, transform
from .twin_skin import measure


def _pose(asset, estimate, track):
    """Estimate one center, axis and scale from the support of the entire profile.

    Each outline tangent backprojects to a plane touching the solid. Only
    the rings on the convex hull can support such a plane. A later full
    rasterization also checks the concave neck and the shoulder.
    """
    planes = tangent_planes(track)
    normal = planes[:, :3]
    size = np.ptp(asset.bounds, axis=0)
    profile = _outer(_rings(asset)) / size[2] - [0, 0.5]
    height = estimate.size[2]
    up = estimate.world_from_asset[:3, 2]
    center = estimate.world_from_asset[:3, 3] + up * height / 2

    def residual(x):
        axis = x[3:6] / max(np.linalg.norm(x[3:6]), 1e-12)
        z = (normal @ axis)[:, None]
        xy = np.sqrt(np.maximum(1 - z**2, 0))
        extent = (xy * profile[:, 0] + z * profile[:, 1]).max(1)
        return normal @ x[:3] + planes[:, 3] + x[6] * extent

    # The cylinder alone has no preferred end. Try the cap at both ends
    # of the common axis, never independently per video frame.
    starts = [np.r_[center, sign * up, height] for sign in (1, -1)]
    fits = [
        least_squares(
            residual,
            x,
            loss="soft_l1",
            f_scale=0.007 * height,
            max_nfev=60,
            bounds=(np.r_[[-np.inf] * 6, 0.6 * height], np.r_[[np.inf] * 6, 1.4 * height]),
        )
        for x in starts
    ]
    solution = min(fits, key=lambda fit: fit.cost).x
    center, axis, height = solution[:3], solution[3:6], solution[6]
    axis /= np.linalg.norm(axis)
    rays = center - track.world_from_camera[:, :3, 3]
    rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
    parallax = np.rad2deg(np.arccos(np.clip((rays @ rays.T).min(), -1, 1)))
    if not 8 <= parallax <= 180:
        raise ValueError("Move farther around the product for a joint profile fit")
    # Heading about this axis is unobservable. Face the first side view.
    right = np.cross(rays, axis)
    lengths = np.linalg.norm(right, axis=1)
    i = 0 if lengths[0] > 0.05 else lengths.argmax()
    x = right[i] / lengths[i]
    rotation = np.column_stack([x, np.cross(axis, x), axis])
    scale = size[2] / height
    shape = Shape("round", size, transform(rotation, scale * (center - axis * height / 2)))
    return shape, float(scale), float(parallax)


def _correct(asset, shape, track):
    """Correct small position errors, retaining the original camera orientations."""
    transforms = track.world_from_camera.copy()
    pose = shape.world_from_asset
    planes = tangent_planes(track).reshape(len(transforms), -1, 4)
    normals = planes[:, :, :3]
    local = normals @ pose[:3, :3]
    rings = _outer(_rings(asset))
    radial = np.linalg.norm(local[:, :, :2], axis=2, keepdims=True)
    support = (radial * rings[:, 0] + local[:, :, 2:] * rings[:, 1]).max(2)
    residual = normals @ pose[:3, 3] + planes[:, :, 3] + support
    for matrix, a, b in zip(transforms, normals, residual, strict=True):
        # A zero-mean prior restrains motion along the optical axis when
        # there are few independent constraints on camera distance.
        fit = least_squares(
            lambda shift, a=a, b=b: np.r_[a @ shift - b, 0.5 * shift],
            np.zeros(3),
            loss="soft_l1",
            f_scale=0.008 * shape.size[2],
            max_nfev=30,
        )
        matrix[:3, 3] += fit.x
    return replace(track, world_from_camera=transforms)


def _sections(shape, track):
    """Sample masked diameters on a vertical plane through the estimated object axis."""
    cv = _cv()
    width, _, height = shape.size
    pose = shape.world_from_asset
    centers = np.linalg.inv(track.cameras @ pose)[:, :3, 3]
    z = np.linspace(0.025, 0.975, 96)
    lateral = np.linspace(-0.75, 0.75, 513) * width
    profiles, indices = [], []
    for c, f, matrix, index in zip(
        centers, track.frames, track.projection @ pose, track.indices, strict=True
    ):
        # In steep views the rim and base project over large parts of
        # the wall. Those views can check the fit but cannot define it.
        radius = np.linalg.norm(c[:2])
        if radius <= abs(c[2] - height / 2):
            continue
        right = np.cross(c, [0, 0, 1]) / radius
        middle = z[:, None] * height * matrix[:, 2] + matrix[:, 3]
        p = middle[:, None] + lateral[:, None] * (matrix[:, :3] @ right)
        if p[:, :, 2].min() <= 0:
            continue
        uv = (p[:, :, :2] / p[:, :, 2:]).astype(np.float32)
        rows = cv.remap(f.mask.astype(np.float32), uv, None, cv.INTER_LINEAR)
        diameters = rows.mean(1) * 1.5
        body = np.percentile(diameters, 90)
        if not 0.8 < body < 1.2 or np.min(diameters) < 0.3:
            continue
        profiles.append(diameters / body)
        indices.append(index)
    if len(profiles) < 2:
        return None
    median = np.median(profiles, axis=0)
    if np.percentile(abs(profiles - median), 90) > 0.075:
        return None
    return z, gaussian_filter1d(median, 1.35), indices


def _taper(asset, shape, track, colors):
    """Specialize a ribbed flask when several views show an uninterrupted tapered wall."""
    parts = {p.name: p for p in asset.parts if p.visible}
    grips = [k for k in parts if k.startswith("grip_")]
    # Newer flask designs model the base and the stopper rim separately.
    if set(parts) - {"foot", "rim"} != {"shell", "seal", "stopper", "top", *grips} or not grips:
        return None
    if "shell" not in colors or any(k not in colors for k in grips):
        return None
    contrast = [np.linalg.norm(np.subtract(colors[k], colors["shell"])) for k in grips]
    if np.median(contrast) > 30:
        return None
    sections = _sections(shape, track)
    if sections is None:
        return None
    z, widths, indices = sections
    cap = float(np.median(widths[(z >= 0.89) & (z <= 0.96)]))
    if not 0.48 <= cap <= 0.9:
        return None
    # Keep a level base, a monotonically narrowing shoulder, a short
    # neck and a flat pad contact on the stopper. Sample the shoulder
    # more densely than the straight portion of the shell.
    levels = np.array([0.075, 0.22, 0.36, 0.5, 0.6, 0.67, 0.72, 0.76, 0.8, 0.83])
    radii = np.interp(levels, z, widths)
    radii /= max(radii[:4])
    radii[:2] = 1
    radii = np.minimum.accumulate(radii)
    radii[-1] = min(0.94 * cap, radii[-1])
    radius, _, height = asset.bounds[1]

    def turn(name, points):
        profile = [(r * radius, h * height) for r, h in points]
        return ra.Part.revolved(name, profile, parts[name].finish, parts[name].link)

    base = [(0, 0), (0.8, 0), (0.9, 0.009), (0.964, 0.025), (0.992, 0.05)]
    wall = [*base, *zip(radii, levels, strict=True), (0.9 * cap, 0.86), (0, 0.86)]
    seal = [(0, 0.83), (0.94 * cap, 0.83), (0.94 * cap, 0.85), (0, 0.85)]
    stopper = [
        (0, 0.85),
        (0.95 * cap, 0.85),
        (cap, 0.855),
        (cap, 0.972),
        (0.99 * cap, 0.983),
        (0.955 * cap, 0.991),
        (0.86 * cap, 0.997),
        (0.77 * cap, 1),
        (0, 1),
    ]
    visible = [turn("shell", wall), turn("seal", seal), turn("stopper", stopper)]
    model = replace(asset, parts=tuple(p for p in asset.parts if not p.visible) + tuple(visible))
    detail = {
        "method": "tapered_flask",
        "side_views": indices,
        "median_grip_contrast": float(np.median(contrast)),
        "stopper_diameter_m": float(2 * cap * radius),
        "removed_parts": [k for k in parts if k not in {"shell", "seal", "stopper"}],
    }
    return model, detail


@dataclass(frozen=True)
class Orbit:
    track: Track
    initial: Shape

    @classmethod
    def register(cls, frames, indices, label, *, model_dir, device, calibrated):
        from .pose import CameraMotion

        if len(frames) < 3 or any(f.rgb.shape != frames[0].rgb.shape for f in frames):
            raise ValueError("An orbit needs at least three equally sized views")
        model = CameraMotion(device=device, model_dir=model_dir)
        views, alignment = model([f.rgb for f in frames])
        if not calibrated:
            frames = tuple(
                replace(f, intrinsics=v.intrinsics) for f, v in zip(frames, views, strict=True)
            )
        poses = np.linalg.inv(np.stack(alignment.poses))
        track = Track("", "product", label or "product", frames, indices, poses, "arbitrary")
        return cls(track, cylinder(track))

    def fit(self, asset, origin, *, adapt):
        shape, scale, parallax = _pose(asset, self.initial, self.track)
        world = self.track.world_from_camera.copy()
        world[:, :3, 3] *= scale
        prior = replace(self.track, world_from_camera=world, scale_source=origin)
        track = _correct(asset, shape, prior)
        report = {"parallax_deg": parallax, **self.adjustments(shape, track)}
        metrics = measure(asset, shape.world_from_asset, track)
        if adapt and metrics["mask_iou"] >= 0.89 and min(metrics["per_view_iou"]) >= 0.80:
            proposed = _taper(asset, shape, track, metrics["observed_srgb"])
            if proposed:
                model, detail = proposed
                adjusted = _correct(model, shape, track)
                fitted = measure(model, shape.world_from_asset, adjusted)
                if (
                    fitted["mask_iou"] >= metrics["mask_iou"] + 0.01
                    and min(fitted["per_view_iou"]) >= 0.86
                ):
                    try:
                        changes = self.adjustments(shape, adjusted)
                    except ValueError:
                        # Keep the original if an adapted profile can only
                        # explain the masks by distorting the camera path.
                        pass
                    else:
                        report.update(
                            changes, profile_fit={**detail, "original_iou": metrics["mask_iou"]}
                        )
                        asset, track, metrics = model, adjusted, fitted
        return asset, shape, track, {**metrics, "orbit": report}

    def adjustments(self, shape, track):
        # The camera prediction has an arbitrary origin and unit. Remove
        # exactly one translation and one positive scale over the clip
        # before bounding the residual motion of each individual camera.
        original = self.track.world_from_camera[:, :3, 3]
        after = track.world_from_camera[:, :3, 3]
        a = original - original.mean(0)
        b = after - after.mean(0)
        scale = (a * b).sum() / max(np.square(a).sum(), 1e-12)
        if not 0 < scale < np.inf:
            raise ValueError("Inconsistent camera motion")
        before = a * scale + after.mean(0)
        shifts = np.linalg.norm(after - before, axis=1)
        center = shape.world_from_asset[:3] @ [0, 0, shape.size[2] / 2, 1]
        change = shifts / np.maximum(np.linalg.norm(before - center, axis=1), 1e-12)
        if not change.max() <= 0.12:
            raise ValueError("Camera motion disagrees with the stationary product")
        return {
            "meters_per_camera_unit": float(scale),
            "camera_corrections_m": shifts.tolist(),
            "max_range_fraction": float(change.max()),
        }

"""Rigid package geometry with one rectified source image per observed face."""

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import least_squares

from .camera import estimate_intrinsics
from .image import _read
from .materials import bulk_density, record_priors
from .part_preview import _box
from .reconstruction import Scan, SurfaceError, View, _proxy
from .registration import Frame, _cv

_NAMES = ("-x", "+x", "-y", "+y", "-z", "+z")
_CORNERS = np.indices((2, 2, 2)).reshape(3, -1).T - 0.5


def _rotation(azimuth, elevation, roll):
    """Asset XYZ to camera right, down, forward for a nearly level photograph."""
    a, e, r = np.deg2rad([azimuth, elevation, roll])
    ca, ce, cr = np.cos([a, e, r])
    sa, se, sr = np.sin([a, e, r])
    return np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array(
        [[ca, sa, 0], [sa * se, -ca * se, -ce], [-sa * ce, ca * ce, -se]]
    )


def _project(xyz, k):
    return xyz[:, :2] / np.maximum(xyz[:, 2:], 1e-6) * k[:2] + k[2:]


def _image_edges(rgb, poly):
    """Look for color steps normal to each fitted edge, ignoring corners and distant clutter."""
    cv = _cv()
    delta = np.roll(poly, -1, axis=0) - poly
    length = np.linalg.norm(delta, axis=1)
    normal = delta[:, ::-1] * [1, -1] / length[:, None]
    radius = min(14, max(4, int(length.max() * 0.045)))
    lines = poly[:, None] + delta[:, None] * np.linspace(0.06, 0.94, 64)[None, :, None]
    offsets = np.arange(-radius - 1, radius + 2)
    grid = lines.reshape(-1, 1, 2) + np.repeat(normal, 64, axis=0)[:, None] * offsets[None, :, None]
    pixels = cv.remap(
        rgb, grid.astype(np.float32), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    ).astype(float)
    gradient = np.linalg.norm(pixels[:, 2:] - pixels[:, :-2], axis=2)
    score = gradient / (1 + (offsets[1:-1] / radius) ** 2)
    peaks = score.argmax(1)
    keep = score.max(1) > 48
    return grid[np.arange(len(grid)), peaks + 1][keep]


def _canonical(rot, dims, size):
    # A quarter turn and an XY swap project identically. Give the shorter
    # horizontal edge to X when the caller did not prescribe the asset axes.
    if size is None and dims[0] > dims[1]:
        sign = 1 if rot[0, 1] >= 0 else -1
        rot = rot[:, [1, 0, 2]] * [sign, -sign, 1]
        dims = dims[[1, 0, 2]]
    return rot, dims


def _fit(frame, longest, size):
    mask, k = frame.mask, np.asarray(frame.intrinsics)
    cv = _cv()
    contours, _ = cv.findContours(mask.astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    edge = max(contours, key=cv.contourArea)[:, 0]
    lo, hi = edge.min(0), edge.max(0)
    if (lo <= 0).any() or (hi >= np.array(mask.shape[::-1]) - 1).any() or min(hi - lo) < 24:
        raise ValueError("Include the whole box with a margin and at least 24 pixels per side")
    # Support distances in many directions constrain the entire silhouette.
    # Work at unit axial range to eliminate monocular scale ambiguity.
    angles = np.linspace(0, 2 * np.pi, 144, endpoint=False)
    directions = np.array([np.cos(angles), np.sin(angles)])
    center = (lo + hi) / 2
    hull = cv.convexHull(edge)[:, 0]
    target = ((hull - center) @ directions).max(0)
    span = (hi - lo) / k[:2]

    def unpack(x):
        rot = _rotation(*x[:3])
        dims = x[5:] if size is None else size * x[5]
        translation = np.r_[(center + x[3:5] - k[2:]) / k[:2], 1]
        return rot, dims, translation

    def residual(x):
        rot, dims, t = unpack(x)
        uv = _project((_CORNERS * dims) @ rot.T + t, k)
        return ((uv - center) @ directions).max(0) - target

    extent = max(hi - lo)
    lower = [-90, 0, -15, -extent, -extent]
    upper = [90, 85, 15, extent, extent]
    if size is None:
        guess = [span[0] * 0.8, min(span) * 0.6, span[1] * 0.65]
        lower += [0.001] * 3
        upper += [1.5] * 3
    else:
        guess = [max(span) / max(size)]
        lower += [0.001 / max(size)]
        upper += [1.5 / max(size)]
    if max(span) > 1.45 or min(guess) < lower[-1]:
        raise ValueError("Check calibration or move the camera farther from the box")
    solutions = []
    for az in (-65, -25, 25, 65):
        for el in (20, 55):
            result = least_squares(
                residual, [az, el, 0, 0, 0, *guess], bounds=(lower, upper), max_nfev=80
            )
            solutions.append(result)
    best = min(solutions, key=lambda x: x.cost)

    # Refine against actual boundary pixels. Support values alone overweight
    # isolated extremes and the rounded corners of segmentation masks.
    def polygon(x):
        rot, dims, t = unpack(x)
        uv = _project((_CORNERS * dims) @ rot.T + t, k)
        poly = uv[cv.convexHull(uv.astype(np.float32), returnPoints=False).ravel()]
        return poly

    def boundary(x, points=edge, offset=0.5):
        poly = polygon(x)
        delta = np.roll(poly, -1, axis=0) - poly
        normals = (
            delta[:, ::-1]
            * [1, -1]
            / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-8)
        )
        return (points @ normals.T - (poly * normals).sum(1)).max(1) + offset

    best = least_squares(boundary, best.x, bounds=(lower, upper), loss="soft_l1", f_scale=1.5)
    # An accurate cutout already gives subpixel edge locations. For coarse
    # masks, snap to nearby image gradients while retaining a mask constraint.
    iterations = 0
    for _ in range(2 if np.mean(best.fun**2) >= 0.5 else 0):
        points = _image_edges(frame.rgb, polygon(best.x))
        if len(points) < 180:
            break

        def objective(x, points=points):
            return np.r_[boundary(x, points, 0), 0.25 * boundary(x)[:: max(1, len(edge) // 300)]]

        iterations += 1
        best = least_squares(objective, best.x, bounds=(lower, upper), loss="soft_l1", f_scale=1)
    rot, dims, t = unpack(best.x)
    rot, dims = _canonical(rot, dims, size)
    scale = longest / dims.max() if size is None else size[2] / dims[2]
    xyz = (_CORNERS * dims) @ rot.T + t
    if xyz[:, 2].min() <= 0:
        raise SurfaceError("Invalid box pose. Check the camera calibration")
    uv = _project(xyz, k)
    silhouette = np.zeros_like(mask, np.uint8)
    cv.fillConvexPoly(silhouette, cv.convexHull(np.rint(uv).astype(np.int32)), 1)
    iou = float((mask & silhouette).sum() / (mask | silhouette).sum())
    error = float(np.sqrt(np.mean(boundary(best.x) ** 2)))
    if iou < 0.91 or error > max(2, extent * 0.016):
        raise SurfaceError("Poor box fit. Check the measurements and use a tight, unoccluded mask")
    return (
        rot,
        dims * scale,
        t * scale,
        {"mask_iou": iou, "boundary_rmse_px": error, "edge_refinements": iterations},
    )


def _faces(size, pose, k, *, min_cosine=0.25):
    """Project only outward-facing quads. Reject grazing faces for texturing."""
    cv = _cv()
    eye = -pose[:3, 3] @ pose[:3, :3]
    for vertices, normals, i in _box(size):
        quad = vertices[[0, 1, 2, 4]] + [0, 0, size[2] / 2]
        direction = eye - quad.mean(0)
        if direction @ normals[0] < min_cosine * np.linalg.norm(direction):
            continue
        uv = _project(quad @ pose[:3, :3].T + pose[:3, 3], k).astype(np.float32)
        area = cv.contourArea(uv)
        span = np.linalg.norm(uv - np.roll(uv, 1, axis=0), axis=1).max()
        if area >= 6 * span:
            yield i, uv, area


def _region(view, quad):
    cv = _cv()
    lo = np.maximum(np.floor(quad.min(0)).astype(int), 0)
    hi = np.minimum(np.ceil(quad.max(0)).astype(int) + 1, view.mask.shape[::-1])
    crop = np.s_[lo[1] : hi[1], lo[0] : hi[0]]
    face = np.zeros_like(view.mask[crop], np.uint8)
    local = (quad - lo).astype(np.float32)
    cv.fillConvexPoly(face, np.rint(local).astype(np.int32), 1)
    return crop, local, face


def _sources(scan):
    """Choose a single sharp, well-covered observation of each face. Never blur across views."""
    cv = _cv()
    first = np.asarray(scan.fusion["first_camera_from_asset"])
    selected = {}
    for index, (view, p, k) in enumerate(
        zip(scan.views, scan.fusion["camera_from_first"], scan.fusion["intrinsics"], strict=True)
    ):
        for i, quad, area in _faces(scan.size, p @ first, np.asarray(k)):
            if (quad.min(0) < -1).any() or (quad.max(0) > view.mask.shape[::-1]).any():
                continue
            crop, _, face = _region(view, quad)
            inside = ndimage.binary_erosion(face)
            valid = inside & view.mask[crop]
            coverage = float(valid.sum() / max(1, inside.sum()))
            if coverage < 0.82 or valid.sum() < 16:
                continue
            gray = cv.cvtColor(view.rgb[crop], cv.COLOR_RGB2GRAY)
            focus = float(cv.Laplacian(gray, cv.CV_32F)[valid].std())
            # Favor resolution over noise or high-contrast text. The capped
            # focus gain only breaks ties between similarly sized projections.
            score = area * coverage**3 * (1 + min(1, focus / 50))
            if i not in selected or score > selected[i][0]:
                selected[i] = score, index, quad, coverage
    if not selected:
        raise SurfaceError("No box face has enough unoccluded pixels")
    return selected


def _tile(view, quad, edge):
    """Rectify a single plane. Extend only pixels from that face into its border."""
    cv = _cv()
    crop, local, face = _region(view, quad)
    valid = ndimage.binary_erosion(view.mask[crop] & face)
    if not valid.any():
        raise SurfaceError("Insufficient pixels on a visible box face")
    nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    source = view.rgb[crop][tuple(nearest)]
    target = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]) * edge - 0.5
    transform = cv.getPerspectiveTransform(local, target)
    return cv.warpPerspective(
        source, transform, (edge, edge), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE
    )


class _BoxScan(Scan):
    def _bake(self, texture, compact, stats):
        import trimesh

        faces = _sources(self)
        # Leave an unused tile for the solid color of any hidden faces.
        cols = 2 if len(faces) <= 3 else 3
        longest = max(
            np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1).max() for _, _, q, _ in faces.values()
        )
        edge = min(4096 // cols, max(32, int(np.ceil(1.5 * longest)) + 8))
        finish = self.asset.parts[0].finish
        atlas = np.full((edge * 2, edge * cols, 3), finish.rgb, np.uint8)
        coords = np.full((6, 4, 2), [1 - 0.5 / cols, 0.75])
        area = 0
        sources = {}
        for index, (i, (_, camera, quad, coverage)) in enumerate(sorted(faces.items())):
            x, y = index % cols * edge, index // cols * edge
            patch = _tile(self.views[camera], quad, edge - 8)
            atlas[y : y + edge, x : x + edge] = np.pad(patch, ((4, 4), (4, 4), (0, 0)), mode="edge")
            coords[i] = (
                [x + 4, y + 4] + np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * (edge - 8)
            ) / atlas.shape[1::-1]
            area += self.volume / self.size[i // 2]
            sources[_NAMES[i]] = {"view": camera, "mask_coverage": coverage}
        coords[:, :, 1] = 1 - coords[:, :, 1]
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(atlas),
            roughnessFactor=finish.roughness,
            metallicFactor=finish.metal,
            baseColorFactor=[255] * 4,
        )
        visual = trimesh.visual.TextureVisuals(uv=coords.reshape(-1, 2), material=material)
        # Four separate vertices per face keep normals and UVs discontinuous at edges.
        quads = list(_box(self.size))
        mesh = trimesh.Trimesh(
            vertices=np.vstack([v[[0, 1, 2, 4]] for v, _, _ in quads]) + [0, 0, self.size[2] / 2],
            faces=(np.arange(6)[:, None] * 4 + [0, 1, 2, 2, 3, 0]).reshape(-1, 3),
            vertex_normals=np.vstack([n[:4] for _, n, _ in quads]),
            visual=visual,
            process=False,
        )
        stats.update(
            method="rectified_faces",
            atlas_pixels=atlas.shape[0] * atlas.shape[1],
            observed_faces=list(sources),
            face_sources=sources,
            unseen="solid foreground median",
        )
        return mesh, min(1.0, float(area / self.mesh.area))


def fit_box(
    image,
    *,
    longest=None,
    size=None,
    mask=None,
    intrinsics=None,
    mass=None,
    friction=None,
    finish="paperboard",
    label="box",
):
    """Fit a closed box from above. Supply the longest edge or XYZ dimensions in metres."""
    size = _measurements(longest, size, mass, friction, label)
    photo = _read(image)
    method = "supplied"
    if intrinsics is None:
        intrinsics, method = estimate_intrinsics(photo)
    source = View.capture(photo, "front", mask=mask)
    frame = Frame(source.rgb, intrinsics, source.mask)
    k = np.array(frame.intrinsics)
    rot, dims, center, report = _fit(frame, longest, size)
    pose = np.eye(4)
    pose[:3, :3] = rot
    pose[:3, 3] = center - rot[:, 2] * dims[2] / 2
    # A resolved narrow face can constrain the dimensions even when it is
    # too oblique to provide a legible texture. Keep the texture gate stricter.
    faces = list(_faces(dims, pose, k, min_cosine=0.18))
    if not faces:
        raise SurfaceError("No resolved box face")
    if size is None and (
        len(faces) < 3
        or faces[-1][0] != 5
        or min(area for _, _, area in faces) < 0.03 * source.mask.sum()
    ):
        raise SurfaceError("Show three clear faces from above or supply all three dimensions")
    fusion = {
        "scale_source": "supplied_longest_edge" if size is None else "supplied_dimensions",
        "intrinsics_source": method,
        "box": report,
    }
    return _scan((frame,), np.eye(4)[None], pose, dims, fusion, finish, mass, friction, label)


def _measurements(longest, size, mass, friction, label, *, metric=False):
    if not isinstance(label, str) or not label.strip() or not label.isprintable():
        raise ValueError("Supply a printable box label")
    if (
        longest is not None
        and size is not None
        or (not metric and longest is None and size is None)
    ):
        raise ValueError("Supply either the longest edge or the full box size in metres")
    if size is not None:
        size = np.asarray(size, float)
        if size.shape != (3,) or not np.isfinite(size).all() or min(size) <= 0:
            raise ValueError("Use three positive finite box dimensions")
    elif longest is not None and not 0 < longest < np.inf:
        raise ValueError("Supply a positive finite edge length")
    if (mass is not None and not 0 < mass < np.inf) or (
        friction is not None and not 0 <= friction < np.inf
    ):
        raise ValueError("Use positive mass and nonnegative friction")
    return size


def _scan(frames, poses, first, dims, fusion, finish, mass, friction, label):
    import trimesh

    origin = dims * [0.5, 0.5, 0]
    views = []
    for frame, p in zip(frames, poses, strict=True):
        pose = p @ first
        rot = pose[:3, :3]
        projection = frame.k @ np.column_stack((rot, pose[:3, 3] - rot @ origin))
        views.append(View(frame.rgb, frame.mask, projection, frame.depth))
    views = tuple(views)
    volume = float(dims.prod())
    asset = _proxy(
        dims,
        volume,
        [(np.zeros(3), np.ones(3))],
        views,
        finish,
        mass,
        bulk_density(finish, "box"),
        friction,
    )
    mesh = trimesh.creation.box(extents=dims)
    mesh.apply_translation([0, 0, dims[2] / 2])
    fusion.update(
        intrinsics=[list(f.intrinsics) for f in frames],
        first_camera_from_asset=first.tolist(),
        camera_from_first=poses.tolist(),
    )
    scan = _BoxScan(mesh, asset, origin, dims, volume, views, finish, fusion)
    record_priors(
        scan,
        {"finish": finish, "method": "preset"},
        label=label.strip(),
        mass=mass,
        density=None,
        friction=friction,
    )
    return scan

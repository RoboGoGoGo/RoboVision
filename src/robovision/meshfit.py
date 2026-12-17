"""Single-view rigid surface fitting for objects without a recognized template."""

from dataclasses import replace
from importlib.util import find_spec

import numpy as np
from scipy.spatial import cKDTree

from .reconstruction import SurfaceError, View, reconstruct


def check_mesh(resolution):
    if type(resolution) is not int or not 16 <= resolution <= 160:
        raise ValueError("Use mesh resolution 16 to 160")
    if find_spec("trimesh") is None or find_spec("skimage") is None:
        raise ImportError("Install robovision[mesh] for --mesh")


def _projection(camera, rotation, origin):
    """Map a point in the local carving volume to [u*z, v*z, z]."""
    fx, fy, cx, cy = camera.intrinsics
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    extrinsic = camera.basis.T @ np.column_stack((rotation, origin - [0, 0, camera.height_m]))
    return k @ extrinsic


def _recover(node, mask, rgb, depth, camera, resolution, material_estimator=None):
    place = node.place
    rotation = place.root[:3, :3]
    size = np.ptp(place.asset.bounds, axis=0)
    valid = mask & np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(valid)
    pixel = np.median(depth[valid]) / min(camera.intrinsics[:2])
    if min(np.ptp(u), np.ptp(v)) < 5 or len(u) < 96:
        raise SurfaceError("Too few resolved object pixels")
    # The box was trimmed at its percentiles. Reserve some room for silhouette tips.
    margin = np.minimum(size * 0.10, size * 0.025 + 2 * pixel)
    size += margin * [2, 2, 1]
    origin = np.asarray(node.translation) - rotation @ [size[0] / 2, size[1] / 2, 0]
    projection = _projection(camera, rotation, origin)
    if np.minimum(projection[2, :3] * size, 0).sum() + projection[2, 3] <= 0:
        raise SurfaceError("Volume crosses the camera plane")
    view = View(rgb, mask, projection, depth)
    voxel = size.max() / resolution
    from .materials import bulk_density, record_priors

    decision = material_estimator([view]) if material_estimator is not None else None
    finish = decision["finish"] if decision else "matte"
    scan = reconstruct(
        [view],
        size=size,
        resolution=resolution,
        density=bulk_density(finish, node.label) if decision else 300,
        finish=finish,
        depth_tolerance=min(2 * pixel, voxel),
    )
    if decision:
        scan.fusion = {}
        record_priors(scan, decision, label=node.label, mass=None, density=None, friction=None)
    bottom = origin + rotation @ scan.origin
    # Check alignment before snapping the bottom to a support. A small isolated
    # component can be watertight while accounting for very little of the input.
    stride = max(1, len(u) // 2048)
    u, v = u[::stride], v[::stride]
    observed = camera.unproject(u, v, depth[v, u])
    distances, _ = cKDTree(scan.mesh.vertices).query((observed - bottom) @ rotation)
    fraction = float(np.mean(distances <= max(3 * voxel, 4 * pixel)))
    if fraction < 0.55:
        raise SurfaceError("Insufficient surface agreement with measured points")
    if node.evidence.get("support"):
        bottom[2] = node.translation[2]
    result = scan.node(node.name, bottom, yaw=node.yaw, label=node.label)
    evidence = {
        **node.evidence,
        **result.evidence,
        "geometry": "single_view_mesh",
        "surface_inlier_fraction": fraction,
        "voxel_m": float(voxel),
        "warnings": [*node.evidence["warnings"], "assumed_hidden_surface"],
    }
    return replace(result, role=node.role, evidence=evidence)


def fit_surface(node, mask, rgb, depth, camera, resolution, material_estimator=None):
    """Retain the original box with a recorded reason when reconstruction is inconclusive."""
    try:
        return _recover(
            node, np.asarray(mask, bool), rgb, depth, camera, resolution, material_estimator
        )
    except SurfaceError as error:
        return replace(
            node,
            evidence={
                **node.evidence,
                "mesh_fallback": str(error),
                "warnings": [*node.evidence["warnings"], "mesh_fallback"],
            },
        )

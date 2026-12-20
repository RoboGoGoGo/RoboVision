"""Short, translation-only object forecasts for a single approach, grasp or push."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from .face_capture import check_projection


def _positions(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected a finite trajectory of XYZ positions")
    return points


def _history(start, commands, size):
    start = _positions([start])
    padded = np.vstack((np.repeat(start, size - 1, axis=0), _positions(commands)))
    return np.lib.stride_tricks.sliding_window_view(padded, size, axis=0)[:, :, ::-1]


@dataclass(frozen=True)
class ToolMotion:
    """Causal unit-gain impulse response from TCP position commands to observed TCP."""

    weights: tuple

    def __post_init__(self):
        w = np.asarray(self.weights, float)
        if w.ndim != 1 or (w < 0).any() or not np.isclose(w.sum(), 1):
            raise ValueError("Expected nonnegative lag weights summing to one")

    @classmethod
    def fit(cls, demonstrations, size=6):
        """Fit delay and smoothing using control targets and robot proprioception alone."""
        if type(size) is not int or size < 1:
            raise ValueError("Use a positive history length")
        xs, ys = [], []
        for commands, tcp in demonstrations:
            tcp = _positions(tcp)
            if len(tcp) != len(commands) + 1:
                raise ValueError("Expected one more observation than command")
            x = _history(tcp[0], commands, size)
            xs.append((x - tcp[0, :, None]).reshape(-1, size))
            ys.append((tcp[1:] - tcp[0]).ravel())
        if not xs:
            raise ValueError("No training trajectories")
        weights, _ = nnls(np.vstack(xs), np.concatenate(ys))
        if weights.sum() <= 0:
            raise ValueError("No measurable tool response")
        return cls(tuple((weights / weights.sum()).tolist()))

    def predict(self, start, commands):
        return np.vstack((start, _history(start, commands, len(self.weights)) @ self.weights))


def carry(tool, forces, *, hz=25, threshold=0.5):
    """Assume attachment at first firm close. Release into free fall onto the initial plane."""
    tool = _positions(tool)
    forces = np.asarray(forces, dtype=float)
    if (
        forces.shape != (len(tool) - 1,)
        or not np.isfinite(forces).all()
        or not 0 < hz < np.inf
        or not 0 < threshold < np.inf
    ):
        raise ValueError("Use one force per command and positive rate and threshold")
    closed = np.flatnonzero(forces >= threshold)
    motion = np.zeros_like(tool)
    if not len(closed):
        return motion
    start = int(closed[0])
    opened = np.flatnonzero(forces[start:] < threshold)
    end = start + int(opened[0]) if len(opened) else len(forces)
    motion[start : end + 1] = tool[start : end + 1] - tool[start]
    motion[:, 2] = np.maximum(0, motion[:, 2])
    if end < len(forces):
        v = (motion[end] - motion[end - 1]) * hz
        z = motion[end, 2]
        impact = (v[2] + np.sqrt(v[2] ** 2 + 2 * 9.81 * z)) / 9.81
        dt = np.minimum(np.arange(1, len(tool) - end) / hz, impact)
        motion[end + 1 :] = motion[end] + dt[:, None] * v
        motion[end + 1 :, 2] = np.maximum(0, motion[end + 1 :, 2] - 4.905 * dt**2)
    return motion


def slide(tool, axis, clearance, travel):
    """Unilateral contact with a slider. The first clearance metres take up free travel."""
    tool = _positions(tool)
    axis = np.asarray(axis, dtype=float)
    if (
        axis.shape != (3,)
        or not np.isclose(np.linalg.norm(axis), 1)
        or not 0 <= clearance < np.inf
        or not 0 < travel < np.inf
    ):
        raise ValueError("Use a unit axis, nonnegative gap and positive stroke")
    penetration = (tool - tool[0]) @ axis - clearance
    return np.maximum.accumulate(np.clip(penetration, 0, travel))[:, None] * axis


def _ray(pixel, k, pose):
    uv = np.asarray(pixel, float)
    if uv.shape != (2,) or not np.isfinite(uv).all():
        raise ValueError("Use finite pixel coordinates")
    return pose[:3, :3] @ np.linalg.solve(k, np.r_[uv, 1.0])


def correct_grasp(
    motion, step, first_pixel, current_pixel, camera, pose, *, height, margin=2.0, aperture=None
):
    """Compare transport and failed contact at a checkpoint. Only revise future samples."""
    motion = _positions(motion)
    if (
        type(step) is not int
        or not 0 < step < len(motion) - 1
        or not np.isfinite(height)
        or not 0 <= margin < np.inf
    ):
        raise ValueError("Use an interior observation, finite support height and pixel margin")
    k, pose = check_projection(camera, pose)
    # Optional Panda finger evidence during an expected lift. At either
    # mechanical limit there is little reason to assume an opposing grasp.
    empty = False
    if aperture is not None:
        if not 0 <= aperture <= 0.081:
            raise ValueError("Expected a Panda finger gap in metres")
        empty = motion[step, 2] > 0.02 and (aperture < 0.005 or aperture > 0.078)
    if first_pixel is None or current_pixel is None:
        result = motion.copy()
        if empty:
            result[step + 1 :] = 0
            return result, "empty_gripper"
        return result, "unobserved"
    eye = pose[:3, 3]
    rays = np.array([_ray(p, k, pose) for p in (first_pixel, current_pixel)])
    if np.any(abs(rays[:, 2]) < 1e-8):
        raise ValueError("View ray parallel to support")
    distance = (height - eye[2]) / rays[:, 2]
    if (distance <= 0).any():
        raise ValueError("Support behind camera")
    initial, observed = eye + distance[:, None] * rays
    projected = k @ pose[:3, :3].T @ (initial + motion[step] - eye)
    if projected[2] <= 0:
        raise ValueError("Forecast behind camera")
    moving_error = np.linalg.norm(projected[:2] / projected[2] - current_pixel)
    stationary_error = np.linalg.norm(np.subtract(first_pixel, current_pixel))
    if not empty and stationary_error + margin >= moving_error:
        return motion.copy(), "retained"
    # Assume the object stayed on its starting support. Small image residuals
    # can come from partial occlusion by the fingers.
    result = motion.copy()
    result[step + 1 :] = observed - initial if stationary_error > margin else 0
    return result, "empty_gripper" if empty else "lost_grasp"

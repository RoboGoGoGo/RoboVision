"""Match a segmented panel to the travel of a known rigid template."""

import numpy as np


class Panel:
    def __init__(self, place, part_name, track):
        part = next((p for p in place.asset.parts if p.name == part_name), None)
        if part is None or len(part.size) != 3 or part.profile:
            raise ValueError("Select a rectangular model panel")
        joint = next((j for j in place.asset.joints if j.name == part.link), None)
        if joint is None:
            raise ValueError("Selected part has no moving joint")
        self.track = track
        self.joint = joint
        self.part = part
        self.values = np.linspace(0, joint.travel, 161)
        self.poses = np.array([place.root @ joint.transform(q) for q in self.values])

    def estimate(self, points, eye):
        if len(points) < 64:
            return None
        sample = points[np.linspace(0, len(points) - 1, min(384, len(points)), dtype=int)]
        # Test the visible broad face for each sampled joint position. Penalize
        # points outside its finite extent as well as distance from the plane.
        rotation = self.poses[:, :3, :3]
        origin = self.poses[:, :3, 3] + rotation @ self.part.center
        local = (sample[None, :, :] - origin[:, None, :]) @ rotation
        axis = int(np.argmin(self.part.half))
        view = np.einsum("ij,ij->i", eye - origin, rotation[:, :, axis])
        residual = np.maximum(np.abs(local) - self.part.half, 0)
        residual[:, :, axis] = local[:, :, axis] - np.sign(view[:, None]) * self.part.half[axis]
        errors = np.median(np.linalg.norm(residual, axis=2), axis=1)
        best = int(errors.argmin())
        # Reject poor support and ambiguous fits separated by >=10% travel.
        other = errors[np.abs(np.arange(len(errors)) - best) >= 16].min()
        if errors[best] > 0.015 or other - errors[best] < 0.002:
            return None
        return {
            "joint": self.joint.name,
            "unit": "rad" if self.joint.pivot is not None else "m",
            "q": float(self.values[best]),
            "source_track": self.track,
            "panel": self.part.name,
            "median_error_m": float(errors[best]),
        }


def bindings(links, places, nodes):
    result = {}
    for spec in links or ():
        model, _, track = spec.partition("=")
        owner, _, part = model.partition(".")
        if (
            owner not in places
            or track not in nodes
            or nodes[track]["type"] != "object"
            or not part
        ):
            raise ValueError("Expected --link object.part=track from this recording")
        if owner in result:
            raise ValueError("Fit one panel per fixture at a time")
        result[owner] = Panel(places[owner], part, track)
    return result

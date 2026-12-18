"""Place a saved, metric product in the RoboScenario Panda transfer workcell."""

from dataclasses import dataclass

import numpy as np

from .appearance import project_base_color
from .preview import _mesh
from .round_contact import AXIS_RADIUS
from .scene import Node


@dataclass(frozen=True)
class ClosureGrasp:
    """Top access to a fixed cap with room for the finger pads and the palm."""

    part: str
    height: float
    diameter: float
    force: float
    half_period: float

    @classmethod
    def plan(cls, asset, solid, proxy):
        radius, height = proxy.size
        cap = next(
            (p for p in asset.parts if p.visible and p.name in {"cap", "stopper", "lid"}), None
        )
        if (
            cap is None
            or len(cap.size) != 2
            or not np.allclose(cap.center[:2], 0)
            or any(inner != AXIS_RADIUS for _, _, inner in asset.radial.sections)
        ):
            raise ValueError("A top grasp requires a fixed closure on a profiled product")
        if not 0.115 < height <= 0.275 or radius > 0.075:
            raise ValueError("Profiled product exceeds the upright workcell clearance")
        bottom, top = cap.center[2] - cap.half[2], cap.center[2] + cap.half[2]
        if top - bottom < 0.014:
            raise ValueError("Fixed closure is too short for pad contact")
        pick = float(np.clip(height - 0.016, bottom + 0.007, top - 0.007))
        levels, widths, _ = np.asarray(asset.radial.sections).T
        band = np.r_[pick - 0.006, pick + 0.006, levels[abs(levels - pick) < 0.006]]
        pad = np.interp(band, levels, widths)
        upper = widths[levels > pick]
        if (
            height - pick > 0.032
            or np.max(np.abs(pad - cap.size[0])) > 0.001
            or upper.max() > pad.min() + 0.001
            or max(pad.max(), upper.max()) * 2 >= 0.076
        ):
            raise ValueError("No clear route to the cap inside the Panda's 80 mm opening")
        arm = pick - solid.center[2]
        if arm <= 0:
            raise ValueError("The closure must be above the center of mass")
        # The full payload swings below the grasp. Use the transverse
        # inertia per kg and the parallel-axis theorem for its period.
        half_period = np.pi * np.sqrt((max(solid.inertia) + arm**2) / (9.81 * arm))
        # RoboPhysics combines pad and object friction by geometric mean.
        mu = np.sqrt(0.8 * proxy.friction)
        if mu <= 0 or proxy.mass * 9.81 >= 2 * 20 * mu:
            raise ValueError("The requested mass exceeds the static friction budget")
        force = np.clip(proxy.mass * 9.81 / mu, 8, 19)
        return cls(cap.name, pick, float(2 * cap.size[0]), float(force), float(half_period))


@dataclass(frozen=True)
class Payload:
    node: Node
    mesh: object
    solid: object
    body_from_asset: np.ndarray
    size: np.ndarray
    mass: float
    friction: float
    closure: ClosureGrasp | None = None

    @classmethod
    def load(cls, path):
        """Orient a package for a top grasp, preserving metric scale and inertia."""
        from roboassets.solids import body_frame

        node = Node.from_scan(path)
        asset = node.place.asset
        proxies = [p for p in asset.parts if p.collision]
        if node.evidence["warnings"] or not asset.movable or len(proxies) != 1 or asset.compound:
            raise ValueError("Use a checksummed rigid box or sealed cylindrical product scan")
        proxy = proxies[0]
        pose, solid = body_frame(asset)
        closure = None
        if solid is None and len(proxy.size) == 3:
            # Long axis along the table, narrow axis between the fingers.
            axes = np.argsort(proxy.size, kind="stable")[[2, 0, 1]]
            size = np.asarray(proxy.size)[axes]
            rotation = np.eye(3)[axes]
            # Prefer photographed faces in the front and wrist views.
            observed = node.evidence["scan"].get("texture", {}).get("observed_faces", [])
            if "+" + "xyz"[axes[1]] in observed and "-" + "xyz"[axes[1]] not in observed:
                rotation[1] *= -1
            if "-" + "xyz"[axes[2]] in observed and "+" + "xyz"[axes[2]] not in observed:
                rotation[2] *= -1
            if np.linalg.det(rotation) < 0:
                rotation[0] *= -1
            pose[:3, :3] = rotation.T
        elif solid is not None and asset.radial and not asset.attachments:
            radius, height = proxy.size
            if len(asset.radial.sections) > 1:
                closure = ClosureGrasp.plan(asset, solid, proxy)
            elif asset.radial.sections != ((height, radius, 0),) or asset.radial.foot != radius:
                raise ValueError("This grasp requires a closed cylindrical collision envelope")
            size = np.array([2 * radius, 2 * radius, height])
        else:
            raise ValueError("Expected one box or closed cylindrical collider")
        if not closure and size[1] >= 0.08:
            raise ValueError(f"{size[1] * 1000:.1f} mm payload exceeds the Panda's 80 mm opening")
        if size[0] > 0.32 or (not closure and size[2] > 0.115):
            raise ValueError("Payload exceeds the transfer workcell clearance")
        mesh = _mesh(node.visual)
        if not np.allclose(mesh.bounds, asset.bounds, atol=0.002):
            raise ValueError("Visual and physical asset bounds disagree")
        mesh.apply_transform(np.linalg.inv(pose))
        return cls(
            node, mesh, solid, np.linalg.inv(pose), size, proxy.mass, proxy.friction, closure
        )

    def description(self):
        data = {
            "label": self.node.label,
            "files": self.node.evidence["scan"]["sha256"],
            "body_from_asset": self.body_from_asset.tolist(),
            "collision": "box" if self.solid is None else "closed_cylinder",
            "starting_size_xyz_m": self.size.tolist(),
            "mass_kg": self.mass,
            "friction": self.friction,
        }
        if self.closure:
            data.update(
                collision="radial_profile",
                center_height_m=float(self.solid.center[2]),
                grasp={
                    "part": self.closure.part,
                    "height_m": self.closure.height,
                    "diameter_m": self.closure.diameter,
                    "force_N_per_finger": self.closure.force,
                    "swing_half_period_s": self.closure.half_period,
                },
            )
        return data

    def workcell(self):
        from roboscenario import panda_physics as pp

        if self.closure:
            return {**pp.WORKCELL, "table_center": [0.35, 0.0, 0.175]}
        return pp.WORKCELL

    def robot(self):
        from roboscenario import panda_physics as pp

        cell = self.workcell()
        env = pp._robot(pp.PAD_MODEL, 20, cell)
        if self.closure:
            env.floor = cell["table_center"][2] + cell["table_half"][2]
        return env

    def measure(self, trace, scene, goal, floor):
        from roboscenario import panda_physics as pp

        if not self.closure:
            return pp.measure(trace, scene, goal, floor)
        # The standard transfer scorer expects the center of mass at half
        # height. Use the actual resting center, keeping the mesh unscaled.
        expected = [*scene["half_extents"][:2], float(self.solid.center[2])]
        result = pp.measure(trace, {**scene, "half_extents": expected}, goal, floor)
        up = trace["rotation"][-6:] @ self.body_from_asset[:3, 2]
        tilt = float(np.degrees(np.arccos(np.clip(up[:, 2].min(), -1, 1))))
        clear = float(trace["tcp"][-6:, 2].min() - floor - self.size[2])
        result.update(final_tilt_deg=tilt, release_clearance_m=clear)
        result["success"] = bool(result["success"] and tilt < 2 and clear > 0.02)
        return result

    def reset(self, env, layout):
        scene = {
            **layout,
            "half_extents": (self.size / 2).tolist(),
            "mass": self.mass,
            "friction": self.friction,
        }
        env.reset(
            xy=scene["xy"],
            half_extents=scene["half_extents"] if self.solid is None else None,
            solid=self.solid,
            mass=self.mass,
            friction=self.friction,
        )
        if self.solid is not None:
            # Principal axes of a radial solid can differ from its upright asset axes.
            body = env.payload
            body.rotation[:] = self.body_from_asset[:3, :3].T
            body.position[2] = env.floor - np.min(self.solid.vertices @ body.rotation[2])
        return scene, env.observe()


def views(size):
    from roboscenario.camera_rig import View, panda_views

    front = View("front", "world", (0.58, -0.49, 0.79), (0.315, 0, 0.4), (0.0, 0.0, 1.0), 38)
    return front, panda_views(size)[1]


class ProductRig:
    """Render the GLB in the same depth buffer as the robot, bench and targets."""

    def __init__(self, env, targets, payload, size):
        from robophysics.panda_camera import PandaCamera
        from roboscenario.camera_rig import PandaRig

        mesh = payload.mesh

        class Camera(PandaCamera):
            def configure(self, targets):
                # Moving wrist cameras rebuild their geometry on every frame.
                super().configure(targets)
                v, frames, faces, colors, labels = self.geometry
                keep = labels != 10
                n = len(mesh.faces)
                self.geometry = (
                    np.concatenate((v, mesh.vertices)),
                    np.append(frames, np.full(len(mesh.vertices), 10, frames.dtype)),
                    np.concatenate((faces[keep], mesh.faces + len(v))),
                    np.concatenate((colors[keep], np.full((n, 3), 220, np.uint8))),
                    np.append(labels[keep], np.full(n, 10, labels.dtype)),
                )
                self.casters = self.geometry[2][self.geometry[4] >= 10]

        self.rig = PandaRig(env, targets, size, views(size))
        self.mesh = mesh
        self.k = []
        for name, renderer in self.rig.renderers.items():
            lens = renderer.camera
            self.k.append([lens.focal, lens.focal, *lens.center])
            camera = Camera(env, camera=lens)
            camera.configure(targets)
            self.rig.renderers[name] = camera

    def capture(self, observation):
        frames = self.rig.capture(observation)
        pose = np.eye(4)
        pose[:3, :3] = observation["rotation"]
        pose[:3, 3] = observation["object"]
        for i, camera in enumerate(frames["camera_to_world_cv"]):
            ids = frames["instance"][i]
            if not np.any(ids == 10):
                continue
            color, visible = project_base_color(
                self.mesh, np.linalg.inv(camera) @ pose, self.k[i], ids.shape
            )
            take = visible & (ids == 10)
            rgb = frames["rgb"][i]
            # Preserve shading from the geometry pass, including hard face normals.
            rgb[take] = np.clip(color[take] * (rgb[take] / 220.0), 0, 255).astype(np.uint8)
        return frames

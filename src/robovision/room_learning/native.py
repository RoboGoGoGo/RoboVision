"""Drive a segmented room directly in RoboPhysics, keeping the glTF frame at the boundary."""

import json
from pathlib import Path

import numpy as np
from robophysics.rigid import Body, step_bodies
from robophysics.scene import Fixed, StaticScene
from robophysics.solid import Solid

# glTF +Y up to RoboPhysics +Z up. Rotations transform by conjugation.
BASIS = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
DT = 1 / 120


class NativeRoom:
    def __init__(self, spec):
        if (spec["schema"], spec["units"], spec["up"]) != (
            "robovision/segmented-physics/1",
            "metres",
            "Y",
        ):
            raise ValueError("Expected a Y-up segmented physics room in metres")
        self.gravity = BASIS @ spec["gravity"]
        self.bodies = {}
        fixed = []
        names = set()
        for part in spec["bodies"]:
            name = part["name"]
            if name in names or not part["boxes"]:
                raise ValueError("Expected unique names and nonempty collision geometry")
            names.add(name)
            if part.get("decor"):
                if part["role"] != "fixed":
                    raise ValueError("Only fixed decoration may omit contacts")
                continue
            rotation = BASIS @ part.get("rotation", np.eye(3)) @ BASIS.T
            position = BASIS @ part["position"]
            centers = np.array([box["center"] for box in part["boxes"]]) @ BASIS.T
            halves = np.array([box["size"] for box in part["boxes"]]) @ np.abs(BASIS.T) / 2
            friction = part["friction"]
            if part["role"] == "fixed":
                for center, half in zip(centers, halves, strict=True):
                    fixed.append(
                        Fixed(
                            position + rotation @ center,
                            rotation=rotation,
                            half_extents=half,
                            friction=friction,
                            name=name,
                        )
                    )
            elif part["role"] == "dynamic":
                solid = Solid.from_boxes(centers, halves)
                self.bodies[name] = Body.from_solid(
                    part["mass_kg"], position, solid, rotation=rotation, friction=friction
                )
            else:
                raise ValueError(f"Unknown body role for {name}")
        self.scene = StaticScene(fixed)
        self.initial = {k: (b.position.copy(), b.rotation.copy()) for k, b in self.bodies.items()}
        self._restart_solver()

    def reset(self, poses=None):
        """Restart at rest, optionally at edited glTF origins, after validating the whole frame."""
        state = self.initial
        if poses is not None:
            if not isinstance(poses, dict) or poses.keys() != self.bodies.keys():
                raise ValueError("Supply a pose for every movable body")
            state = {}
            for name, body in self.bodies.items():
                position, matrix = poses[name]
                xyz = np.asarray(position, dtype=float)
                rotation = np.asarray(matrix, dtype=float)
                if (
                    xyz.shape != (3,)
                    or rotation.shape != (9,)
                    or not np.isfinite(xyz).all()
                    or np.linalg.norm(xyz) > 100
                    or not np.isfinite(rotation).all()
                ):
                    raise ValueError("Invalid layout pose")
                frame = BASIS @ rotation.reshape(3, 3) @ BASIS.T
                if (
                    not np.allclose(frame.T @ frame, np.eye(3), rtol=0, atol=1e-8)
                    or np.linalg.det(frame) < 0
                ):
                    raise ValueError("Expected a proper rotation")
                # Body stores its center of mass and principal axes, not the mesh origin.
                state[name] = (BASIS @ xyz + frame @ body.solid.center, frame @ body.solid.axes)
        for name, body in self.bodies.items():
            body.position[:], body.rotation[:] = state[name]
            body.velocity.fill(0)
            body.angular_momentum.fill(0)
        self._restart_solver()

    def _restart_solver(self):
        self.contacts = ()
        self._active = list(self.bodies.values())
        self._quiet = np.zeros(len(self.bodies), dtype=int)
        self._rest = np.array([b.position for b in self._active])
        self._frames = np.array([b.rotation for b in self._active])
        self._sleeping = np.zeros(len(self.bodies), dtype=bool)

    def _awake_bodies(self, drag):
        # Sleeping is useful in dense rooms. Keep the full solver for small scenes.
        bodies = list(self.bodies.values())
        if len(bodies) < 24:
            return bodies
        velocity = np.array([b.velocity for b in bodies])
        spin = np.array([b.rotation.T @ b.angular_momentum / b.inertia for b in bodies])
        # Allow small contact jitter but always wake on an impulse from rest.
        centers = np.array([b.position for b in bodies])
        rotations = np.array([b.rotation for b in bodies])
        limit = np.where(self._sleeping, 0.0, 1.0)
        moving = (np.linalg.norm(velocity, axis=1) > 0.018 * limit) | (
            np.linalg.norm(spin, axis=1) > 0.16 * limit
        )
        moving |= np.linalg.norm(centers - self._rest, axis=1) > 0.0006
        moving |= np.linalg.norm(rotations - self._frames, axis=(1, 2)) > 0.006
        if drag is not None:
            moving[bodies.index(self.bodies[drag[0]])] = True
        self._rest[moving] = centers[moving]
        self._frames[moving] = rotations[moving]
        self._quiet[moving] = 0
        awake = self._quiet < 16
        if awake.any() and not awake.all():
            # Include whole contact groups, conservatively sweeping one step ahead.
            # Compound bodies have off-centre mass and principal axes. Symmetric
            # boxes around their mass centres can span several unrelated objects.
            vertices = [b.solid.vertices @ b.rotation.T for b in bodies]
            low = centers + np.array([v.min(axis=0) for v in vertices])
            high = centers + np.array([v.max(axis=0) for v in vertices])
            half = np.array([b.half for b in bodies])
            sweep = np.linalg.norm(velocity, axis=1) + np.linalg.norm(
                spin, axis=1
            ) * np.linalg.norm(half, axis=1)
            margin = (DT * sweep + 0.00025)[:, None]
            low -= margin
            high += margin
            adjacent = np.all((low[:, None] <= high) & (high[:, None] >= low), axis=2)
            while True:
                group = adjacent[awake].any(axis=0)
                if np.array_equal(group, awake):
                    break
                awake = group
        self._quiet[awake] = np.minimum(self._quiet[awake] + 1, 16)
        active = [b for b, include in zip(bodies, awake, strict=True) if include]
        self._sleeping = ~awake
        if active != self._active:
            # Contact indices belong to a specific ordering of the solver's bodies.
            for b in self._active:
                if b not in active:
                    b.velocity.fill(0)
                    b.angular_momentum.fill(0)
            self._active = active
            self.contacts = ()
        return active

    def _pull(self, body, target, anchor, carry):
        origin, frame = body.authored_pose()
        velocity = body.velocity
        point = None
        if anchor is not None:
            # The local point belongs to the authored glTF mesh. The solver
            # integrates around the solid's mass centre and principal axes.
            point = origin + frame @ (BASIS @ anchor)
            arm = point - body.position
            body.angular_momentum *= np.exp(-7 * DT)
            inverse_inertia = (body.rotation / body.inertia) @ body.rotation.T
            omega = inverse_inertia @ body.angular_momentum
            velocity = velocity + np.cross(omega, arm)
            offset = BASIS @ target - point
        else:
            offset = BASIS @ target - origin
            if carry:
                body.angular_momentum *= np.exp(-12 * DT)

        if carry or point is not None:
            goal = offset * (12 if point is not None else 8)
            goal *= 1.8 / max(1.8, np.linalg.norm(goal))
            acceleration = (48 if point is not None else 32) * (goal - velocity) - self.gravity
        else:
            acceleration = 120 * offset - 19 * velocity
        acceleration *= 42 / max(42, np.linalg.norm(acceleration))
        if point is None:
            body.apply_impulse(acceleration * body.mass * DT)
            return

        # Solve for the impulse that changes the point velocity by a * dt.
        # Accounting for rotation avoids overdriving a thin object at its rim.
        x, y, z = arm
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        inverse_mass = np.eye(3) / body.mass - cross @ inverse_inertia @ cross
        impulse = np.linalg.solve(inverse_mass, acceleration * DT)
        body.apply_impulse(impulse, point=point)

    def step(self, steps=1, drag=None, *, carry=False, anchor=None):
        if not self.bodies:
            return
        for _ in range(steps):
            active = self._awake_bodies(drag)
            if not active:
                break
            if drag is not None:
                name, target = drag
                self._pull(self.bodies[name], target, anchor, carry)
            self.contacts = step_bodies(
                active,
                DT,
                scene=self.scene,
                gravity=self.gravity,
                iterations=20,
                previous_contacts=self.contacts,
            )

    def poses(self):
        result = {}
        for name, body in self.bodies.items():
            p, R = body.authored_pose()
            result[name] = [(BASIS.T @ p).tolist(), (BASIS.T @ R @ BASIS).ravel().tolist()]
        return result


def settle(path):
    """Sample maximum translation of each authored origin at 100 ms for five seconds."""
    room = NativeRoom(json.loads(Path(path).read_text()))
    start = {k: b.authored_pose()[0] for k, b in room.bodies.items()}
    worst = dict.fromkeys(start, 0.0)
    for _ in range(50):
        room.step(12)
        for k, b in room.bodies.items():
            distance = float(np.linalg.norm(b.authored_pose()[0] - start[k]))
            if not np.isfinite(distance):
                raise FloatingPointError(f"Nonfinite translation of {k}")
            worst[k] = max(worst[k], distance)
    return worst

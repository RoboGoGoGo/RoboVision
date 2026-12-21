"""RoboPhysics release of one visible object against the fitted scan proxies."""

import numpy as np


def _shape(data):
    if not isinstance(data, dict):
        raise ValueError("Expected a fitted box")
    center, half, rotation = (np.asarray(data[k], float) for k in ("center", "half", "rotation"))
    if (
        center.shape != (3,)
        or half.shape != (3,)
        or rotation.shape != (3, 3)
        or not np.all(abs(center) <= 1000)
        or not np.all((half >= 0.001) & (half <= 100))
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0)
        or not np.linalg.det(rotation) > 0
    ):
        raise ValueError("Invalid box")
    return center, half, rotation


def release(command):
    from robophysics.rigid import Body, step_bodies
    from robophysics.scene import Fixed, StaticScene

    fixed = command["fixed"]
    if not isinstance(fixed, list) or not 1 <= len(fixed) <= 24:
        raise ValueError("Missing support or too many objects")
    shapes = []
    for spec in fixed:
        position, half, rotation = _shape(spec)
        shapes.append(Fixed(position, half_extents=half, rotation=rotation))
    scene = StaticScene(shapes)
    gravity = -9.81 * shapes[0].rotation[:, 1]
    position, half, rotation = _shape(command["body"])
    body = Body(1.0, position, half_extents=half)
    body.rotation = rotation.copy()
    poses = []
    dt = 1 / 120
    hits = ()
    contacted = False
    for i in range(120):
        hits = step_bodies(
            [body],
            dt,
            gravity=gravity,
            scene=scene,
            previous_contacts=hits,
            iterations=8,
            continuous=True,
        )
        contacted |= bool(hits)
        if i % 2:
            poses.append({"center": body.position.tolist(), "rotation": body.rotation.tolist()})
    return {"frames": poses, "fps": 60, "contact": contacted}

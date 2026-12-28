"""Replay a top-down pick on scan boxes with two articulated MuJoCo arms."""

import argparse
import hashlib
import importlib.util
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

CARRY_SEGMENT_STEPS = 200

HOME = {
    "panda": [0, -0.785, 0, -2.356, 0, 1.571, 0.785],
    "sawyer": [0, -1.18, 0, 2.18, 0, 0.57, -1.57],
}


def load(path):
    with ZipFile(path) as z:
        entry = z.getinfo("scene.json")
        if entry.file_size > 65536 or entry.compress_type:
            raise ValueError("Expected an uncompressed scene manifest")
        raw = z.read(entry)
        doc = json.loads(raw)
        doc["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    if doc["schema"] != "robovision/hybrid/1" or doc["units"] != "m":
        raise ValueError("Expected a RoboVision scene")
    if not doc.get("support"):
        raise ValueError("No fitted support. Capture the work surface first")
    return doc


def box(data):
    center, half, r = (np.asarray(data[k], float) for k in ("center", "half", "rotation"))
    if (
        center.shape != (3,)
        or half.shape != (3,)
        or r.shape != (3, 3)
        or not np.all(abs(center) < 1000)
        or not np.all((half > 0) & (half < 100))
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
        or np.linalg.det(r) < 0
    ):
        raise ValueError("Invalid scan box")
    return center, half, r


def base_position(surface):
    """Original arm base in scan coordinates, 15 cm beyond the fitted edge."""
    center, half, r = box(surface)
    return center - r[:, 0] * (0.15 + half[0]) + r[:, 1] * half[1]


def layout(doc, target, mode, *, base=None):
    """Map the near edge of the estimated support to 15 cm in front of the base."""
    if not 1 <= target <= len(doc["objects"]) <= 24:
        raise ValueError("Choose an available object ID")
    original = mode in ("capture", "replace")
    patches = doc.get("supports", [])
    index = doc["objects"][target - 1].get("contact", {}).get("support")
    if index is not None and (type(index) is not int or not 0 <= index < len(patches)):
        raise ValueError("Unknown support surface")
    center, half, r = box(patches[index] if index is not None and original else doc["support"])
    axes = np.stack([r[:, 0], -r[:, 2], r[:, 1]])
    table = np.array([0.15 + half[0], 0, -half[1]])
    if original and base is not None:
        # Keep the initial base projected onto the revised support plane.
        table[:2] = axes[:2] @ (center - base)
    size = half[[0, 2, 1]]
    fixed = {"table": (table, size, np.eye(3))}
    if original and index is not None:
        for j, patch in enumerate(patches):
            if j != index:
                pos, h, rot = box(patch)
                fixed[f"support-{j}"] = (axes @ (pos - center) + table, h, axes @ rot)
    objects = []
    for i, item in enumerate(doc["objects"]):
        p, h, rot = box(item["box"])
        if "placements" in doc:
            m = np.asarray(doc["placements"][i], float).reshape(4, 4).T
            if not (
                np.allclose(m[3], [0, 0, 0, 1])
                and np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-6)
                and np.linalg.det(m[:3, :3]) > 0
                and np.all(abs(m[:3, 3]) < 1000)
            ):
                raise ValueError("Expected rigid object placements")
            p = m[:3, :3] @ p + m[:3, 3]
            rot = m[:3, :3] @ rot
        coord = axes @ (p - center) + table
        # Use local Y as jaw axis, Z as up.
        orientation = axes @ np.stack([rot[:, 0], -rot[:, 2], rot[:, 1]], axis=1)
        dims = h[[0, 2, 1]]
        if dims[1] > dims[0]:
            orientation = orientation @ Rotation.from_euler("z", np.pi / 2).as_matrix()
            dims = dims[[1, 0, 2]]
        objects.append((coord, dims, orientation))
    pos, dims, orientation = objects[target - 1]
    if mode != "isolated":
        fixed.update({f"object-{i}": o for i, o in enumerate(objects, 1) if i != target})
    if not original:
        pos = np.array([0.45, -0.14, dims[2] + 0.0005])
        orientation = np.eye(3)
    offset = 0.18 if mode == "capture" else 0.28
    goal = pos + np.array([0, offset if pos[1] <= 0 else -offset, 0])
    if mode == "replace":
        goal = pos.copy()
    if mode == "blocked":
        fixed["barrier"] = ([0.45, 0, 0.07], [0.08, 0.01, 0.07], np.eye(3))
    return fixed, (pos, dims, orientation), goal


def vec(x):
    return " ".join(str(float(a)) for a in x)


def model(arm, fixed, payload):
    """Load installed robosuite collision geoms, joint limits and gripper drives."""
    import mujoco as mj

    assets = Path(importlib.util.find_spec("robosuite").origin).parent / "models/assets"
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep="0.002", cone="elliptic", impratio="5")
    library = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    for file in (assets / f"robots/{arm}/robot.xml", assets / "grippers/panda_gripper.xml"):
        src = ET.parse(file)
        body = src.find("worldbody/body")
        for node in body.iter("body"):
            for geom in node.findall("geom"):
                if geom.get("group") == "1":
                    node.remove(geom)
            for camera in node.findall("camera"):
                node.remove(camera)
        needed = {g.get("mesh") for g in body.iter("geom")}
        for mesh in src.findall("asset/mesh"):
            if mesh.get("name") in needed:
                mesh.set("file", str(file.parent / mesh.get("file")))
                library.append(mesh)
        if file.name == "robot.xml":
            world.append(body)
        else:
            world.find('.//body[@name="right_hand"]').append(body)
            root.append(src.find("actuator"))

    def pose(p, r):
        return {"pos": vec(p), "quat": vec(np.roll(Rotation.from_matrix(r).as_quat(), 1))}

    for name, (p, h, r) in fixed.items():
        ET.SubElement(world, "geom", type="box", name=name, size=vec(h), **pose(p, r))
    p, h, r = payload
    body = ET.SubElement(world, "body", name="part", **pose(p, r))
    ET.SubElement(body, "freejoint")
    ET.SubElement(
        body, "geom", name="payload", type="box", size=vec(h), mass="0.1", friction="1 0.005 0.0001"
    )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def paths(m, arm, start, goal, r, clearance, *, via=(), end_clearance=None):
    import mujoco as mj

    d = mj.MjData(m)
    site = m.site("grip_site").id
    bounds = m.jnt_range[:7].T
    above = np.array([0, 0, clearance])
    landing = above if end_clearance is None else np.array([0, 0, end_clearance])
    for sign in (1, -1):
        target = r @ np.array([[0, sign, 0], [sign, 0, 0], [0, 0, -1]])
        q = np.array(HOME[arm])
        path = []
        for p in [
            start + above,
            start,
            start,
            start + above,
            *(point + above for point in via),
            goal + landing,
            goal,
            goal,
            goal + landing,
        ]:

            def error(x, p=p, q=q, target=target):
                d.qpos[:7] = x
                mj.mj_fwdPosition(m, d)
                return np.r_[
                    d.site_xpos[site] - p,
                    0.15 * (d.site_xmat[site] - target.ravel()),
                    0.0005 * (x - q),
                ]

            fit = least_squares(error, q, bounds=bounds, max_nfev=80)
            if np.linalg.norm(fit.fun[:12]) > 0.002:
                break
            q = fit.x
            path.append(q)
        if len(path) == 8 + len(via):
            yield sign, path


def screen(m, path, fixed, part, goal, grasp):
    """Sample arm and finger motion against fixtures before running dynamics."""
    import mujoco as mj

    d = mj.MjData(m)
    site = m.site("grip_site").id
    fixtures = {m.geom(name).id for name in fixed}
    payload = m.geom("payload").id
    start, half, rotation = part
    # Express the ideal free box in the hand frame at the end of approach.
    d.qpos[:7] = path[1]
    # Check both pad boxes at nominal closure, allowing 1 mm of compression.
    width = max(0, half[1] - 0.001)
    d.qpos[7:9] = [width, -width]
    mj.mj_fwdPosition(m, d)
    for finger in (1, 2):
        pad = m.geom(f"finger{finger}_pad_collision").id
        if mj.mj_geomDistance(m, d, pad, payload, 0.01, None) > 0:
            return {"phase": 1, "reason": "pad out of reach"}
    grip = d.site_xmat[site].reshape(3, 3).copy()
    offset = grip.T @ (start - grasp)
    relative = grip.T @ rotation
    for phase, (a, b) in enumerate(zip(path[:-1], path[1:], strict=True)):
        opening = 0.04 if phase in (0, 1, 6) else half[1]
        end = 0.04 if phase in (0, 5, 6) else half[1]
        for t in np.linspace(0, 1, 21):
            d.qpos[:7] = a + t * (b - a)
            width = opening + t * (end - opening)
            d.qpos[7:9] = [width, -width]
            if phase in (2, 3, 4):
                mj.mj_fwdPosition(m, d)
                hand = d.site_xmat[site].reshape(3, 3)
                d.qpos[9:12] = d.site_xpos[site] + hand @ offset
                mj.mju_mat2Quat(d.qpos[12:16], (hand @ relative).ravel())
            elif phase >= 5:
                d.qpos[9:12] = goal
                d.qpos[12:16] = m.qpos0[12:16]
            mj.mj_fwdPosition(m, d)
            for contact in d.contact:
                i, j = map(int, contact.geom)
                if i not in fixtures and j not in fixtures:
                    if payload not in (i, j):
                        continue
                    other = j if i == payload else i
                    if m.geom(other).name.startswith("finger"):
                        continue
                if {i, j} == {payload, m.geom("table").id}:
                    continue
                return {"phase": phase, "collision": [m.geom(i).name, m.geom(j).name]}
    return None


def select_path(m, arm, fixed, part, goal, clearance, report):
    p, h, r = part
    center = p.copy()
    center[2] = max(0.014, p[2] + h[2] - 0.016)
    captured = report["mode"] in ("capture", "replace")
    # Keep both 16 mm pads on the long faces when shifting the grip.
    shift = min(0.025, 0.4 * h[0], h[0] - 0.012)
    offsets = [0.0]
    if captured and shift >= 0.005:
        offsets.extend([shift, -shift])
    rejected = []
    for offset in offsets:
        grasp = center + offset * r[:, 0]
        for sign, path in paths(m, arm, grasp, grasp + goal - p, r, clearance):
            choice = {"grip_offset_mm": round(float(1000 * offset), 2), "wrist_sign": sign}
            if captured:
                hit = screen(m, path, fixed, part, goal, grasp)
                if hit:
                    rejected.append({**choice, **hit})
                    continue
            report.update(choice)
            if rejected:
                report["screened_out"] = rejected
            return path
    if rejected:
        # If any approach was clear, allow the caller to try another landing.
        best = max(rejected, key=lambda hit: hit["phase"])
        report.update(reason="predicted collision", screened_out=rejected)
        report.update(best)
    else:
        report["reason"] = "inverse kinematics"
    return None


def trial(doc, arm, target, mode, clearance=0.105, *, exclude=(), direction=None, base=None):
    fixed, part, goal = layout(doc, target, mode, base=base)
    p, h, r = part
    report = {
        "arm": arm,
        "clearance_m": clearance,
        "object_id": target,
        "mode": mode,
        "width_mm": round(2000 * h[1], 2),
        "grasp": False,
        "placed": False,
        "collision": None,
        "success": False,
    }
    table, half, _ = fixed["table"]
    if mode in ("capture", "replace") and "contact" in doc["objects"][target - 1]:
        contact = doc["objects"][target - 1]["contact"]
        if contact["support"] is None:
            return dict(report, reason="no local support")
        report["surface"] = contact["support"] + 1
        report["base_gap_mm"] = round(1000 * (p[2] - h[2]), 3)
    if h[1] >= 0.039:
        return dict(report, reason="jaw clearance")
    if r[2, 2] < 0.999 or abs(p[2] - h[2]) > 0.006:
        return dict(report, reason="unsupported start")
    contact = doc["objects"][target - 1].get("contact", {})
    if mode == "capture" and "transfer_angles" in contact:
        if "placements" in doc and not np.allclose(
            np.asarray(doc["placements"][target - 1]).reshape(4, 4), np.eye(4)
        ):
            return dict(report, reason="landing evidence predates placement")
        angles = [a for a in contact["transfer_angles"] if a not in exclude]
        if not angles:
            return dict(report, reason="no observed landing")
        if len(angles) > 24 or any(
            type(x) is not int or x not in range(0, 360, 15) for x in angles
        ):
            raise ValueError("Invalid landing directions")

        def destination(angle):
            t = np.deg2rad(angle)
            return p + 0.18 * np.array([np.cos(t), -np.sin(t), 0])

        def score(angle):
            dest = destination(angle)
            # Estimate separation between the complete payload and each neighboring
            # box along the approach. Use the same fixed obstacles in the replay.
            margin = 0.15
            for name, (c, size, rot) in fixed.items():
                if name == "table":
                    continue
                extents = size + abs(rot.T @ r) @ h
                for center in (dest, (p + dest) * 0.5 + [0, 0, clearance]):
                    separation = abs(rot.T @ (center - c)) - extents
                    margin = min(margin, separation.max())
            return 3 * margin - np.linalg.norm(dest[:2] - [0.45, 0])

        best = max(angles, key=score) if direction is None else direction
        goal = destination(best)
        report["direction_deg"] = best
    for stage, x in (("start", p), ("goal", goal)):
        overhang = abs(x - table)[:2] + (abs(r) @ h)[:2] - half[:2]
        if overhang.max() > 0:
            return dict(
                report,
                reason="outside support",
                location=stage,
                overhang_mm=round(float(overhang.max() * 1000), 2),
            )
    m = model(arm, fixed, part)
    path = select_path(m, arm, fixed, part, goal, clearance, report)
    if path is None:
        return report
    return simulate(m, fixed, part, goal, path, report)


def commands(path, dt):
    """Use a continuous joint spline for a multi-waypoint carry between lift and descent."""
    from scipy.interpolate import CubicSpline

    endpoints = [*path[:4], *path[-4:]]
    for phase, (a, b, steps) in enumerate(
        zip(endpoints[:-1], endpoints[1:], (300, 250, 350, 400, 350, 250, 300), strict=True)
    ):
        if phase == 3 and len(path) > 8:
            points = path[3:-3]
            steps = CARRY_SEGMENT_STEPS * (len(points) - 1)
            spline = CubicSpline(np.linspace(0, steps * dt, len(points)), points, bc_type="clamped")
            for j in range(steps):
                yield phase, j == steps - 1, spline(j * dt), spline(j * dt, 1)
            continue
        for j in range(steps):
            t = j / steps
            q = a + (b - a) * (3 * t * t - 2 * t * t * t)
            velocity = (b - a) * 6 * t * (1 - t) / (steps * dt)
            yield phase, j == steps - 1, q, velocity


def simulate(m, fixed, part, goal, path, report, *, log=None):
    import mujoco as mj

    p = part[0]
    d = mj.MjData(m)
    d.qpos[:7] = path[0]
    d.qpos[7:9] = [0.04, -0.04]
    mj.mj_forward(m, d)
    payload = m.geom("payload").id
    table_id = m.geom("table").id
    fixtures = {m.geom(name).id for name in fixed}
    fingers = {
        i: (1 if name.startswith("finger1") or name.startswith("finger_joint1") else 2)
        for i in range(m.ngeom)
        if (name := m.geom(i).name).startswith("finger")
    }
    dt = m.opt.timestep
    # Prescribe the seven arm joints only. Fingers are driven by the XML actuators
    # and the payload remains free throughout the simulation.
    for phase, last, q, velocity in commands(path, dt):
        d.ctrl[:] = [0.04, -0.04] if phase in (0, 5, 6) else [0, 0]
        d.qpos[:7] = q
        d.qvel[:7] = velocity
        d.qfrc_applied[:7] = d.qfrc_bias[:7]
        mj.mj_step(m, d)
        if log is not None:
            log(phase, q, velocity, d)
        contacts = set()
        for c in d.contact:
            i, k = map(int, c.geom)
            if payload in (i, k):
                other = k if i == payload else i
                if other == table_id or other in fingers:
                    contacts.add(other)
                    continue
            if i in fixtures or k in fixtures or payload in (i, k):
                return dict(
                    report,
                    reason="collision",
                    collision=[m.geom(i).name, m.geom(k).name],
                    phase=phase,
                )
        if phase in (2, 3) and last:
            if d.qpos[11] - p[2] < 0.065 or {fingers.get(g) for g in contacts} != {1, 2}:
                return dict(report, reason="lift or transfer failed", phase=phase)
            report["grasp"] = True
    miss = float(np.linalg.norm(d.qpos[9:12] - goal))
    placed = (
        miss < 0.02
        and table_id in contacts
        and not contacts.intersection(fingers)
        and np.linalg.norm(d.qvel[9:]) < 0.05
    )
    return dict(
        report,
        placed=bool(placed),
        success=bool(placed),
        miss_mm=round(miss * 1000, 2),
        reason="placed" if placed else "unstable or missed goal",
    )


def evaluate(doc, arm, target, mode, *, base=None):
    """Keep the failed attempt. Replay a higher route from the same initial state."""
    attempts = []
    exclude = []
    for _ in range(3):
        result = trial(doc, arm, target, mode, exclude=exclude, base=base)
        attempts.append(result)
        collision = result["reason"] in ("collision", "predicted collision")
        if collision and result["phase"] == 3:
            retry = trial(
                doc,
                arm,
                target,
                mode,
                clearance=0.22,
                exclude=exclude,
                direction=result.get("direction_deg"),
                base=base,
            )
            attempts.append(retry)
            if retry["success"]:
                break
        reroute = (collision and result["phase"] >= 3) or result["reason"] == "inverse kinematics"
        if not reroute or "direction_deg" not in result:
            break
        exclude.append(result["direction_deg"])
        if len(exclude) >= len(doc["objects"][target - 1]["contact"]["transfer_angles"]):
            break
    return attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument(
        "--object", type=int, help="One tracked object ID. Defaults to every object."
    )
    parser.add_argument(
        "--mode",
        choices=["capture", "replace", "staged", "isolated", "blocked", "all"],
        default="capture",
    )
    args = parser.parse_args()
    doc = load(args.scene)
    modes = (
        ["capture", "replace", "staged", "isolated", "blocked"]
        if args.mode == "all"
        else [args.mode]
    )
    targets = range(1, len(doc["objects"]) + 1) if args.object is None else [args.object]
    print(
        json.dumps(
            {
                "scene": args.scene.name,
                "manifest_sha256": doc["manifest_sha256"],
                "scale": doc["scale_source"],
                "trials": [
                    attempt
                    for target in targets
                    for mode in modes
                    for arm in HOME
                    for attempt in evaluate(doc, arm, target, mode)
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

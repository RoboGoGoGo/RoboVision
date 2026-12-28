"""Transfer a stabilized first-person carry to a simulated robot moving a test block."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from evaluate_scan_pick import CARRY_SEGMENT_STEPS, HOME, model, paths, simulate

from robovision.demonstration import Episode, export_demonstration
from robovision.ego import carry, tabletop
from robovision.recording import Writer, publish

INTERVAL = 50
HALF = np.array([0.05, 0.027, 0.041])
CLEARANCE = 0.105


def scene(arm, xy):
    fixed = {"table": (np.array([0.6, 0, -0.02]), np.array([0.45, 0.40, 0.02]), np.eye(3))}
    waypoints = np.column_stack([xy, np.full(len(xy), HALF[2])])
    part = (waypoints[0], HALF, np.eye(3))
    m = model(arm, fixed, part)
    m.geom("payload").rgba[:] = [1, 0.38, 0.06, 1]
    m.geom("table").rgba[:] = [0.18, 0.31, 0.38, 1]
    m.vis.headlight.ambient[:] = 0.42
    m.vis.headlight.diffuse[:] = 0.78
    m.vis.headlight.specular[:] = 0.17
    return m, fixed, part, waypoints


def state(data):
    return np.concatenate([data.qpos, data.qvel])


class Trace:
    def __init__(self):
        self.actions = []
        self.states = []
        self.carry_xyz = []

    def __call__(self, phase, q, velocity, data):
        self.actions.append(np.concatenate([q, velocity, data.ctrl]))
        if len(self.actions) % INTERVAL == 0:
            self.states.append(state(data))
        if phase == 3:
            self.carry_xyz.append(data.qpos[9:12].copy())


def rollout(arm, xy, *, lift=None):
    """Optional z offsets describe block height above the table during the carry."""
    if lift is None:
        lift = np.full(len(xy), CLEARANCE)
    lift = np.asarray(lift)
    if lift.shape != (len(xy),) or not np.all((lift > 0) & (lift < 0.3)):
        raise ValueError("Invalid carry heights")
    m, fixed, part, points = scene(arm, xy)
    grasp = points.copy()
    grasp[:, 2] += HALF[2] - 0.016
    via = grasp[1:-1].copy()
    via[:, 2] += lift[1:-1] - lift[0]
    attempts = []
    for sign, path in paths(
        m, arm, grasp[0], grasp[-1], np.eye(3), lift[0], via=via, end_clearance=lift[-1]
    ):
        trace = Trace()
        outcome = simulate(
            m, fixed, part, points[-1], path, {"arm": arm, "wrist_sign": sign}, log=trace
        )
        attempts.append(outcome)
        if not outcome["success"]:
            continue
        q = np.array(trace.actions)[:, :7]
        if np.any(q < m.jnt_range[:7, 0]) or np.any(q > m.jnt_range[:7, 1]):
            outcome.update(success=False, reason="joint limit")
            continue
        measured = np.asarray(trace.carry_xyz)[CARRY_SEGMENT_STEPS - 1 :: CARRY_SEGMENT_STEPS]
        measured[:, 2] -= HALF[2]
        errors = np.linalg.norm(measured - np.column_stack([xy, lift])[1:], axis=1)
        outcome.update(
            carry_xy_m=measured[:, :2].tolist(),
            carry_lift_m=measured[:, 2].tolist(),
            max_waypoint_error_mm=float(errors.max() * 1000),
        )
        if errors.max() > 0.02:
            outcome.update(success=False, reason="carry deviated from path")
            continue
        return attempts, (m, trace)
    return attempts or [{"success": False, "reason": "inverse kinematics"}], None


def channels():
    joints = [f"joint_{i + 1}" for i in range(7)]
    fingers = ["finger_1", "finger_2"]
    q = [f"{x}_rad" for x in joints]
    v = [f"{x}_rad_s" for x in joints]
    opening = [f"{x}_m" for x in fingers]
    xyz = list("xyz")
    names = [
        *q,
        *opening,
        *[f"block_{a}_m" for a in xyz],
        *[f"block_q{a}" for a in "wxyz"],
        *v,
        *[f"{x}_m_s" for x in fingers],
        *[f"block_v{a}_m_s" for a in xyz],
        *[f"block_w{a}_rad_s" for a in xyz],
    ]
    return {"state_names": names, "action_names": [f"target_{x}" for x in q + v + opening]}


def export(root, arm, source, m, trace, *, target=None):
    import mujoco as mj

    provenance = {
        "target_xy_m": tabletop(source).tolist() if target is None else target[:, :2].tolist(),
        "source_label": source["label"],
        "source_recording": source["recording"],
        "source_event": source["event"],
        "role": "simulated_proxy",
        "label": "block",
        "robot": arm,
    }
    if target is not None:
        provenance["target_lift_m"] = target[:, 2].tolist()
    fps = 1 / (INTERVAL * m.opt.timestep)
    with TemporaryDirectory(dir=root) as tmp:
        writer = Writer(tmp, "action")
        data = mj.MjData(m)
        data.qpos[:7] = trace.actions[0][:7]
        data.qpos[7:9] = [0.04, -0.04]
        states = [state(data), *trace.states]
        camera = mj.MjvCamera()
        camera.lookat[:] = [0.25, 0, 0.31]
        options = mj.MjvOption()
        options.sitegroup[:] = 0
        camera.distance, camera.elevation, camera.azimuth = 1.48, -26, 123
        samples = []
        with mj.Renderer(m, height=256, width=384) as renderer:
            for i, values in enumerate(states):
                data.qpos[:], data.qvel[:] = values[: m.nq], values[m.nq :]
                mj.mj_forward(m, data)
                renderer.update_scene(data, camera=camera, scene_option=options)
                # A visual mounting platform below the robot base, outside the block workspace.
                view = renderer.scene
                mj.mjv_initGeom(
                    view.geoms[view.ngeom],
                    mj.mjtGeom.mjGEOM_BOX,
                    np.array([0.22, 0.4, 0.02]),
                    np.array([-0.07, 0, -0.02]),
                    np.eye(3).ravel(),
                    np.array([0.12, 0.20, 0.26, 1], np.float32),
                )
                view.ngeom += 1
                writer.frame(i, renderer.render())
                sample = {"frame": i, "state": values.tolist()}
                if i + 1 < len(states):
                    chunk = trace.actions[i * INTERVAL : (i + 1) * INTERVAL]
                    sample.update(next_frame=i + 1, actions=np.asarray(chunk).tolist())
                samples.append(sample)
        rec = writer.finish(entities={"payload": provenance}, fps=fps)
        controls = dict(
            recording=rec["recording"],
            source="simulation",
            controller=f"{arm}_prescribed_q_dq_and_finger_position",
            commands_per_step=INTERVAL,
            samples=samples,
            **channels(),
        )
        export_demonstration(
            tmp,
            root / arm,
            controls=controls,
            instruction="Lift the orange block, follow the demonstrated carry path and set it down.",
        )


def verify(episode, arm, xy):
    """Rebuild the model and replay saved commands without running inverse kinematics."""
    import mujoco as mj

    m, _, _, _ = scene(arm, xy)
    d = mj.MjData(m)
    d.qpos[:7] = episode.steps[0]["state"][:7]
    d.qpos[7:9] = [0.04, -0.04]
    mj.mj_forward(m, d)
    count = 0
    for row in episode.steps:
        np.testing.assert_allclose(state(d), row["state"], atol=1e-8, rtol=0)
        for command in row["actions"] or ():
            d.qpos[:7], d.qvel[:7], d.ctrl[:] = command[:7], command[7:14], command[14:]
            d.qfrc_applied[:7] = d.qfrc_bias[:7]
            mj.mj_step(m, d)
            count += 1
    return count


def path_error(attempt, xy):
    """RMS simulated block error against the six mapped carry targets, in millimetres."""
    error = np.asarray(attempt["carry_xy_m"]) - xy[1:]
    return float(np.sqrt(np.mean(np.sum(error**2, axis=1))) * 1000)


def build(recording, output, arms):
    source = carry(recording)
    xy = tabletop(source)
    report = {
        "schema": "robovision/ego-carry/1",
        "source": source,
        "target_xy_m": xy.tolist(),
        "proxy_half_m": HALF.tolist(),
        "assumed_lift_m": CLEARANCE,
        "mapping": "virtual top view: image right to -Y, down to -X, max displacement 0.18 m",
        "arms": {},
    }
    with publish(output) as root:
        for arm in arms:
            attempts, result = rollout(arm, xy)
            entry = report["arms"][arm] = {"attempts": attempts}
            if result is None:
                continue
            # Hold the endpoints, timing and block fixed to isolate the effect of the curve.
            entry["path_rmse_mm"] = path_error(attempts[-1], xy)
            straight, control = rollout(arm, np.linspace(xy[0], xy[-1], len(xy)))
            entry["straight_control"] = straight
            if control is not None:
                entry["straight_path_rmse_mm"] = path_error(straight[-1], xy)
            export(root, arm, source, *result)
            episode = Episode(root / arm)
            count = verify(episode, arm, xy)
            entry.update(episode=arm, observations=len(episode.steps), replayed_commands=count)
        (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recording",
        type=Path,
        help="RoboVision action take recorded with --interactions --stabilize",
    )
    parser.add_argument("--arm", choices=[*HOME, "both"], default="both")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.recording, args.output, list(HOME) if args.arm == "both" else [args.arm])
    print(json.dumps(report["arms"], indent=2))
    if not any("episode" in result for result in report["arms"].values()):
        raise SystemExit("No successful robot replays. See report.json for rejected attempts.")

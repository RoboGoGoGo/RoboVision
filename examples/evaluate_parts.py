"""Render independently authored mechanisms and score recovery from RGB-D or color alone."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import roboassets as ra
import robographics as rg
from scipy.optimize import linear_sum_assignment

import robovision as rv
from robovision.face_capture import FaceCapture

WIDTH, HEIGHT = 640, 480
FOCAL = 600.0
K = np.array([[FOCAL, 0, (WIDTH - 1) / 2], [0, FOCAL, (HEIGHT - 1) / 2], [0, 0, 1]])


@dataclass(frozen=True)
class Case:
    name: str
    model: ra.Asset
    commands: tuple
    face: str = "-y"


def fixtures(split, suite="panels"):
    if suite == "rotary":
        names = (
            ("rotary_dimmer", "cooling_fan", "gas_hob")
            if split == "development"
            else ("stand_mixer", "bench_supply")
        )
        for_dial = [
            Case(name, ra.reference(name), ("control", "valve" if name == "gas_hob" else "dial"))
            for name in names
        ]
        return [*for_dial, Case("unmoved", ra.reference(names[0]), ())]
    if split == "development":
        return [
            Case("drawers", ra.storage(drawers=2), ("drawer_0", "drawer_1")),
            Case(
                "keys",
                ra.reference("keyboard"),
                ("press_key_0_0", "press_key_3_10", "press_space"),
                "+z",
            ),
            Case("keypad", ra.reference("microwave"), ("press_key_0", "press_key_11")),
            Case("cabinet", ra.storage(), ("door",)),
            Case("still", ra.storage(drawers=2), ()),
        ]
    return [
        Case(
            "three",
            ra.storage(width=0.51, height=0.83, depth=0.42, drawers=3),
            ("drawer_1", "drawer_2", "drawer_0"),
        ),
        Case(
            "typing",
            ra.reference("keyboard", scale=0.86),
            ("press_key_3_11", "press_key_0_2", "press_key_0_1"),
            "+z",
        ),
        Case(
            "timer",
            ra.reference("microwave", scale=1.08),
            ("press_key_6", "press_key_8", "press_key_1"),
        ),
        Case("cupboard", ra.storage(width=0.72, height=0.69, depth=0.46), ("door",)),
        Case("still_keys", ra.reference("keyboard"), (), "+z"),
    ]


def setup(case, oblique):
    source = case.model
    center = source.bounds.mean(axis=0)
    size = np.ptp(source.bounds, axis=0)
    top = case.face == "+z"
    target = center.copy()
    n = 2 if top else 1
    target[n] = source.bounds[int(top), n]
    out = np.eye(3)[n] * (1 if top else -1)
    vertical = np.eye(3)[1 if top else 2]
    distance = max(size[0] / WIDTH, size[1 if top else 2] / HEIGHT) * FOCAL * 1.48
    eye = target + distance * (out + np.array([oblique, 0, 0]) + 0.075 * vertical)
    camera = rg.Camera(
        tuple(eye), tuple(target), up=tuple(vertical), intrinsics=(FOCAL, FOCAL, K[0, 2], K[1, 2])
    )
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, vertical)
    x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([x, np.cross(z, x), z]).T
    pose[:3, 3] = eye
    # The only geometric input to the estimator is a rigid, unmarked box.
    box = ra.Part("shell", tuple(center), tuple(size), ra.Finish((175, 180, 187)), "body", mass=5)
    proxy = ra.Asset("scan", (box,))
    node = rv.Node("unit", "object", ra.ggg.dumps(proxy, inline=True), (0, 0, 0))
    return camera, pose, node


def trajectory(case, split):
    drives = {j.name: j for j in case.model.joints}
    count = max(len(case.commands), 1)
    rotary = any(key in case.commands for key in ("dial", "valve"))
    interval = 28 if rotary else 12
    t = np.arange(4 + interval * count)
    profiles = {}
    for i, name in enumerate(case.commands):
        joint = drives[name]
        travel = joint.travel
        if joint.pivot is not None:
            travel = min(travel, (3.6 if split == "development" else 2.87) if rotary else 1.04)
        elif travel > 0.015:
            travel *= 0.81 if split == "development" else 0.93
        profiles[name] = (
            travel * np.sin(np.pi * np.clip((t - interval * i - 1) / (interval + 1), 0, 1)) ** 2
        )
    return len(t), profiles


def score(case, result, truth, expected, grid):
    proposed = result.plan["objects"]["unit"]["controls"] if result.plan else {}
    row_names = list(truth)
    col_names = list(proposed)
    scores = np.zeros((len(row_names), len(col_names)))
    v, u = np.indices(grid.shape)
    a, b = grid.side
    x = grid.bounds[0, a] + (u + 0.5) * grid.pitch[0]
    y = grid.bounds[1, b] - (v + 0.5) * grid.pitch[1]
    for col, name in enumerate(col_names):
        item = proposed[name]
        mask = np.zeros(grid.shape, bool)
        for (left, bottom), (right, top) in item["footprint_m"]:
            mask |= (x >= left) & (x < right) & (y >= bottom) & (y < top)
        if item["kind"] == "dial":
            cap = item["dial"]
            center = np.asarray(cap["center_m"])[grid.side]
            mask = np.hypot(x - center[0], y - center[1]) <= cap["radius_m"]
        for row, ref in enumerate(row_names):
            source = expected[ref]
            scores[row, col] = (mask & source).sum() / max((mask | source).sum(), 1)
    matches = []
    for i, j in zip(*linear_sum_assignment(-scores), strict=True):
        if scores[i, j] < 0.5:
            continue
        ref = row_names[i]
        name = col_names[j]
        a = next(a for a in case.model.joints if a.name == ref)
        b = next(b for b in result.node.place.asset.joints if b.name == name)
        q = np.asarray(proposed[name]["positions"], dtype=float)
        error = q - truth[ref]
        same_kind = (a.pivot is None) == (b.pivot is None)
        compatible = same_kind and float(np.dot(a.axis, b.axis)) > 0.98
        pivot_error = None
        if a.pivot is not None and b.pivot is not None:
            pivot_error = float(np.linalg.norm(np.cross(np.subtract(a.pivot, b.pivot), a.axis)))
        rmse = float(np.sqrt(np.nanmean(error**2)))
        valid = bool(compatible and np.isfinite(q).mean() >= 0.9 and rmse <= 0.1 * max(truth[ref]))
        matches.append(
            {
                "source": ref,
                "inferred": name,
                "iou": round(float(scores[i, j]), 4),
                "unit": "m" if a.pivot is None else "rad",
                "travel": round(float(max(truth[ref])), 6),
                "rmse": round(rmse, 7),
                "missing": int((~np.isfinite(q)).sum()),
                "frames": int(len(q)),
                "axis_distance_m": pivot_error,
                "passed": valid,
            }
        )
    return {
        "case": case.name,
        "observed": len(truth),
        "predicted": len(proposed),
        "correct": sum(m["passed"] for m in matches),
        "matches": matches,
        "rejected": [r["reason"] for r in result.report["rejected"]],
    }


def _rgb(frame, rng, noise, quality):
    """Corrupt the sensor image before rectification and temporal inference."""
    if noise:
        frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    if quality:
        import cv2

        ok, encoded = cv2.imencode(".jpg", frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1]
    return frame


def evaluate(
    case,
    renderer,
    split,
    noise,
    output=None,
    *,
    seed=None,
    validate=False,
    rgb_dials=False,
    jpeg=0,
    rgb_noise=0,
):
    camera, pose, node = setup(case, 0.055 if split == "development" else -0.22)
    count, truth = trajectory(case, split)
    vis = ra.Visuals([ra.Place("unit", case.model)])
    rng = np.random.default_rng(
        seed if seed is not None else (452 if split == "development" else 509)
    )
    first = []

    def frames():
        for i in range(count):
            for name, q in truth.items():
                vis.set_joint("unit", name, q[i])
            frame = renderer.render(vis.scene, camera)
            if not i:
                first.append((frame.instance.copy(), frame.depth.copy()))
            if rgb_dials:
                yield _rgb(frame.rgb, rng, rgb_noise, jpeg)
                continue
            depth = frame.depth
            if noise:
                depth = depth + rng.normal(0, noise, depth.shape)
                depth[rng.random(depth.shape) < 0.02] = np.nan
            yield frame.rgb, depth

    calibration = {"intrinsics": K, "world_from_camera": pose, "face": case.face, "resolution": 240}
    if rgb_dials:
        result = rv.discover_dials(node, frames(), **calibration)
    else:
        result = rv.discover_parts(
            node, frames(), **calibration, tolerance_m=max(0.00025, noise * 3)
        )
    if output:
        result.save(output / case.name, validate=validate)
    elif validate and result.node:
        model = result.node.place.asset
        for j in model.joints:
            rv.exercise(model, j.name)
    # Reference instance IDs and drive positions are used only after prediction.
    labels, depth = first[0]
    excluded = []
    if rgb_dials:
        excluded = [k for k in truth if k not in ("dial", "valve")]
        truth = {k: q for k, q in truth.items() if k not in excluded}
    identifiers = np.zeros((*labels.shape, 3), np.uint8)
    for i, name in enumerate(truth):
        key = f"unit.{name}"
        # Printed legends use separate render IDs, but move with their parent keys.
        group = [
            vis.labels[key],
            *(vis.labels[k] for k, (_, owner) in vis.markings.items() if owner == key),
        ]
        identifiers[np.isin(labels, group), 0] = i + 1
    target = FaceCapture.sample(node.place.asset, [(identifiers, depth)] * 5, **calibration)
    expected = {name: target.colors[0, :, :, 0] == i + 1 for i, name in enumerate(truth)}
    row = score(case, result, truth, expected, target.face)
    if rgb_dials:
        row["unscored_inputs"] = excluded
        row["unmatched_predictions"] = row["predicted"] - len(row["matches"])
    return row


def run(
    split,
    noise,
    output=None,
    *,
    seed=None,
    validate=False,
    suite="panels",
    rgb_dials=False,
    jpeg=0,
    rgb_noise=0,
):
    if rgb_dials and noise:
        raise ValueError("Depth noise is not applicable to RGB-only dials")
    if not (0 <= jpeg <= 100 and 0 <= rgb_noise < np.inf) or (
        (jpeg or rgb_noise) and not rgb_dials
    ):
        raise ValueError(
            "Use --rgb-dials with optional --jpeg 1 to 100 and nonnegative --rgb-noise"
        )
    if not 0 <= noise < np.inf:
        raise ValueError("Use finite nonnegative depth noise in metres")
    renderer = rg.Renderer(WIDTH, HEIGHT, shadow_size=512)
    rows = [
        evaluate(
            case,
            renderer,
            split,
            noise,
            output,
            seed=seed,
            validate=validate,
            rgb_dials=rgb_dials,
            jpeg=jpeg,
            rgb_noise=rgb_noise,
        )
        for case in fixtures(split, suite)
    ]
    return {
        "split": split,
        "suite": suite,
        "sensor": "rgb_dials" if rgb_dials else "rgbd",
        **({"jpeg_quality": jpeg, "rgb_noise": rgb_noise} if rgb_dials else {}),
        "depth_noise_m": noise,
        "seed": seed if seed is not None else (452 if split == "development" else 509),
        "validate_stops": validate,
        "dropout": 0.02 if noise else 0,
        "totals": {k: sum(row[k] for row in rows) for k in ("observed", "predicted", "correct")},
        "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("panels", "rotary"), default="panels")
    parser.add_argument("--split", choices=("development", "transfer"), default="development")
    parser.add_argument("--noise", type=float, default=0)
    parser.add_argument("--seed", type=int, help="Override the noise seed for repeat trials")
    parser.add_argument(
        "--validate", action="store_true", help="Exercise every predicted joint in RoboPhysics"
    )
    parser.add_argument(
        "--rgb-dials",
        action="store_true",
        help="Score only dials. Other moving controls are distractors",
    )
    parser.add_argument(
        "--jpeg",
        type=int,
        default=0,
        help="Compress each color frame at this JPEG quality before inference",
    )
    parser.add_argument(
        "--rgb-noise", type=float, default=0, help="Standard deviation in 8-bit color levels"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(
        args.split,
        args.noise,
        args.output,
        seed=args.seed,
        validate=args.validate,
        suite=args.suite,
        rgb_dials=args.rgb_dials,
        jpeg=args.jpeg,
        rgb_noise=args.rgb_noise,
    )
    print(json.dumps(report, indent=2))

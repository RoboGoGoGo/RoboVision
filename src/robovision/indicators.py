"""Find persistent color responses on stationary, visible parts of a scan."""

import numpy as np
from scipy import ndimage

from .response import Response, _activations, fit_response, normalized_inputs, verify_trials


def _stable(capture, excluded, tolerance, stop):
    if capture.heights is None:
        return ~ndimage.binary_dilation(excluded, iterations=2)
    h = capture.heights[:stop]
    seen = np.isfinite(h)
    support = seen.sum(axis=0)
    still = (abs(h - h[0]) <= 2 * tolerance).sum(axis=0)
    return (
        seen[0]
        & (support >= 0.90 * stop)
        & (still >= 0.94 * support)
        & ~ndimage.binary_dilation(excluded, iterations=2)
    )


def _exposure(capture, stable):
    """Estimate common RGB shifts from a spatial sample of the static housing."""
    rows, cols = np.nonzero(stable)
    step = max(1, len(rows) // 4096)
    rows, cols = rows[::step], cols[::step]
    first = capture.colors[0, rows, cols].astype(np.float32)
    result = []
    for i, image in enumerate(capture.colors):
        valid = (
            np.isfinite(capture.heights[i, rows, cols])
            if capture.heights is not None
            else np.ones(len(rows), bool)
        )
        if valid.mean() < 0.5:
            return None
        shift = image[rows, cols] - first
        result.append(np.median(shift[valid], axis=0))
    return np.array(result)


def _patches(capture, stable, exposure, stop):
    # Choose candidate regions using the earlier segment only.
    counts = np.zeros(stable.shape, dtype=np.int32)
    first = capture.colors[0].astype(np.float32)
    for i in range(1, stop):
        delta = capture.colors[i] - first - exposure[i]
        changed = np.max(abs(delta), axis=2) > 38
        if capture.heights is not None:
            changed &= np.isfinite(capture.heights[i])
        counts += changed
    labels, total = ndimage.label(stable & (counts >= 3))
    if not total:
        return
    sizes = np.bincount(labels.ravel())[1:]
    for i in np.argsort(-sizes, kind="stable")[:32]:
        if sizes[i] < 12:
            break
        if sizes[i] > 0.20 * stable.sum():
            continue
        region = labels == i + 1
        v, u = np.nonzero(region)
        if min(np.ptp(v), np.ptp(u)) < 2:
            continue
        yield region


def _colors(capture, mask, exposure, stop, tolerance):
    rows, cols = np.nonzero(mask)
    stride = max(1, len(rows) // 1024)
    rows, cols = rows[::stride], cols[::stride]
    colors = capture.colors[:, rows, cols].astype(np.float32) - exposure[:, None]
    if capture.heights is not None:
        h = capture.heights[:, rows, cols]
        seen = abs(h - h[0]) <= 2 * tolerance
    else:
        seen = np.ones(colors.shape[:2], bool)
    if np.min(seen.mean(axis=1)) < 0.7:
        return None
    colors[~seen] = np.nan
    trace = np.nanmedian(colors, axis=1)
    start = trace[0]
    delta = trace - start
    amplitude = np.linalg.norm(delta[:stop], axis=1)
    # Learn the palette from the fit interval. A new color later is a failed check.
    active = np.argsort(amplitude)[-max(2, int(stop * 0.025)) :]
    direction = np.median(delta[active], axis=0)
    scale = np.linalg.norm(direction)
    if scale < 50 or np.linalg.norm(np.clip(start + direction, 0, 255) - start) < 40:
        return None
    values = np.clip(delta @ direction / (scale**2), 0, 1)
    predicted = start + values[:, None] * direction
    error = np.linalg.norm(trace - predicted, axis=1)
    if error.max() > 0.28 * scale or np.mean(error) > 0.12 * scale:
        return None
    pixels = np.linalg.norm(colors - predicted[:, None], axis=2)
    if np.count_nonzero(pixels < 0.3 * scale) < 0.7 * seen.sum():
        return None
    return {
        "initial_rgb": np.rint(start).clip(0, 255).astype(int).tolist(),
        "active_rgb": np.rint(start + direction).clip(0, 255).astype(int).tolist(),
        "levels": np.round(values.astype(float), 5).tolist(),
    }


def _verify(history, levels, stop, protocol):
    fit = fit_response(history, levels, check_start=stop)
    if fit is None or protocol is None:
        return fit
    model = Response(**fit["rule"])
    error = abs(model.run(history) - levels)
    for trial in protocol["trials"]:
        if trial["target_m"] is None and error[trial["start"] : trial["stop"]].max() > 0.2:
            return None
    return fit


def indicators(capture, controls, excluded, *, tolerance, protocol=None):
    """Describe repeatable effects. Unlogged movies supply predictive associations."""
    n = len(capture.colors if capture.heights is None else capture.heights)
    result = {"outputs": {}, "rejected": [], "evidence": "observation"}
    history = normalized_inputs(controls)
    if protocol is not None:
        counts = verify_trials(protocol, controls)
        result.update(evidence="logged_trials", trials=counts)
        stop = protocol["check_start"]
    else:
        stop = int(n * 0.6)
    result["check_start"] = stop
    if capture.colors is None:
        return {**result, "status": "no_rgb"}
    if not history:
        return {**result, "status": "incomplete_controls"}
    if not any((_activations(q) < stop).sum() >= 2 for q in history.values()):
        return {**result, "status": "need_repetitions"}
    stable = _stable(capture, excluded, tolerance, stop)
    if stable.sum() < 64 or (exposure := _exposure(capture, stable)) is None:
        return {**result, "status": "insufficient_background"}
    outputs = result["outputs"]
    reserved = [np.asarray(b) for row in controls.values() for b in row["footprint_m"]]
    for mask in _patches(capture, stable, exposure, stop):
        palette = _colors(capture, mask, exposure, stop, tolerance)
        box = capture.face.rectangle(mask)[:, capture.face.side]
        shape = {"bounds_m": box.tolist(), "cells": int(mask.sum())}
        # The exported indicator is a rectangular plate. A thin shadow along
        # two edges of a control cannot justify filling the whole rectangle.
        height, width = np.ptp(np.argwhere(mask), axis=0) + 1
        if mask.sum() < 0.62 * height * width:
            result["rejected"].append({**shape, "reason": "sparse_output_outline"})
            continue
        if _overlap(box, reserved):
            result["rejected"].append({**shape, "reason": "overlapping_output"})
            continue
        if palette is None:
            result["rejected"].append({**shape, "reason": "unstable_appearance"})
            continue
        fit = _verify(history, palette["levels"], stop, protocol)
        if fit is None:
            result["rejected"].append({**shape, "reason": "no_unique_repeatable_rule"})
            continue
        if len(outputs) < 16:
            reserved.append(box)
            outputs[f"output_{len(outputs):02d}"] = {**shape, **palette, **fit}
    return {**result, "status": "review" if outputs else "no_association"}


def _overlap(box, reserved):
    a, b = np.asarray(box)
    return any(np.all(np.minimum(hi, b) - np.maximum(lo, a) > 1e-8) for lo, hi in reserved)


def response_plan(results, protocol):
    """The effective model and the measured levels stay together for later rechecks."""
    draft = {
        "check_start": results["check_start"],
        "outputs": {
            key: {k: v for k, v in output.items() if k not in ("fit_error", "check_error", "cells")}
            for key, output in results["outputs"].items()
        },
    }
    if protocol is not None:
        draft["protocol"] = protocol
    return draft


def compile_responses(face, controls, data, *, panel=None):
    """Recheck evidence on load. Changed strokes may invalidate an old association."""
    import roboassets as ra

    from .part_boxes import check_fields

    check_fields(data, ("check_start", "outputs"), ("protocol",))
    history = normalized_inputs(controls)
    outputs = data["outputs"]
    if not history or not isinstance(outputs, dict) or not 1 <= len(outputs) <= 16:
        raise ValueError("Use complete controls and 1 to 16 visible outputs")
    report = {"check_start": data["check_start"], "evidence": "observation", "outputs": {}}
    if "protocol" in data:
        trials = verify_trials(data["protocol"], controls)
        if data["protocol"]["check_start"] != data["check_start"]:
            raise ValueError("Inconsistent validation boundary")
        report.update(trials=trials, evidence="logged_trials")
    parts, sites = [], []
    reserved = [np.asarray(b) for row in controls.values() for b in row["footprint_m"]]
    for name, row in sorted(outputs.items()):
        check_fields(row, ("bounds_m", "initial_rgb", "active_rgb", "levels", "rule"))
        box = np.asarray(row["bounds_m"], float)
        if (
            box.shape != (2, 2)
            or not np.isfinite(box).all()
            or (box[1] - box[0] < 1e-5).any()
            or (box[0] < face.bounds[0, face.side] - 1e-8).any()
            or (box[1] > face.bounds[1, face.side] + 1e-8).any()
            or _overlap(box, reserved)
        ):
            raise ValueError("Output must occupy an unused rectangle on the selected face")
        reserved.append(box)
        for key in ("initial_rgb", "active_rgb"):
            color = row[key]
            if (
                not isinstance(color, list)
                or len(color) != 3
                or any(type(v) is not int or not 0 <= v <= 255 for v in color)
            ):
                raise ValueError("Expected three output color bytes")
        if np.linalg.norm(np.subtract(row["initial_rgb"], row["active_rgb"])) < 38:
            raise ValueError("Output needs distinct initial and active colors")
        fit = _verify(history, row["levels"], data["check_start"], data.get("protocol"))
        if fit is None or fit["rule"] != row["rule"]:
            raise ValueError("Saved response fails the motion or holdout checks")
        center = np.zeros(3)
        center[face.side] = box.mean(axis=0)
        thickness = min(0.0005, 0.02 * min(box[1] - box[0]))
        center[face.normal] = (face.front if panel is None else panel) + face.sign * thickness / 2
        size = np.full(3, thickness)
        size[face.side] = box[1] - box[0]
        part = ra.Part(
            name, tuple(center), tuple(size), ra.Finish(tuple(row["initial_rgb"])), collision=False
        )
        parts.append(part)
        sites.append(ra.Site(name, name, ("read",), tuple(face.outward)))
        report["outputs"][name] = {
            **{k: row[k] for k in ("bounds_m", "initial_rgb", "active_rgb")},
            **fit,
        }
    return parts, sites, report


def signal_driver(controls, responses):
    """One logged momentary push can opt in to RoboAssets' standard signal circuit."""
    if responses.get("evidence") != "logged_trials":
        raise ValueError("The signal prior needs logged actuation and idle trials")
    drivers = set()
    for output in responses["outputs"].values():
        rule = Response(**output["rule"])
        if rule.kind == "level" and (rule.high, rule.low) == (0.65, 0.25):
            key = rule.inputs[0]
            if controls[key]["kind"] == "push":
                drivers.add(key)
    if len(drivers) != 1:
        raise ValueError(
            "The signal prior needs one unambiguous momentary push with a matching threshold"
        )
    return drivers.pop()

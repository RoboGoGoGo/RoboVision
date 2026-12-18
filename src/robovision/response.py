"""Small, inspectable response models with chronological holdout checks."""

from dataclasses import asdict, dataclass
from itertools import permutations

import numpy as np


@dataclass(frozen=True)
class Response:
    """Normalized joint inputs and one visible output relative to its starting state."""

    kind: str
    inputs: tuple
    high: float = 0.65
    low: float = 0.25
    lag_frames: int = 0
    exponent: float = 1.0

    def __post_init__(self):
        if self.kind not in ("level", "toggle", "proportional", "set_reset"):
            raise ValueError("Unknown response type")
        if (
            not isinstance(self.inputs, (list, tuple))
            or len(self.inputs) != (2 if self.kind == "set_reset" else 1)
            or not all(isinstance(n, str) and n for n in self.inputs)
            or len(set(self.inputs)) != len(self.inputs)
        ):
            raise ValueError("Use one input or an ordered set/reset pair")
        object.__setattr__(self, "inputs", tuple(self.inputs))
        if (
            type(self.exponent) not in (float, int)
            or not 0.5 <= self.exponent <= 2
            or (self.kind != "proportional" and self.exponent != 1)
        ):
            raise ValueError("Invalid display exponent")
        if (
            type(self.lag_frames) is not int
            or not 0 <= self.lag_frames <= 3
            or any(type(x) not in (int, float) for x in (self.high, self.low))
            or not 0 <= self.low < self.high <= 1
        ):
            raise ValueError("Invalid hysteresis or frame delay")

    def to_dict(self):
        spec = {**asdict(self), "inputs": list(self.inputs)}
        if self.exponent == 1:
            del spec["exponent"]
        return spec

    def run(self, positions):
        """Replay normalized joint histories, including memory and frame delay."""
        series = np.asarray([positions[key] for key in self.inputs], float)
        if series.ndim != 2 or not series.shape[1] or not np.all((series >= 0) & (series <= 1)):
            raise ValueError("Expected complete normalized input histories")
        if self.kind == "proportional":
            signal = series[0] ** self.exponent
        else:
            gates = _high(series, self.high, self.low)
            if self.kind == "level":
                signal = gates[0].astype(float)
            else:
                rise = gates & ~np.pad(gates[:, :-1], ((0, 0), (1, 0)))
                if self.kind == "toggle":
                    signal = (np.cumsum(rise[0]) % 2).astype(float)
                else:
                    # Simultaneous commands reset the state.
                    indices = np.arange(1, series.shape[1] + 1)
                    last = np.maximum.accumulate(rise * indices, axis=1)
                    signal = (last[0] > last[1]).astype(float)
        return np.pad(signal, (self.lag_frames, 0))[: len(signal)]


def _high(series, high, low):
    tick = np.arange(1, series.shape[-1] + 1)
    on = np.maximum.accumulate((series >= high) * tick, axis=-1)
    off = np.maximum.accumulate((series <= low) * tick, axis=-1)
    return on > off


def _activations(q):
    active = _high(q, 0.8, 0.2)
    return np.flatnonzero(active & ~np.r_[False, active[:-1]])


def _error(values, prediction):
    # A mostly dark light must not score well just by staying dark.
    difference = abs(prediction - values)
    active = values > 0.35
    if min(active.sum(), (~active).sum()) < 2:
        return float("inf")
    return float(0.5 * (difference[active].mean() + difference[~active].mean()))


def _models(eligible):
    for name in eligible:
        # Display brightness can have a different transfer curve from the
        # mechanical coordinate. Compare a small fixed family on fit data.
        for power in (1.0, 0.85, 1.2, 0.7, 1.5, 0.5, 2.0):
            yield Response("proportional", (name,), exponent=power)
        for high, low in ((0.65, 0.25), (0.5, 0.45), (0.8, 0.2), (0.8, 0.65)):
            for kind in ("level", "toggle"):
                yield Response(kind, (name,), high, low)
    for inputs in permutations(eligible, 2):
        yield Response("set_reset", inputs)


def fit_response(histories, values, *, check_start):
    """Select on earlier repetitions. Later transitions can only reject the winner."""
    values = np.asarray(values, float)
    if values.ndim != 1 or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Use a normalized visible response timeline")
    if type(check_start) is not int or not 0 < check_start < len(values):
        raise ValueError("Choose a validation boundary within the timeline")
    if values[0] > 0.15 or not histories:
        return None
    eligible = []
    for name, q in histories.items():
        q = np.asarray(q, float)
        if q.shape != values.shape:
            raise ValueError("Use a shared timeline for all controls and outputs")
        if not np.all((q >= 0) & (q <= 1)) or q[0] > 0.15:
            # A gap can conceal an extra press or an unlogged competing action.
            return None
        events = _activations(q)
        if (events < check_start).sum() >= 2:
            eligible.append(name)
    train = slice(None, check_start)
    check = slice(check_start, None)
    scores = {}
    intermediate = np.count_nonzero((values[train] > 0.12) & (values[train] < 0.88))
    for base in _models(eligible):
        if base.exponent != 1 and intermediate < 4:
            continue
        y = base.run(histories)
        for delay in range(4):
            pred = np.pad(y, (delay, 0))[: len(y)]
            score = _error(values[train], pred[train])
            key = base.kind, base.inputs
            if key not in scores or score < scores[key][0]:
                scores[key] = (
                    score,
                    Response(base.kind, base.inputs, base.high, base.low, delay, base.exponent),
                    pred,
                )
    if not scores:
        return None
    ranked = sorted(scores.values(), key=lambda row: row[0])
    fit, model, prediction = ranked[0]
    if fit > 0.08 or (len(ranked) > 1 and ranked[1][0] - fit < 0.08):
        return None
    test = _error(values[check], prediction[check])
    if test > 0.1:
        return None
    # All drivers must be distinguishable from every other observed control
    # on both sides of the split. Correlated simultaneous actions are ambiguous.
    for target in model.inputs:
        q = np.asarray(histories[target])
        if not np.any(_activations(q) >= check_start):
            return None
        for key, other in histories.items():
            if key == target:
                continue
            delta = abs(q - np.asarray(other))
            if any(np.count_nonzero(delta[part] > 0.25) < 2 for part in (train, check)):
                return None
    return {"rule": model.to_dict(), "fit_error": fit, "check_error": test}


def normalized_inputs(controls):
    """Replayable parts/2 coordinates, in fractions of the observed travel."""
    history = {}
    for key, row in controls.items():
        values = np.asarray(row["positions"], float)
        if (
            values.ndim != 1
            or not np.isfinite(values).all()
            or not len(values)
            or values.max() <= 0
        ):
            return None
        history[key] = values / values.max()
    return history


def _target(controls, point):
    if point is None:
        return None
    point = np.asarray(point, float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("Use two local face coordinates in metres or null")
    matches = []
    for name, row in controls.items():
        if row["kind"] == "dial":
            box = np.asarray(row["footprint_m"][0])
            match = np.linalg.norm(point - box.mean(axis=0)) <= row["dial"]["radius_m"]
        else:
            match = any(
                np.all((lo <= point) & (point <= hi)) for lo, hi in np.asarray(row["footprint_m"])
            )
        if match:
            matches.append(name)
    if len(matches) != 1:
        raise ValueError("Actuation point must select exactly one observed control")
    return matches[0]


def verify_trials(protocol, controls):
    """Compare logged, isolated interventions and quiet windows with the observed inputs.

    Trial intervals index the analyzed sequence and exclude the stop frame.
    """
    from .part_boxes import check_fields

    check_fields(protocol, ("check_start", "trials"))
    start = protocol["check_start"]
    trials = protocol["trials"]
    history = normalized_inputs(controls)
    if not history:
        raise ValueError("Logged trials require complete motion tracks")
    n = len(next(iter(history.values())))
    if type(start) is not int or not 0 < start < n or not isinstance(trials, list):
        raise ValueError("Use a chronological trial list and an interior check_start")
    quiet = [0, 0]
    counts = {key: [0, 0] for key in history}
    assigned = np.zeros(n, bool)
    end = 0
    for row in trials:
        check_fields(row, ("start", "stop", "target_m"))
        i, j = row["start"], row["stop"]
        if (
            type(i) is not int
            or type(j) is not int
            or not end <= i < j <= n
            or j - i < 4
            or i < start < j
        ):
            raise ValueError("Use disjoint chronological trials within fit or check")
        target = _target(controls, row["target_m"])
        split = int(i >= start)
        for name, trace in history.items():
            q = trace[i:j]
            if name == target:
                if q[0] > 0.2 or q[-1] > 0.2 or len(_activations(q)) != 1:
                    raise ValueError("Each logged actuation needs one complete stroke")
                counts[name][split] += 1
            elif np.max(q) > 0.2:
                raise ValueError("Unexpected control motion in a logged trial")
        if target is None:
            quiet[split] += 1
        assigned[i:j] = True
        end = j
    if not all(quiet):
        raise ValueError("Include an idle trial in both fit and check")
    if any(np.any(trace[~assigned] > 0.2) for trace in history.values()):
        raise ValueError("Unlogged control motion outside trial windows")
    return {"idle": quiet, "actions": counts}

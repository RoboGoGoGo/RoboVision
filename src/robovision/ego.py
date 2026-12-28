"""Mine a continuous hand–object carry and map its image path to a proxy tabletop."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .graph import build_graph
from .recording import Recording


def carry(recording):
    """Choose one sustained displacement per take, even when two hands touch the object."""
    take = Recording.load(recording)
    if take.data["kind"] != "action":
        raise ValueError("Expected a stabilized action recording")
    graph = build_graph(take).data
    selected = select(graph, take.data["size"])
    return {"recording": take.id, **selected}


def select(graph, size):
    candidates = []
    for event in graph["events"]:
        if event["event"] != "carry_candidate" or event["evidence"] != "stabilized_px":
            continue
        hand, obj = event["subject"], event["object"]
        if graph["nodes"][hand]["label"].lower().split()[-1] != "hand":
            continue
        rows = [
            s for s in graph["states"] if event["start_frame"] <= s["frame"] <= event["end_frame"]
        ]
        if len(rows) < 8 or len({s["stabilization"]["segment"] for s in rows}) != 1:
            continue
        if any(s["observations"][key].get("recovered") for s in rows for key in (hand, obj)):
            continue
        points = np.array([s["observations"][obj]["stabilized_px"] for s in rows], float)
        times = np.array([s["time_s"] for s in rows])
        duration = times[-1] - times[0]
        if duration < 0.5 or np.diff(times).max() > 0.2 or not np.isfinite(points).all():
            continue
        displacement = np.linalg.norm(points[-1] - points[0])
        if displacement < 0.1 * min(size) or np.linalg.norm(
            np.diff(points, axis=0), axis=1
        ).max() > 0.2 * min(size):
            continue
        candidates.append(
            (
                duration * displacement,
                {
                    "event": event,
                    "label": graph["nodes"][obj]["label"],
                    "frames": [s["frame"] for s in rows],
                    "times_s": times.tolist(),
                    "object_stabilized_px": points.tolist(),
                },
            )
        )
    if not candidates:
        raise ValueError(
            "No sustained stabilized hand carry. Use record --interactions --stabilize"
        )
    return max(candidates, key=lambda x: x[0])[1]


def tabletop(source):
    """A virtual top view. Preserve the bend and time fractions, assume scale and orientation."""
    t = np.asarray(source["times_s"])
    points = np.asarray(source["object_stabilized_px"], float)
    sample = np.linspace(t[0], t[-1], 7)
    smooth = gaussian_filter1d(points, 1, axis=0, mode="nearest")
    xy = -np.stack([np.interp(sample, t, col) for col in smooth.T[::-1]], axis=1)
    span = np.linalg.norm(xy - xy[0], axis=1).max()
    if not span > 0 or np.linalg.norm(xy[-1] - xy[0]) < 0.45 * span:
        raise ValueError("Carry returns too close to its start")
    return (xy - (xy[0] + xy[-1]) / 2) * (0.18 / span) + [0.45, 0]

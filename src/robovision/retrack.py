"""Reassociate saved RGB masks without rerunning a detector."""

from collections import Counter, defaultdict
from io import BytesIO

import numpy as np
from PIL import Image

from .recording import Recording, _digest, encode, publish
from .registration import Frame
from .segment import Instance
from .stabilization import Stabilizer
from .tracking import assign
from .video import Keyframe


def _samples(take):
    for row in take.data["frames"]:
        with Image.open(BytesIO(take.read(row["rgb"]))) as image:
            frame = Frame.capture(image)
        items = []
        for obs in row["objects"].values():
            with Image.open(BytesIO(take.read(obs["mask"]))) as mask:
                items.append(
                    Instance(obs["label"], obs["score"], np.asarray(mask.convert("L")) > 0)
                )
        yield Keyframe(row["frame"], frame, 0.0, 1.0), items


def retrack(recording, output, *, max_gap=4, stabilize=False):
    """Preserve time and payloads. Assign fresh IDs to unbound action observations."""
    take = Recording.load(recording)
    if take.data["kind"] != "action" or "scene.json" in take.data["sha256"]:
        raise ValueError("Retracking requires an action recording without a bound scene")
    if any("mask" not in v or "q" in v for r in take.data["frames"] for v in r["objects"].values()):
        raise ValueError("Supply only unbound mask tracks")
    if stabilize and (take.data.get("calibration") or {}).get("fixed_camera"):
        raise ValueError("Cannot stabilize a fixed-camera take")
    tracker = Stabilizer() if stabilize else None
    votes = defaultdict(Counter)
    frames = []
    files = {}
    with publish(output) as root:
        (root / "frames").mkdir()

        def copy(name, dest):
            payload = take.read(name)
            (root / dest).write_bytes(payload)
            files[dest] = _digest(payload)
            return dest

        stream = assign(_samples(take), max_gap=max_gap, dynamic=True, stabilizer=tracker)
        for row, (view, matches) in zip(take.data["frames"], stream, strict=True):
            base = f"frames/{view.index:08d}"
            updated = {**row, "objects": {}, "rgb": copy(row["rgb"], base + ".png")}
            if "depth_m" in row:
                updated["depth_m"] = copy(row["depth_m"], base + ".npy")
            updated.pop("stabilization", None)
            if tracker:
                updated["stabilization"] = tracker.report
            for (old, obs), (name, item, recovered) in zip(
                row["objects"].items(), matches, strict=True
            ):
                current = {
                    **obs,
                    "recovered": recovered,
                    "source_track": old,
                    "mask": copy(obs["mask"], base + "_" + name + ".png"),
                }
                current.pop("stabilized_px", None)
                if tracker:
                    current["stabilized_px"] = tracker.center(obs["center_px"]).tolist()
                updated["objects"][name] = current
                votes[name][item.label] += 1
            frames.append(updated)
        doc = {
            **take.data,
            "frames": frames,
            "sha256": files,
            "source_recording": take.id,
            "entities": {k: {"label": v.most_common(1)[0][0]} for k, v in votes.items()},
        }
        (root / "recording.json").write_bytes(encode(doc) + b"\n")
        result = Recording.load(root)
    return {
        "recording": result.id,
        "frames": len(frames),
        "entities": len(votes),
        "recoveries": sum(o["recovered"] for r in frames for o in r["objects"].values()),
        "resets": sum(r.get("stabilization", {}).get("status") == "reset" for r in frames),
    }

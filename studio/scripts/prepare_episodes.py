"""Index a local LeRobot v3 dataset for Studio without copying any videos."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from robovision import LeRobotSource


def write(path, payload):
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        out.write(payload)
    Path(out.name).replace(path)


def prepare(directory):
    source = LeRobotSource(directory)
    dest = source.root / ".robovision"
    if dest.is_symlink():
        raise ValueError("Use a local .robovision directory")
    dest.mkdir(exist_ok=True)
    manifest = {
        "schema": "robovision/studio-episodes/1",
        "action_names": source.action_names,
        "state_names": source.state_names,
        "fps": source.fps,
        "episodes": [],
    }
    for i in source.episodes:
        ep = source.episode(i)
        streams = []
        for name in source.cameras:
            prefix = f"videos/{name}/"
            path = source._shard(ep._row, name)
            start = ep._row[prefix + "from_timestamp"]
            stop = ep._row[prefix + "to_timestamp"]
            if abs((stop - start) * source.fps - ep.length) > 0.02:
                raise ValueError(f"Video timestamps disagree at episode {i}")
            streams.append(
                {
                    "name": name,
                    "file": path.relative_to(source.root).as_posix(),
                    "start": start,
                    "stop": stop,
                }
            )
        first = next(ep.frames(source.cameras[0]))[source.cameras[0]]
        height, width = first.shape[:2]
        small = cv2.resize(first, (240, round(240 * height / width)), interpolation=cv2.INTER_AREA)
        ok, image = cv2.imencode(
            ".webp", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_WEBP_QUALITY, 75]
        )
        if not ok:
            raise ValueError("Could not encode the episode preview")
        write(dest / f"{i}.webp", image.tobytes())
        steps = ep.length
        signals = {"states": ep.states.tolist(), "actions": ep.actions[: steps - 1].tolist()}
        payload = json.dumps(signals, separators=(",", ":"), allow_nan=False).encode()
        write(dest / f"{i}.json.gz", gzip.compress(payload, compresslevel=5, mtime=0))
        row = {"index": i, "instruction": ep.instruction, "steps": steps, "streams": streams}
        manifest["episodes"].append(row)
    write(
        dest / "index.json", json.dumps(manifest, allow_nan=False, separators=(",", ":")).encode()
    )
    print(f"Indexed {len(source.episodes)} episodes from {len(source.cameras)} cameras")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory)

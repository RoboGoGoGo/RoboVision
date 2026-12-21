"""Serve local Studio physics commands over the parent process's private pipes."""

import json
import re
import sys
from pathlib import Path

from .serve import Sessions


def load_export(root, key):
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", key):
        raise ValueError("Invalid assembly name")
    path = (root / key / "physics.json").resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Invalid local export")
    return json.loads(path.read_text())


def main():
    root = Path("studio/public/.local")
    sessions = Sessions(lambda key: load_export(root, key))
    for line in sys.stdin:
        try:
            command = json.loads(line)
            if isinstance(command, dict) and command.get("action") == "release_scan":
                from ..hybrid_physics import release

                poses = release(command)
            else:
                poses = sessions.run(command["room"], command)
            response = json.dumps(poses, allow_nan=False)
        except (TypeError, KeyError, ValueError, OverflowError, FloatingPointError, OSError):
            response = "false"
        print(response, flush=True)


if __name__ == "__main__":
    main()

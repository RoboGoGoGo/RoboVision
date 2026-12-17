"""Time face visibility and full masked atlas assembly on the supplied carton."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from robovision.fusion import fuse_manifest
from robovision.texture import bake
from robovision.visibility import select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    scan = fuse_manifest(Path(__file__).parent / "images/carton/views.json")
    owners = []
    for device in dict.fromkeys(["cpu", args.device]):
        scan.fusion["device"] = device
        times = []
        for _ in range(7):
            start = perf_counter()
            owner, gain, backend = select(scan, device)
            half = perf_counter()
            mesh, coverage = bake(scan)
            times.append([half - start, perf_counter() - half])
        owners.append(owner)
        print(
            backend,
            len(mesh.faces),
            "faces, visibility and full bake ms",
            np.median(times[2:], axis=0) * 1000,
            "coverage",
            coverage,
            "gains",
            gain,
        )
    if len(owners) > 1:
        print("assignment agreement", np.mean(owners[0] == owners[1]))


if __name__ == "__main__":
    main()

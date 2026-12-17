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
    parser.add_argument("--texture", default="local", choices=["local", "patches"])
    parser.add_argument(
        "--keep-tiles", action="store_true", help="Time full source tiles including unused texels"
    )
    args = parser.parse_args()
    patches = args.texture == "patches"
    scan = fuse_manifest(Path(__file__).parent / "images/carton/views.json")
    owners = []
    for device in dict.fromkeys(["cpu", args.device]):
        scan.fusion["device"] = device
        times = []
        for _ in range(7):
            start = perf_counter()
            owner, gain, backend = select(scan, device, patches=patches)
            half = perf_counter()
            stats = {}
            mesh, coverage = bake(scan, patches=patches, stats=stats, compact=not args.keep_tiles)
            times.append([half - start, perf_counter() - half])
        owners.append(owner)
        if "seams" in stats:
            print(
                "seams",
                stats["initial_seams"],
                "to",
                stats["seams"],
                "of",
                stats["observed_edges"],
                "observed edges",
            )
        print(
            backend,
            len(mesh.faces),
            "faces,",
            stats["selection"],
            "source selection and full bake ms",
            np.median(times[2:], axis=0) * 1000,
            "coverage",
            coverage,
            "gains",
            gain,
        )
    full = scan.node("carton", (0, 0, 0), texture=args.texture, compact=False)
    small = scan.node("carton", (0, 0, 0), texture=args.texture)
    print("GLB bytes, full and compact", len(full.visual), len(small.visual))
    if full.record != small.record:
        raise ValueError("Compaction changed the physics record")
    if len(owners) > 1:
        print("assignment agreement", np.mean(owners[0] == owners[1]))


if __name__ == "__main__":
    main()

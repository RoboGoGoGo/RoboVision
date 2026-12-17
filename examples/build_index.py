"""Compile the visual and semantic descriptors from index views only."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import roboassets as ra
from angles import VIEWS

from robovision.image import descriptors, isolate
from robovision.neural import MobileNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    names = sorted(ra.REFERENCES)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "metadata"
        ra.ggg.build_catalog(path, ((n, ra.reference(n)) for n in names))
        with ra.ggg.Catalog(path) as catalog:
            metadata = json.dumps([catalog.describe(n) for n in names], separators=(",", ":"))
    net = MobileNet(args.device)
    masks, contrast, features = [], [], []
    for i in range(0, len(names), 8):
        squares = [
            isolate(args.directory / "index" / n / f"{a}_{e}.png").square()
            for n in names[i : i + 8]
            for a, e in VIEWS
        ]
        m, c = descriptors(squares)
        masks.append(m)
        contrast.append(c)
        features.append(net(squares))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        args.output,
        names=names,
        metadata=metadata,
        views=VIEWS,
        masks=np.concatenate(masks),
        contrast=np.concatenate(contrast),
        neural=np.concatenate(features).astype(np.float16),
    )
    print(f"Indexed {len(names)} objects with {len(VIEWS)} views each")


if __name__ == "__main__":
    main()

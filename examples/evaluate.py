"""Evaluate unseen views of known objects, with or without the reference mask."""

import argparse
from pathlib import Path

from angles import TEST
from PIL import Image

from robovision.image import isolate
from robovision.search import Matcher


def subject(path, background):
    if not background:
        return isolate(path)
    with Image.open(path) as rgba:
        rgb = Image.new("RGB", rgba.size, background)
        rgb.paste(rgba, mask=rgba.getchannel("A"))
    return isolate(rgb)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--encoder", choices=("shape", "mobilenet"), default="shape")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--background", help="Replace alpha with a solid CSS color")
    args = parser.parse_args()
    matcher = Matcher(args.encoder, device=args.device)
    paths = sorted((args.directory / "test").glob("*/*.png"))
    if {(p.parent.name, p.stem) for p in paths} != {
        (n, f"{a}_{e}") for n in matcher.names for a, e in TEST
    }:
        raise ValueError("Render all test identities first")
    top1 = top5 = failed = 0
    for i in range(0, len(paths), 32):
        batch = []
        labels = []
        for path in paths[i : i + 32]:
            try:
                batch.append(subject(path, args.background))
            except ValueError:
                failed += 1
                continue
            labels.append(path.parent.name)
        for label, hits in zip(labels, matcher.rank_batch(batch), strict=True):
            top1 += hits[0].name == label
            top5 += any(h.name == label for h in hits)
    print(
        f"{args.encoder} {args.background or 'alpha'}: {len(paths)} views, "
        f"top-1 {top1} ({top1 / len(paths):.1%}), top-5 {top5} ({top5 / len(paths):.1%}), "
        f"failed isolation {failed}",
        flush=True,
    )


if __name__ == "__main__":
    main()

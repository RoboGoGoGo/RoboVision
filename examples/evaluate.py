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
    parser.add_argument("--paired", action="store_true", help="Fuse both held-out views per design")
    args = parser.parse_args()
    matcher = Matcher(args.encoder, device=args.device)
    paths = sorted((args.directory / "test").glob("*/*.png"))
    if {(p.parent.name, p.stem) for p in paths} != {
        (n, f"{a}_{e}") for n in matcher.names for a, e in TEST
    }:
        raise ValueError("Render all test identities first")
    top1 = top5 = failed = 0
    count = len(matcher.names) if args.paired else len(paths)
    size = len(TEST) if args.paired else 32
    for i in range(0, len(paths), size):
        batch = []
        labels = []
        for path in paths[i : i + size]:
            try:
                batch.append(subject(path, args.background))
            except ValueError:
                failed += 1
                continue
            labels.append(path.parent.name)
        if args.paired:
            if len(batch) != len(TEST):
                continue
            if len(set(labels)) != 1:
                raise ValueError("Paired views must show the same identity")
            labels = labels[:1]
            rankings = [matcher.rank_views(batch)]
        else:
            rankings = matcher.rank_batch(batch)
        for label, hits in zip(labels, rankings, strict=True):
            top1 += hits[0].name == label
            top5 += any(h.name == label for h in hits)
    print(
        f"{args.encoder} {args.background or 'alpha'}: {len(paths)} views, {count} queries, "
        f"top-1 {top1} ({top1 / count:.1%}), top-5 {top5} ({top5 / count:.1%}), "
        f"failed isolation {failed}",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Cache raw first-frame masks and monocular predictions before any 3D processing."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from evaluate_real import photo
from PIL import Image

import robovision as rv


def save(path, image, items, depth, key):
    masks = np.asarray([it.mask for it in items], bool).reshape(-1, image.height, image.width)
    np.savez_compressed(
        path,
        key=key,
        masks=np.packbits(masks, axis=-1),
        depth=depth,
        scores=[it.score for it in items],
        labels=[it.label for it in items],
    )


def load(path, key):
    with np.load(path, allow_pickle=False) as data:
        if str(data["key"]) != key:
            raise ValueError("Wrong source frame")
        d = data["depth"]
        masks = np.unpackbits(data["masks"], axis=-1, count=d.shape[1]).astype(bool)
        return [
            rv.Instance(str(label), float(score), mask)
            for label, score, mask in zip(data["labels"], data["scores"], masks, strict=True)
        ], d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--backend", choices=("grounded", "maskrcnn", "hybrid", "consensus"), default="hybrid"
    )
    parser.add_argument("--threshold", type=float)
    for name in ("detector", "sam", "depth"):
        parser.add_argument("--" + name + "-dir", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    detector = rv.Segmenter(
        args.backend, device=args.device, detector_dir=args.detector_dir, sam_dir=args.sam_dir
    )
    predictor = rv.IndoorDepth(device=args.device, model_dir=args.depth_dir)
    with ZipFile(args.archive) as z:
        for file in sorted(f for f in z.namelist() if f.endswith("/scene_camera.json")):
            root = file.rsplit("/", 1)[0]
            key = min(json.loads(z.read(file)), key=int)
            name = f"{root}/rgb/{int(key):06d}.png"
            image = photo(z, name).convert("RGB")
            if args.archive.name == "hope_val_realsense.zip":
                image = image.resize((960, 540), Image.Resampling.LANCZOS)
            items = detector(image, threshold=args.threshold)
            depth = predictor(image)
            save(args.output / f"{Path(root).name}.npz", image, items, depth, name)
            print(root, len(items), flush=True)


if __name__ == "__main__":
    main()

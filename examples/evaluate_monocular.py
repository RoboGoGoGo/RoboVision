"""One unmasked indoor RGB frame per real YCB-V scene. No depth input to the model."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from evaluate_real import photo

from robovision.monocular import IndoorDepth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    predictor = IndoorDepth(device=args.device, model_dir=args.model_dir)
    rows = []
    with ZipFile(args.directory / "ycbv_test_bop19.zip") as z:
        for path in sorted(n for n in z.namelist() if n.endswith("/scene_camera.json")):
            scene = path.split("/")[1]
            cameras = json.loads(z.read(path))
            idx = min(cameras, key=int)
            name = f"{int(idx):06d}.png"
            frame = photo(z, f"test/{scene}/rgb/{name}")
            predicted = predictor(frame)
            actual = (
                np.asarray(photo(z, f"test/{scene}/depth/{name}"))
                * cameras[idx]["depth_scale"]
                * 0.001
            )
            valid = (actual > 0.1) & (actual <= 5)
            estimate = predicted[valid]
            gt = actual[valid]
            scale = np.median(gt) / np.median(estimate)
            row = {
                "scene": scene,
                "frame": name,
                "abs_rel": float(np.mean(abs(estimate / gt - 1))),
                "aligned_abs_rel": float(np.mean(abs(estimate * scale / gt - 1))),
                "median_scale": float(scale),
            }
            rows.append(row)
            np.save(args.directory / f"mono-{scene}.npy", predicted)
    (args.directory / "mono.json").write_text(json.dumps(rows, indent=2))
    print(
        len(rows),
        "frames",
        {
            k: float(np.mean([r[k] for r in rows]))
            for k in ("abs_rel", "aligned_abs_rel", "median_scale")
        },
    )


if __name__ == "__main__":
    main()

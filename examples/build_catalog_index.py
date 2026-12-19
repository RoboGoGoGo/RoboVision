"""Build a local visual index with one default preset per RoboAssets design."""

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import roboassets as ra
from angles import VIEWS

from robovision.catalog import SCHEMA, catalog_model, features
from robovision.image import isolate

_renderer = None


def render_design(name):
    import robographics as rg
    from render_views import render

    global _renderer
    if _renderer is None:
        _renderer = rg.Renderer(160, 160, shadow_size=128)
    return render(_renderer, catalog_model(name), VIEWS)


def describe_design(name):
    return [features(isolate(image)) for image in render_design(name)]


def build(output, workers, clip_dir=None, device="cpu"):
    designs = sorted(ra.designs(), key=lambda d: d.default_id)
    names = [d.default_id for d in designs]
    with ProcessPoolExecutor(workers) as pool:
        rows = []
        for i, group in enumerate(pool.map(describe_design, names), 1):
            if len(group) != len(VIEWS):
                raise ValueError(f"Incomplete views for {names[i - 1]}")
            rows.extend(group)
            if i % 500 == 0:
                print(f"Indexed {i}/{len(names)} designs", flush=True)
    masks, contrast, colors = map(np.stack, zip(*rows, strict=True))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "metadata"
        ra.ggg.build_catalog(path, ((n, catalog_model(n)) for n in names))
        with ra.ggg.Catalog(path) as catalog:
            metadata = [catalog.describe(n) for n in names]
    for design, meta in zip(designs, metadata, strict=True):
        meta["design"] = design.key
        meta["size_m"] = np.ptp(catalog_model(design.default_id).bounds, axis=0).tolist()
    extra = {}
    if clip_dir is not None:
        from robovision.recognition import ClipEncoder

        encoder = ClipEncoder(model_dir=clip_dir, device=device)
        # Stock widths describe variants, not the visual category.
        labels = [re.sub(r"_\d+mm$", "", n).replace("_", " ") for n in names]
        labels = [re.sub(r"\btin$", "can", label) for label in labels]
        extra["clip_text"] = encoder.encode_text(labels).cpu().numpy().astype(np.float16)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "catalog.npz"
        np.savez_compressed(
            target,
            schema=SCHEMA,
            names=names,
            metadata=json.dumps(metadata, separators=(",", ":")),
            views=VIEWS,
            masks=masks,
            contrast=contrast.astype(np.float16),
            colors=colors.astype(np.float16),
            **extra,
        )
        target.replace(output)
    print(
        f"Indexed {len(names)} designs, {len({d.family for d in designs})} families, "
        f"{len(rows)} views in {output}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--clip-dir", type=Path, help="Local CLIP ViT-B/32 checkpoint")
    parser.add_argument("--device", default="cpu", help="Device for optional CLIP text encoding")
    args = parser.parse_args()
    build(**vars(args))

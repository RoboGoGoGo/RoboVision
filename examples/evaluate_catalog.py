"""Compare local retrieval modes on pre-segmented product crops and optional recorded tracks."""

import argparse
import base64
import json
from hashlib import sha256
from html import escape
from pathlib import Path
from time import perf_counter

import numpy as np
import roboassets as ra
import robographics as rg
from render_views import render

import robovision as rv
from robovision.catalog import catalog_model
from robovision.recording import publish

# Category-level alternatives, used only for scoring. Two crops show the same sugar box.
TARGETS = {
    "mustard": {"mustard_squeeze_bottle", "oval_mustard_squeeze_bottle", "mustard_flip_cap_bottle"},
    "soup": {"soup_tin", "tomato_soup_tin"},
    "tuna": {"tuna_tin"},
    "jelly": {"gelatin_box", "jelly_box"},
    "crackers": {"crackers", "cracker_box"},
    "sugar": {"sugar_box"},
    "depth-sugar": {"sugar_box"},
    "cleaner": {"cleaner_bottle", "bleach_bottle", "surface_cleaner_bottle"},
    "steel": {"travel_flask", "vacuum_flask_76mm", "thermal_carafe_76mm", "sports_flask_76mm"},
}


def score(hits, expected):
    names = [h.name for h in hits]
    return {"top5": names, "rank": next((i for i, n in enumerate(names, 1) if n in expected), None)}


def check(root, matcher, source, size, renderer, steps):
    # Deliberately test the first suggestion, even if its category is wrong.
    fit = rv.fit(source, matcher=matcher, accept_best=True, size_m=size)
    fit.save(root / "candidate.ggg")
    hit = fit.matches[0]
    model = fit.asset
    view = next(render(renderer, model, [(hit.azimuth, hit.elevation)]))
    view.save(root / "candidate.png")
    a, b = [np.asarray(rv.isolate(im).square())[:, :, 3] >= 128 for im in (source, view)]
    node = rv.Node.aligned("object", hit.name, fit.ggg, (0, 0, 0))
    scene = rv.Scene(rv.Camera((500, 500, 223, 223), (0, -1, 0), 0.7), (node,))
    edges = np.ptp(model.bounds, axis=0)
    return {
        "candidate": hit.name,
        "normalized_mask_iou": float((a & b).sum() / (a | b).sum()),
        "size_m": edges.tolist(),
        "mean_relative_edge_difference": (
            float(np.abs(np.sort(edges) / np.sort(size) - 1).mean()) if size else None
        ),
        "validation": rv.validate(scene, steps=steps),
    }


def comparison(products, root, results):
    """Keep the source and candidate together in a self-contained local report."""

    def image(path, mime):
        data = base64.b64encode(path.read_bytes()).decode()
        return f'<img alt="{path.stem}" src="data:image/{mime};base64,{data}">'

    rows = []
    for name, row in results.items():
        mode = "clip_size" if "clip_size" in row else "clip"
        label = "Product type matched" if row[mode]["rank"] == 1 else "Wrong product type"
        color = "ok" if row[mode]["rank"] == 1 else "miss"
        choices = "".join(f"<li>{escape(n)}</li>" for n in row[mode]["top5"])
        source = image(products / name / "source.webp", "webp")
        candidate = image(root / name / "candidate.png", "png")
        evidence = "RGB + prior size estimate" if mode == "clip_size" else "RGB only"
        rows.append(f"""
          <article><header><b>{name.replace("-", " ").title()}</b>
          <strong class="{color}">{label}</strong></header>
          <div><figure>{source}<figcaption>Masked photo</figcaption></figure>
          <figure>{candidate}<figcaption>First suggestion</figcaption></figure></div>
          <h3>{escape(row["candidate"])}</h3>
          <p>{evidence} · Normalized mask IoU {row["normalized_mask_iou"]:.0%}</p>
          <details><summary>Top five designs</summary><ol>{choices}</ol></details></article>""")
    page = (
        """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>RoboVision · Local catalog review</title>
    <style>
    body{background:#eff3f6;color:#193044;font:16px system-ui;max-width:1370px;margin:3% auto;padding:0 2%}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(390px,100%),1fr));gap:18px}
    article{background:white;padding:20px;border-radius:14px}
    header,div{display:flex;justify-content:space-between;gap:8px;align-items:center}
    figure{background:#f2f5f7;flex:1;margin:18px 0 0;text-align:center;padding:10px;border-radius:10px}
    img{width:100%;object-fit:contain;height:180px}
    strong,figcaption,p{font-size:14px}p,figcaption{color:#52677a}
    h3{margin-bottom:0;overflow-wrap:anywhere}summary{cursor:pointer}
    .ok{color:#186c58}.miss{color:#ad4620}
    </style><h1>RoboVision · Local catalog review</h1>
    <p>CLIP and visual matches on nine real crops, including two views of the same sugar box.
    Earlier fits supply size estimates when available. A close silhouette can still be a wrong match.</p>
    <main>"""
        + "".join(rows)
        + "</main></html>"
    )
    (root / "review.html").write_text(page, encoding="utf-8")


def studio_review(products, root, results, matcher, renderer):
    """Publish source pairs and deduplicated, inspectable alternatives for Studio."""
    assets = {}
    pairs = {}
    models = root / "designs"
    models.mkdir()
    for name, row in results.items():
        folder = products / name
        scan = (folder / "scan.json").read_bytes()
        source = (folder / "source.webp").read_bytes()
        digest = sha256(source).hexdigest()
        if json.loads(scan)["preview"]["source_sha256"] != digest:
            raise ValueError(f"Source crop changed for {name}")
        (root / name / "source.webp").write_bytes(source)
        choices = {k: v["top5"] for k, v in row.items() if isinstance(v, dict) and "top5" in v}
        for design in dict.fromkeys(n for group in choices.values() for n in group):
            if design in assets:
                continue
            model = catalog_model(design)
            ra.export(model, models / f"{design}.glb")
            (models / f"{design}.ggg").write_bytes(ra.ggg.dumps(model, inline=True))
            next(render(renderer, model, [(30, 22)])).save(models / f"{design}.webp", quality=93)
            meta = matcher.metadata[design]
            assets[design] = {
                "family": meta["family"],
                "size_m": meta["size_m"],
                "sha256": {
                    ext: sha256((models / f"{design}.{ext}").read_bytes()).hexdigest()
                    for ext in ("glb", "ggg", "webp")
                },
            }
        pairs[name] = {
            "source_sha256": digest,
            "scan_sha256": sha256(scan).hexdigest(),
            "candidate_sha256": sha256((root / name / "candidate.png").read_bytes()).hexdigest(),
            "choices": choices,
            **{
                k: row[k]
                for k in (
                    "expected",
                    "candidate",
                    "prior_fit_size_m",
                    "normalized_mask_iou",
                    "validation",
                )
            },
        }
    manifest = {
        "schema": "robovision/matches/1",
        "designs": len(matcher.names),
        "families": len({d["family"] for d in matcher.metadata.values()}),
        "assets": assets,
        "pairs": pairs,
    }
    (root / "matches.json").write_text(json.dumps(manifest, indent=2) + "\n")


def evaluate(args, root):
    fast = rv.Matcher(index=args.index)
    semantic = rv.Matcher(index=args.index, clip_dir=args.clip_dir, device=args.device)
    recordings = {}
    if args.captures:
        for path in args.captures.glob("*/video-depth/recording"):
            recording = rv.Recording.load(path)
            recordings[recording.id] = recording
    renderer = rg.Renderer(320, 320, shadow_size=256)
    results = {}
    warmup = args.products / "mustard" / "source.webp"
    fast.rank(warmup)
    semantic.rank(warmup)
    for name, expected in TARGETS.items():
        folder = args.products / name
        source = folder / "source.webp"
        report = json.loads((folder / "twin.json").read_text())
        size = (
            report["size_m"]
            if report["scale_source"] in ("depth", "supplied_longest_edge")
            else None
        )
        dest = root / name
        dest.mkdir()
        row = results[name] = {"expected": sorted(expected), "prior_fit_size_m": size}
        for key, matcher in (("visual", fast), ("clip", semantic)):
            start = perf_counter()
            hits = matcher.rank(source)
            row[key] = score(hits, expected)
            row[key]["ms"] = (perf_counter() - start) * 1000
            if size:
                row[key + "_size"] = score(matcher.rank(source, size_m=size), expected)
        if args.captures and report.get("source_recording"):
            recording = recordings[report["source_recording"]]
            hits = semantic.rank_track(recording, report["source_track"])
            row["track"] = score(hits, expected)
        row.update(check(dest, semantic, source, size, renderer, args.steps))
        print(name, row["candidate"], row["validation"]["ok"], flush=True)
    summary = {}
    for mode in ("visual", "clip", "visual_size", "clip_size", "track"):
        rows = [r[mode] for r in results.values() if mode in r]
        if rows:
            summary[mode] = {
                "count": len(rows),
                "top1": sum(r["rank"] == 1 for r in rows),
                "top5": sum(r["rank"] is not None for r in rows),
            }
            if "ms" in rows[0]:
                summary[mode]["median_ms"] = float(np.median([r["ms"] for r in rows]))
    studio_review(args.products, root, results, semantic, renderer)
    comparison(args.products, root, results)
    print(json.dumps(summary, indent=2))
    (root / "results.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("products", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--captures", type=Path, help="YCB-Video real_capture.py output")
    parser.add_argument("--clip-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=0)
    args = parser.parse_args()
    with publish(args.output) as root:
        evaluate(args, root)

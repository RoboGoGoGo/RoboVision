# Match a photo or video track to RoboAssets

The local index uses one default preset per design. RoboAssets revision `dd904b3` has 5,782 designs in 414 families. Each design has eight rendered views. A product line with five widths occupies one slot in the results. The returned name is its default preset ID. Check its dimensions before exporting.

## Build once on the server

Run from the RoboVision checkout with a working RoboGraphics renderer. For the optional semantic search, use the same local CLIP ViT-B/32 checkpoint at build and query time. The directory must contain the model, processor and tokenizer files.

```bash
python -m pip install -e '.[render,vision]'
python examples/build_catalog_index.py runs/catalog-clip.npz --workers 5 --clip-dir build/models/clip
```

Omit `--clip-dir` at both stages for a visual-only index. Only the render extra is needed to build it. Rebuild after changing the RoboAssets revision. The index stores compact features and metadata. Model geometry comes from the installed RoboAssets package. No database or hosted service is needed.

## Rank and review

```bash
robovision rank examples/images/twin/view-0.png --index runs/catalog-clip.npz \
  --clip-dir build/models/clip --limit 3
robovision rank examples/images/box/sugar.png --mask examples/images/box/mask.png \
  --index runs/catalog-clip.npz --clip-dir build/models/clip --size-m .087 .036 .176
robovision rank build/ycb14/000052/video-depth/recording --track object_004 \
  --index runs/catalog-clip.npz --clip-dir build/models/clip
```

Supply a foreground mask, transparent crop or isolated object. Use `--view` for more angles of the same item. A recording track supplies up to eight evenly spaced masked views. Its stored class label never enters the search. Use `--family bottles`, `--motion free` or `--query` only when those constraints are known independently.

The visual score combines silhouette, coarse contrast and foreground hue and brightness. CLIP compares the masked image to cached descriptions derived from design names. With CLIP enabled, the semantic cosine gets 75% weight and the visual score gets 25%. Each view selects its own nearest camera per design before averaging. The optional size penalty compares sorted edge lengths in metres, allowing objects to lie on their sides. It assumes the default preset represents the object's size.

A score measures similarity. The guard for `fit --auto` was developed for the bundled references and its thresholds do not transfer to CLIP scores. Review the shortlist and use the selected ID to write a pinned GGG recipe.

```bash
robovision fit examples/images/twin/view-0.png --index runs/catalog-clip.npz \
  --reference milk_bottle --height .24 -o runs/milk.ggg
```

`--size-m` guides ranking only. `--height` scales the exported asset uniformly. For pose fitting, contact refinement and reprojection checks on supported products, see [product twins](twins.md). The full catalog search is currently separate from automatic `twin` selection.

For repeated queries, keep a matcher in memory.

```python
import robovision as rv

matcher = rv.Matcher(index="runs/catalog-clip.npz", clip_dir="build/models/clip")
hits = matcher.rank("examples/images/twin/view-0.png")
print(hits[0], matcher.metadata[hits[0].name]["size_m"])
```

## Development check on real products

The [evaluation](../examples/evaluate_catalog.py) uses nine existing real crops from YCB-Video and uCO3D, including two observations of the same sugar box. It excludes the synthetic milk bottle. The scoring lists accept similar product designs, such as a gelatin box for jelly. No product name or family is passed to the matcher. The size-assisted runs reuse estimates from earlier fits, which can already reflect shape or family assumptions. These are development results on a small, overlapping sample.

| Evidence | First choice | In top five |
|---|---:|---:|
| Visual features | 0/9 | 2/9 |
| Visual features and CLIP | 4/9 | 6/9 |
| Visual features and prior size | 3/8 | 5/8 |
| Visual features, CLIP and prior size | 6/8 | 7/8 |
| Recorded tracks with CLIP, no size | 4/7 | 6/7 |

Warm median CPU times were 6.2 ms per crop for visual features and 28.9 ms with CLIP. This includes reading an existing masked crop and excludes model startup, detection, tracking and simulation.

The report tests each first choice using CLIP and size when available. Median silhouette IoU after centering and normalizing the source and nearest rendered view was 82%. Median per-object mean relative edge difference from the eight prior fits was 7.8%. These comparisons use input evidence. They do not measure held-out pose accuracy or ground-truth dimensions. All nine candidates passed a 200-step isolated stability check, including the incorrect oat milk match for cleaner and ketchup bottle match for steel.

To reproduce with the local product pack, matching YCB-Video recordings and the physics extra installed, choose a new output directory.

```bash
OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 python examples/evaluate_catalog.py \
  runs/catalog-clip.npz runs/roboassets-0.21.0/products runs/catalog-eval \
  --clip-dir build/models/clip --captures build/ycb14 --steps 200
```

Open [Matches in RoboVision Studio](http://127.0.0.1:3020/?view=matches) to inspect each ranked design in 3D. The evaluation writes `matches.json`, paired source crops, previews and reusable GLB and GGG models under `designs/`. Studio discovers new evaluations in its configured results folders.

Open `review.html` locally for a static comparison of the source and first candidate. Each candidate folder contains a GGG recipe and render. `results.json` records alternatives, latency, silhouette and size comparisons, and the simulation checks. Keep these suggestions separate from accepted assets.

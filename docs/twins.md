# From images to editable objects

![Products viewed first in a camera, then from a different perspective](twins.webp)

The examples use RoboAssets 0.21.0. The first column starts from RoboGraphics renders. The other three use real RGB or RGB-D. A preselected category narrows the search for the steel bottle and can. The displayed text on the two packages is supplied by the example. The score measures how much the projected model and foreground overlap in the input views. Glare, brand printing and lighting can differ.

## Choose an input

From the repository root install `python -m pip install -e '.[camera,mesh]'`. Matching and building run on CPU with the pinned RoboAssets designs. Use a new destination each time.

| Input | What to supply |
| --- | --- |
| Isolated round product | One to 32 photos with transparent or plain backgrounds, or `--mask` followed by one white-on-black mask per photo. Include a broadside view and at least one higher angle. |
| Ordinary video of a bottle or can | A first-frame mask at the original resolution. Keep the whole product visible, move slowly around it and vary the elevation. |
| Closed rectangular package | Use `--longest` or `--size` with a photo or orbit video. An existing `robovision box` directory also works. Save the original with `--record` to refit the color regions and compare projections. |
| Calibrated scan | Give a recording directory and `--select` with the track name. Include measured camera motion, reliable poses and stationary object masks. Block decomposition also requires aligned metric depth. |

```bash
robovision twin bottle.mp4 --mask first.png --family bottles --height 0.256 \
  --label "milk bottle" --mark MILK --preview -o runs/from-video
robovision twin runs/recording --select object_004 --family tins \
  --label "tuna can" --mark TUNA --preview -o runs/can
robovision twin runs/recording --select object_002 --method blocks \
  --limit 6 --mass 0.32 --preview -o runs/assembly
robovision asset runs/from-video runs/can runs/assembly -o runs/library
```

The numbers and track IDs in these commands are examples. For unknown objects start without a hint. Use `--family bottles`, `flasks`, `jars`, `tins` or `pantry_boxes` when the category is known. The free-form `--label` is kept as the object label and influences ranking. The optional `--mark` prints only the text you enter on a compatible panel. There is no OCR. Use `--reference milk_bottle` to check a particular design. The reference still needs to fit. Use `--method library` to reject procedural replacements.

For a ranked list only, pass image paths or `rv.isolate(photo, mask)` objects to `rv.rank_products`.

```python
from pathlib import Path
import robovision as rv

photos = sorted(Path("examples/images/twin").glob("view-*.png"))
for choice in rv.rank_products(photos, limit=3):
    print(choice["reference"], choice["profile_iou"], choice["color_agreement"])
result = rv.export_twin(photos, "runs/three-views", preview=True)
if result["status"] == "built":
    node = rv.Node.from_scan("runs/three-views")
    print(node.label, node.place.asset.name, result["scale_source"])
```

## Select an object in clutter

The optional `vision` extra provides text and point selection. Without `--find` or `--at`, the command skips detection. On first use the models can download their pinned checkpoints. For offline operation pass `--sam-dir` with a local SlimSAM-uniform-77 directory and, for text, `--detector-dir` with a local grounding-dino-tiny directory.

```bash
python -m pip install -e '.[vision,camera,mesh]'
robovision twin examples/images/box/sugar.png --find "sugar box" \
  --longest 0.176 --intrinsics 1066.778 1067.487 312.9869 241.3109 \
  --label "sugar box" --mark SUGAR --preview -o runs/found
robovision twin examples/images/box/sugar.png --at 330 213 \
  --longest 0.176 --intrinsics 1066.778 1067.487 312.9869 241.3109 \
  --label "sugar box" --mark SUGAR --preview -o runs/clicked
robovision twin rgb_video.mp4 --find "water bottle" --family flasks \
  --label "steel bottle" --preview -o runs/found-flask
```

The phrase locates the object in each photo or the first frame of a video. If two instances match, combine `--find` and `--at X Y` to choose one. Coordinates are original pixels from the upper left. A point alone asks SlimSAM for nested parts, refines the masks using their bounding boxes and favors a high-scoring whole object. A click works with a single photo or video. If the image already contains a clean cutout at the same location and extent, its boundary can restore missing label pixels.

Inspect `mask-00.png` and the `detection` entries in `twin.json`. Each selected mask has a checksum and can be reused with `--mask`. Multiple similarly scored detections, a clipped target, a missing instance or a weak shape fit can produce a review. The prompt does not certify the design. Keep the product label, physical dimensions and printed text separate.

The two sugar box commands above achieved 87.2% and 86.7% median silhouette IoU across the other 74 YCB-Video cameras in scene 49 using `examples/evaluate_box.py`. Both use the supplied calibration and 176 mm length. The flask command on uCO3D 70-1164-44120 selected `vacuum_flask_66mm`. Comparing the saved GLB to the dataset masks on its ten fitted RGB views gave 92.2% median IoU. These masks were separate from the detections. This last comparison checks the input views only.

```bash
python examples/evaluate_product_masks.py runs/found-flask mask_video.mkv
```

## Fit one stationary bottle across a video

![A masked frame, earlier mesh, fitted steel bottle and collision profile, with five held-out comparisons](twin-orbit.webp)

Use `--orbit` when the camera moves around a stationary bottle, flask, jar or sealed tin. Include the entire object, a few overlapping side views and a change in elevation. Keep a textured background in the RGB frames. The camera model needs three or more equal-sized views. A video or a series of photos with masks works. For isolated photos taken at different times, use the default independent fits.

```bash
python -m pip install -e '.[vision,metric,mesh]'
video=build/hub/uco3d/containers_and_storage/water_bottle/70-1164-44120/rgb_video.mp4
robovision twin "$video" --find "water bottle" --label bottle --orbit --preview -o runs/orbit
robovision asset runs/orbit -o runs/bottle-library
```

For offline camera inference pass `--pose-dir` with the pinned DA3 Base directory. A supplied `--intrinsics` takes precedence over estimated focal lengths. The algorithm estimates camera poses from RGB and fits a shared center, axis and scale to the silhouette tangents. It tries both directions for the entire axis. It keeps camera rotations fixed while correcting centers and reprojects the full model, including the neck. `metrics.orbit` records parallax and translation corrections after removing a common origin and scale. Less than 8° parallax or a correction above 12% of a camera's range prevents accepting that fit.

For a substitute flask, the fitter also checks whether the observed shell and grips have similar colors. At least two side views must agree on a taper. If the new profile improves median mask IoU by at least one percentage point and fits every view, it replaces the rings and reshapes the shoulder and stopper. `profile_fit` records which views supported the change. An explicit `--reference` preserves the design. With the automatic palette, `retained_metal_finishes` distinguishes a catalog material from the measured colors. The body of the example reflects the red cloth.

The [comparison on one real clip](twin-orbit.json) uses no supplied intrinsic calibration, dimensions, masks, family or model ID for the orbit. Ten tracked views from frames 0 through 306 led to `thermal_carafe_56mm`. Its 56 mm diameter, 207 mm height and 187 g mass come from the catalog. The visual and contact model both use the fitted 33.6 mm stopper. It remains a single rigid object. Check the size, contact coefficient and mass on the real object before depending on them.

| Check | Earlier RGB mesh | Fitted bottle |
| --- | ---: | ---: |
| RGB inputs | 16 across the clip | 10 near the start |
| Visual triangles | 5,904 | 3,264 |
| Median silhouette IoU on 24 other views | 61.2% | 92.1% |
| Lowest IoU on these views | 53.9% | 89.5% |
| Cloud points within 5% of the cloud diagonal of the mesh | 69.9% | 94.9% |
| Mesh samples within the same distance of the cloud | 84.6% | 99.0% |

The two workflows use different inputs. During scoring, one similarity transform aligns each method's input cameras to the dataset cameras. The evaluator never moves the mesh to improve agreement with an object mask or cloud. It excludes the earlier scan inputs, four standard checks and fourteen development views. On the identical ten tracked masks, independent photo fits selected a dish-soap bottle and had a maximum axis error of 23.7° versus 2.6° with the joint fit, assuming the real bottle stands upright. These tests cover a development clip. They do not establish product identity, metric scale or performance on other objects.

To repeat the comparison, use the [uCO3D data and earlier RGB scan](../README.md#how-well-does-an-object-sweep-reconstruct-the-shape) and install the `render` extra. The evaluator can also check a new orbit alone by omitting `--baseline`, `--independent` and `--comparison`.

```bash
robovision twin "$video" --find "water bottle" --label bottle --preview -o runs/independent
python examples/evaluate_product_orbit.py build/hub/uco3d runs/orbit \
  --independent runs/independent --baseline build/rgb/water_bottle \
  --comparison runs/comparison.webp -o runs/orbit.json
```

## What the fit establishes

- The round product index projects the native profiles of 230 closed designs from several elevations. The matcher compares the silhouette width and the color distribution along both image axes, in both directions. Measured height or diameter and an optional label can help separate lookalikes. The scores rank compatibility and have no probability interpretation.
- A pinhole fit checks the projected parts against each mask. With ambiguous colors, three or more views spanning different apparent aspect ratios can support a **shape substitute**. The shortlist includes scores for the individual projections. A steep photo by itself can hide the difference between designs. An open vessel can look like a sealed can.
- The video tracker estimates motion on foreground pixels. It adjusts the projected boundary to nearby color edges and selects up to ten complete views. `tracking.keyframes` records the original frame numbers. The 640-pixel working resolution, skipped clipped frames and any early tracking failure are recorded. A stable fit over this prefix makes no claim about later motion.
- Calibrated tracks use multi-view tangents to estimate the dimensions, position and axis of a can, including sideways cans. When a tin fails the depth check, the fitter also tests the opposite end against the recorded views. An accepted flip is recorded as `metrics.inverted_tin`. For boxes the library search compares the three measured dimensions with 60 rigid pantry packages. Excessive stretching causes rejection. The new package frame has width, thickness and height along X, Y and Z. Its pose includes the change of frame.
- With measured depth, the fallback removes free space and uses the largest connected object supported across views. It partitions the occupied cells into up to eight non-overlapping boxes by default. The final alignment preserves shared faces. This is a rigid approximation. Thin handles, concavities and articulated parts need additional evidence.
- The fitter removes stock product lettering before applying any `--mark` text. The exported mesh keeps beveled edges, rolled rims and lid hardware. The silhouette search uses the centered profile and the final fit checks the full visual geometry.
- `--palette auto` uses the library palette for confident photo matches. For recorded objects and multi-view substitutes it samples visible parts while keeping reflective metal finishes. `observed` uses the per-part measurements more broadly. `library` keeps catalog colors where present. A supported color change across a package face or can wrap becomes a separate printed region. No source pixels are used as a texture. `--preview` additionally saves a masked source image.

### Read the output

`twin.json` reports **built** or **review**. A review directory has no usable geometry. An accepted directory contains the self-contained Z-up physical `model.ggg`, a co-registered Y-up `model.glb` with sharp edges and material maps, and `scan.json` with checksums, poses, per-view scores and physical assumptions. `robovision asset` preserves the design digest, observation label and warnings in the library. An inferred product identity is always unverified.

A single unscaled view inherits catalog dimensions. Without `--orbit`, ordinary product photos or videos have independent fits that cannot serve as a camera trajectory. The heading around a symmetric axis remains unobserved in either mode. Camera motion cannot supply robot actions. Measure the dimensions in metres, mass in kilograms and friction before relying on a contact-sensitive result. Weight estimates inherit an effective density or a volume-scaled catalog prior.

**Physical contact.** Bottles, flasks and jars use a 24-sided radial GGG solid with up to 16 bands, following the outside of the body, shoulder, neck and fixed closure. The `radial` report gives each section's height, outer radius and inner radius in metres. The native format requires positive inner radii in multi-level walls. The collider therefore has a 0.1 mm diameter recess along its axis above the solid base. Its volume is subtracted when computing mass properties. Avoid using these models for fluid simulation, fine probes, cap removal or validating a closure's strength. The cap and contents are rigidly attached. Tins retain the simpler closed cylinder.

### Reproduce the checks

Install the optional `render` and `physics` dependencies too. The first command below builds a small offline catalog from the bundled examples. Add `--captures` with a YCB-Video `real_capture.py` output to include the RGB-D examples. Add `--video` with the original 1920 by 1080 uCO3D clip 70-1164-44120 to track it from its first mask.

```bash
python examples/build_twins.py runs/examples --steps 200
python examples/evaluate_products.py runs/product-evaluation.json --seed 4217
python examples/evaluate_contacts.py runs/contacts.json --workers 4
python examples/evaluate_twins.py build/ycb14 build/real/ycbv_test_bop19.zip \
  build/real/ycbv_models.zip runs/paired
python examples/evaluate_orbits.py build/real/ycbv_test_bop19.zip \
  build/real/ycbv_models.zip runs/orbits.json --workers 4
```

**Library renders.** The original product retrieval, contact and track evaluations below used RoboAssets 0.19. In the [230-product check](twin-products.json), the side view ranked 219 original designs first. Three views ranked 217 first and 228 in the first five. The export gate accepted 146 appearance matches, all with the original design. Of 30 additional shape substitutes, 20 used the original design. The other 54 products and all six out-of-group examples went to review. The test varied angle, lighting and exposure and supplied camera intrinsics. The source designs were in the search index. Real photos can differ much more.

**Collision geometry.** The [native solid check](twin-contacts.json) reloads all 230 GGG assets, compares the reported center and volume with RoboPhysics and measures the gap from the visible outer surface at 1,001 heights and 17 angles within a polygon sector. All 170 profiled products improved over a full-width cylinder. Their median per-object mean radial error fell from 2.49 to 0.26 mm. The milk bottle's 95th-percentile error fell from 18.68 to 0.48 mm. This measures agreement with the design. Camera calibration, design selection and physical properties remain independent sources of error.

**Real bottle.** Five separately masked frames from the uCO3D clip with `--family flasks` gave a 94.7% median input IoU with RoboAssets 0.21 using `thermal_carafe_56mm`. Tracking from the first mask alone selected `vacuum_flask_66mm` on ten earlier frames. The camera fits and similar projections cannot determine which dimensions are correct. The three milk-bottle views in the figure are a separate synthetic test with known intrinsics. The 98.0% comparison there is a projection check.

**RGB box video.** The [orbit evaluation](box-orbits.json) uses cracker, sugar and gelatin boxes. It withholds every fifth camera starting at index two. From the remaining 60 frames it tests the full clip and four overlapping 24-frame windows spaced 12 frames apart, keeping cases with at least 95% of the initial box visible. Each solver gets that first mask, RGB, camera intrinsics and the rounded longest side of the object's oriented bounds. Only the scorer uses annotated poses to transfer the reloaded GLB to the 15 reserved cameras. The baseline fits the tracked masks and edges. The second solver can keep an earlier track after tracking loss and checks an independent first-view fit against foreground features triangulated in the RGB sequence. In 12 paired clips the median surface F1 within 10 mm rose from 31.1% to 91.2%. Depth placement dominates this measure. The clips overlap and the development set informed the checks. Nine of 23 clips still failed, including all three eligible cracker box clips.

**Real RGB-D.** The [paired evaluation](twin-tracks.json) uses the same recorded masks and depth for both methods. It matches earlier reconstructed tracks to closed products or drills at their first input frame with at least 50% visible overlap. The new solver receives the recording and track ID. It receives no ground truth class, pose or size. Every fifth view starting at index two is withheld from both methods. The scorer transfers the original estimated pose into each reserved camera. It makes no alignment adjustment to improve the scores. Each score is a median over tracks, after taking the median over views for that track.

Of 35 eligible tracks, 23 produced assets and 12 went to review. On those same 23 objects, the new GLBs improved full-silhouette overlap on 16. All 345 reserved projections are included. This is a development comparison. The examples and earlier runs informed the acceptance thresholds.

| Median on accepted tracks | Earlier mesh | Clean model |
| --- | ---: | ---: |
| Full silhouette IoU | 87.1% | 87.4% |
| Visible mask IoU with the complete projection | 87.9% | 87.3% |
| Sampled surface F1 within 10 mm | 92.9% | 92.7% |
| Absolute error in maximum span | 4.1% | 3.8% |
| Visual triangles | 30,758 | 72 |

This mostly simplified geometry. The outcome for a particular object can be worse, especially with curved objects represented by blocks. Look at the per-track results. A good silhouette from one direction can hide placement, surface and depth errors. Source details and attribution are in [NOTICE](../NOTICE).

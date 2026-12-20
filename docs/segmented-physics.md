# One image to a segmented physics scene

This experiment trains a small visual transformer from scratch. One RGB tensor goes in. Each predicted object gets a separate volume, mesh, pose and rigid body. A robot simulator can change one body while retaining the others and the room shell. The [Proxima-1 audit](proxima-1.md) motivates testing what happens after an object moves.

**Scope.** The training world has a fixed camera and cutaway shell, six furniture families, six solid colors and no tabletop clutter. On a real TUM Freiburg 1 room frame (`1305031910.765238.png`) the network returned one green furniture item and missed the laptop, monitor and other items. This model cannot reconstruct an arbitrary room photo. It has no language training, texture prediction, learned walls or measured materials.

![From left to right, source image, reconstruction, predicted reverse view and true reverse view. The green dresser behind the blue bookcase is missing.](segmented-occlusion.png)

**A failure from seed 100001.** The source image and predicted front view look similar. The reverse views reveal a missing green dresser. Hidden cells are hypotheses. Only the front image goes into the network.

## Reproduce locally

Use Python 3.12 and a CUDA GPU with bfloat16 support for the training run. The default run holds the dataset in memory. Use fresh output directories. Checkpoints and generated worlds stay under ignored `runs/`.

```bash
python -m pip install -e '.[room-learning]' mujoco==3.8.1
npm ci --prefix studio
r=runs/room-3d-v1
python -m robovision.room_learning.train --output "$r"
python -m robovision.room_learning.evaluate "$r/model.pt" --output "$r/placed" --physics
python -m robovision.room_learning.predict "$r/model.pt" "$r/placed/input-3.png" \
  --output "$r/interactive" --three studio/node_modules/three
node studio/scripts/probe-room.mjs "$r/interactive/physics.json" > "$r/interactive/report.json"
```

Open `interactive/room.html` in a WebGL2 browser. Drag an object with a spring, select it and push or toss it, inspect compound boxes, clear and restore furniture or reset. Drag the background to orbit. Walk in and use WASD to translate the camera. Camera motion has no character collision. Save GLB stores the current visible geometry and transforms. The HTML embeds the original scene and Rapier for offline use.

- `room.glb` and `assets/*.glb` hold the scene and individual bodies. The floor and two walls are fixed. Bodies can leave through open edges.
- `instances.png` contains the visible projected instance IDs at 320 × 320. Zero is background. The instance number maps to `physics.json`. A fully hidden instance can have zero pixels.
- `physics.json` records positions before and after placement in Y-up metres, assumed mass, friction, support and local boxes. Each occupied cell belongs to exactly one box within its body. Inspect `extra_occupied_cells` for unresolved overlaps between bodies.
- `room.xml` is a standalone Z-up MuJoCo world. Each movable body has a free joint. Colored box geoms reproduce the occupied cells. Density is uniform within each object. Joints within furniture, grasp affordances and material estimates remain open.
- `evaluate --physics` writes every world and a five-second MuJoCo drift report. The Node probe returns a nonzero exit status if any test fails. Retain those reports when aggregating.

## What the pilot measured

The model has 4,278,805 parameters. A convolutional encoder samples image features along a calibrated grid of heights. Two transformer layers communicate across 91 possible object centers at 30 cm spacing. The model learns presence, category, color and an 18 × 18 × 20 occupancy grid per instance with 10 cm cells. It predicts geometry directly. The procedural part rules only generate supervision.

Training used seeds 0–8191, 24 epochs, batch size 64 and initialization seed 42. Evaluation used seeds 100000–100255 from the same generator and camera. The control cyclically shifts predictions by one input. Totals pool cells and foreground pixels across rooms. Hidden IoU excludes first-hit occupied cells. RGB agreement requires exact color over the union of foreground pixels. The fixed shell earns no credit.

| Measure | Wrong image | Model | After placement |
| --- | ---: | ---: | ---: |
| Every category and center correct | 0% | 75.4% | 71.5% |
| Every category, center and colored grid cell correct | 0% | 28.9% | 28.9% |
| Occupied volume IoU | 8.2% | 92.3% | 92.0% |
| Hidden volume IoU | 6.6% | 88.7% | 88.2% |
| Front RGB agreement | 3.0% | 98.4% | 98.2% |
| Reverse RGB agreement | 2.6% | 92.2% | 92.0% |

There were 1,297 true objects and 1,262 predictions. Physics tests only cover predictions. Initial overlaps caused severe failures, including objects falling out of the cutaway world. We used these same validation layouts to develop a placement rule. For each overlap, find the smallest available planar shift within 30 cm, move the body once and retain unresolved cases. This changed 18 poses by up to 20 cm. Ten rooms still contained overlaps. MuJoCo stayed below 1 cm of translation for every body in 239 rooms after placement, up from 224 before, sampled every 100 ms.

## Interaction checks

Each Rapier 0.12 trial starts in a new world at 120 Hz. The table counts bodies passing after placement. All bodies in 147 of 256 rooms passed all four checks. This is a validation result for the synthetic generator. These thresholds are local diagnostics and differ from SpAItial's probes.

| Trial | Local position check | Bodies passing |
| --- | --- | ---: |
| Gravity | Under 1 cm peak displacement over 5 s | 1,214 / 1,262 |
| Push | Impulse toward nearest neighbor at 1.8 m/s, over 3 cm motion, final origin above −5 cm | 1,235 / 1,262 |
| Drop | Release from 10 cm above start and finish within 3 cm | 1,204 / 1,262 |
| Toss | Vertical impulse targeting 25 cm, rise over 22 cm and finish within 3 cm | 1,070 / 1,262 |

The last three trials last two seconds. The probe records neighbor displacement. A pass can still hide rotation, an inaccurate mass or a missed object. In particular, the toss measures free flight. A robot grasp and controlled replacement remain untested.

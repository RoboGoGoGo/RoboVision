# Remember a scene across views

Use a stationary workspace and translate the camera while keeping adjacent views overlapping. The first command estimates poses, tracks and depth. The second uses their checksummed recording.

```bash
robovision video workspace.mp4 --tracking revisit --depth-model da3 --record --device cuda -o runs/workspace
robovision world runs/workspace --voxel 0.004 -o runs/map
```

If a first-frame depth is known, add `--anchor 320 240 1.62` with the actual pixel and axial depth in metres. This scales the entire depth sequence using the median in an 11 × 11 patch. It also scales camera translations for recordings marked with estimated scale. Leave it off for calibrated RGB-D data. A single depth cannot repair changing scale or a bad camera path.

Open `world.ply` as a colored point cloud. Keep it private if the recording is sensitive. In Python, `World.load("runs/map")` from `robovision.world` restores the map from `world.npz`. Use `update(rgb, depth, intrinsics, pose, masks={"cup": mask})` and save to a new directory with `save(path)`. Intrinsics are fx, fy, cx, cy. The rigid pose maps camera coordinates (right, down, forward) to world metres. Supply stable mask IDs for the same objects across calls. Video recordings inherit their tracker’s associations and mistakes.

Each frame contributes one vote per occupied cell and track. A closer occluder preserves hidden surfaces. A measured clear line of sight through an old surface removes it. Missing depth contributes no evidence. Action recordings replace the visible tracks' previous geometry on each update. Unobserved tracks keep their last observation. Inspect zero-based update indices, visible surface medians and spatial spread in `world.json`. These describe observed points, with no guarantee of object centers, confidence or current occupancy. The map has no inferred backs or collisions.

## Withheld cameras

`render(intrinsics, pose, (height, width))` predicts the closest depth in a five-pixel square around each pixel, with infinity for unknowns. We scored all valid sensor pixels, including missing predictions as misses. The same renderer and 4 mm cells were used throughout. The earlier [triangle experiment](surface-ycb.json) used a different renderer.

| Input | One view within 5 cm | Four views within 5 cm |
| --- | ---: | ---: |
| DA3 Metric Large | 17.56% | 21.28% |
| DA3 with feature triangulation | — | 31.71% |
| DA3 with one measured depth | 43.16% | 47.01% |
| DA3 with both corrections | — | 47.11% |
| Full sensor depth | 76.52% | 83.64% |

The first one or four images of each of 12 static YCB-Video sequences predict images 5, 9 and 13. **All arms use dataset camera intrinsics and metric poses.** The anchor uses only the first input’s center depth. The triangulation rows use `refine_depths(frames, poses)` on four posed RGB frames with DA3 estimates. Robust feature matches adjust local depth. Insufficient matches fall back to the median scale correction from other frames or raw predictions when none qualify. Zero match counts mark these fallbacks. Some sequences regress. The combined correction adds only 0.10 percentage points over the measured anchor alone. These are development comparisons on 36 tabletop views. Camera estimation and manipulation accuracy require separate tests.

[Per-scene scores](world-ycb.json) give coverage and fraction within 5 cm for each target in order. Reproduce with the metric extra and local DA3 weights.

```bash
python examples/evaluate_world.py build/real/ycbv_test_bop19.zip --da3 build/metric14/DA3METRIC-LARGE --device cuda -o build/held-world.json
```

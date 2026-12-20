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

## Predict the effect of a command and check it against a camera

`robovision.forecast.ToolMotion.fit` learns a nonnegative six-tap delay filter from commanded and observed tool positions. Use `model.predict(start, commands)` for a candidate XYZ path. Then `carry(tool, forces)` predicts a translation for every observation including the start. It assumes attachment on a firm close and a ballistic fall after release to the original support. For a directed push or drawer pull use `slide(tool, axis, clearance, travel)`. It consumes a gap and clips displacement to the stroke. These models assume contact geometry, neglect rotation and support a single motion primitive.

Preview a branch with `world.render(k, pose, (h, w), offsets={"cup": motion[t]})`. The observed map stays unchanged. Given two tracked centers in a fixed camera, `correct_grasp` compares the projected motion with a stationary alternative. If the observed center favors a failed grasp by more than two pixels, future positions switch to a support-plane estimate. Missing observations preserve the prior. Use `World.update` with actual new RGB-D observations to update the persistent map.

### Matched intervention experiment

Each of 34 held-out physical layouts has eight native RoboPhysics rollouts. The original privileged teacher proposes transfers to two different targets, a weak grip and a stationary command. We also simulate a 10 cm offset approach, a 1 N grip, an early release and a lateral sweep. The alternate actions are diagnostic attempts, with no demonstration labels. The collector verifies the archived initial physical state and checks exact physical and camera starts within each newly rendered group. It saves both camera streams, robot trajectories and evaluation data separately.

We fit tool response on 192 training trajectories from 48 sugar-box layouts using commands and robot proprioception. A fixed 0.5 N force threshold models attachment. A closed start identifies the scripted sweep with a fixed 75 mm gap. The RGB check uses a color rule specific to these products, a fixed camera and an assumed center height of 40 cm. It sees the first image and observation 36 of 92 actions. The scorer uses simulator object motion only after forecasting. A lift means more than 4 cm above the initial center sometime in observations 37–92. This checkpoint comes **after the attempted lift**. The test measures whether the forecast can recover from an error before placement.

| Forecast | Mean displacement error over remaining steps | False lifts | Missed lifts |
| --- | ---: | ---: | ---: |
| Stationary | 49.22 mm | 0 | 102 |
| Planned actions | 34.82 mm | 68 | 0 |
| With RGB feedback | 11.83 mm | 5 | 0 |
| With finger separation | 9.96 mm | 0 | 0 |
| With both | 8.69 mm | 0 | 0 |

[Per-action results](forecast-panda.json) show the five RGB-only false lifts were offset grasps. Their mean future error across all offset grasps was 58.68 mm with RGB alone. The approach can tip or push the object, breaking the fixed-height assumption. Lift prediction alone cannot establish successful placement. This is an offline development study with a known control plan, three products and four reconstructed assets. It does not establish real robot performance.

The additional finger check was developed after inspecting the original results. During an expected lift, the Panda fingers being almost closed (under 5 mm) or almost fully open (over 78 mm) contradicts a stable grasp of these objects. The combined forecast uses the camera to estimate a new resting position if one can be observed. Without a tracked center it assumes no displacement. The rule can fail on thin products and on objects that slip while the fingers remain apart.

**Rendering check.** After predicting motion, the evaluator builds a separate object map from the simulator's first front and wrist depth images, instance masks and poses. It applies each translation forecast and projects the map at the fixed front camera for observations 48, 60 and 92. We count pixels with predicted depth within 2 cm of the measured payload relative to the union of predicted and observed payload pixels. Excess pixels and omissions both reduce the score. The mean rose from 47.91% with the planned action to 60.13% with combined feedback. Giving the renderer the true center translation reached 61.97%. Rotation, changing occlusion and surface gaps still matter. The scoring map uses privileged initial geometry and never feeds back into the motion model.

Use the [Panda recordings](panda.md) and the panda extra. Choose disjoint seeds for each dataset. The first path passed to the scorer supplies training examples.

```bash
python examples/panda_interventions.py runs/panda/sugar runs/panda/depth-sugar runs/panda/jelly runs/panda/soup --workers 8 -o runs/world-interventions
python examples/evaluate_forecast.py runs/panda/sugar runs/world-interventions -o build/forecast.json
```

### Drawer opening

The [drawer check](forecast-drawer.json) uses the fitted ArtModeling cabinet 17 upper drawer and the Cartesian gripper from the retrieval example. It forecasts from desired tool motion, handle geometry, a 6 mm initial gap and the fitted 256 mm stroke. The independent contact simulation receives gripper efforts. The drawer is passive. Four pull distances from 40 to 270 mm produced final travel errors under 0.5 mm and mean path errors from 1.1 to 5.3 mm. A hold and a pull 50 mm above the handle left the drawer stationary. The predictor and simulator share the fitted geometry. These six cases test the assumed mechanism in simulation only.

```bash
robovision mechanism build/drawer/drawer.json --record --validate -o build/drawer-take
python examples/evaluate_drawer_forecast.py build/drawer-take -o build/drawer-check.json
```

See [the cabinet example](../examples/drawer.json) for the local video and calibration requirements.

### Transfer to bottle grasps

We kept the same tool filter, color rule, height assumption, finger thresholds and checkpoint for 20 additional matched starts. These use the [milk and steel bottle datasets](panda.md#grasp-a-bottle-by-its-fixed-cap) and a lower work surface. The privileged teacher grasps a fixed cap or stopper. The four changes to its plan use the same code as the box trials. All 160 attempts were simulated afresh.

| Bottle forecast | Mean future error | False lifts | Missed lifts |
| --- | ---: | ---: | ---: |
| Plan alone | 42.91 mm | 40 | 0 |
| RGB feedback | 33.83 mm | 24 | 0 |
| Finger separation | 17.26 mm | 0 | 0 |
| Both signals | 14.69 mm | 0 | 0 |

The [bottle results](forecast-bottles.json) include 60 lifts. The color tracker lacked a usable center in 56 of the 140 non-sweep attempts. Combined feedback raised the rendered depth score from 51.62% to 64.01%. The sweep model gets no correction and averaged **100.21 mm endpoint error**. The offset approach averaged 65.41 mm endpoint error. The lift check cannot detect these position errors, and neither a lift nor accurate translation implies a stable grasp or successful placement.

```bash
python examples/panda_interventions.py runs/grasp/milk runs/grasp/real-video --workers 8 -o runs/world-bottles
python examples/evaluate_forecast.py runs/panda/sugar runs/world-bottles -o build/forecast-bottles.json
```

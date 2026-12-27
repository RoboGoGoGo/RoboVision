# Test a pick on reconstructed collision boxes

Use [evaluate_scan_pick.py](../examples/evaluate_scan_pick.py) on a
[combined scene](gaussian.md#combine-splats-mesh-and-collision-geometry).
The script loads the arm and finger models from an installed robosuite
package. It runs on CPU without a viewer or a hardware connection. The
following versions were used for the local checks.

```sh
python -m pip install 'mujoco==3.3.7' 'robosuite==1.5.2' scipy
python examples/evaluate_scan_pick.py scene.zip --object 3 --mode all
```

Choose the tracked object ID shown in Studio or omit `--object` to evaluate every track. Inspect the box first, since
segmentation can split an object or include its surroundings. The JSON
output includes each attempted route, including failed ones. The default
`capture` mode uses the saved positions and any Studio placement edits.

| Mode | Starting geometry |
| --- | --- |
| capture | Use the captured positions and try an observed landing 18 cm away. Older archives without local support data use the original lateral transfer. |
| replace | Lift and return to the same location, including when there is no clear transfer destination. |
| staged | Keep the other boxes. Place the target at (0.45, −0.14) m relative to the base and move it 28 cm across the support. |
| isolated | Same staged transfer with the other detected boxes omitted. |
| blocked | Staged transfer with the other boxes and a 14 cm high barrier across the route. |

The robot base sits 15 cm outside one edge of the support, at surface height.
For capture and replace, the assigned support determines this frame. Other
fitted surfaces stay in the simulation as fixed obstacles. A missing local
association prevents replay. A manual placement invalidates the precomputed
landing directions for that object. Use replace to check the edited pose.
Staged controls use the primary support.
The two arms share a Panda gripper. The solver checks the start height,
jaw opening, start and goal footprints, and inverse kinematics within joint
limits. In capture and replace modes it checks both pad boxes against
the target at nominal closure. It then samples 21 configurations per phase
against the fixed geometry with the gripper opening and closing. The screen
assumes the box follows the hand during lift, transfer and descent. It tries
both wrist orientations and can shift along the long face by up to 25 mm.
The JSON records blocked candidates under `screened_out`, including the
phase and colliding geometry when applicable. A predicted collision or
unreachable pad can stop the attempt before the first dynamics step.

Simulation begins above the grasp. It prescribes arm joint motion,
drives the gripper with position actuators and lets MuJoCo simulate a free
100 g box. There is no attachment constraint. The planned lift is 10.5 cm.
On collision during transfer, a second simulation restarts at the same
initial state and tests a 22 cm lift. Capture can try up to three ranked
directions after an inverse kinematics failure or a predicted or simulated
collision during transfer, descent, release or withdrawal. Every retry starts
from the same initial state. The report retains failed attempts.

A grasp must clear 65 mm and retain contact with both fingers at the end of
lift and transfer. A placement requires support contact after the gripper
withdraws, no finger contact, less than 20 mm position error and a final
free-joint velocity norm below 0.05. The collision test covers the arm and
payload against the fitted boxes and support, and the payload against
non-finger links. It omits background triangles and does not certify
self-collision clearance or torque feasibility. Mass, friction and base
placement are assumptions. The test measures feasibility in this simplified
simulation. It does not establish robot policy performance or hardware safety.

## Earlier check with a single support in the kitchen

Object 3 was a 53.6 mm wide box labeled bottle. Its estimated lower face
lay 118 mm below the fitted plane. Both arms rejected the captured start.
The staged runs preserve that box's dimensions and change its placement.

| Trial | Panda | Sawyer |
| --- | --- | --- |
| Captured pose | Unsupported | Unsupported |
| Staged, other boxes present | Placed, 1.08 mm miss | Placed, 0.87 mm miss |
| Isolated | Placed, 1.08 mm miss | Placed, 0.87 mm miss |
| Blocked, first attempt | Payload hit barrier | Payload hit barrier |
| Blocked, higher retry | Placed, 0.72 mm miss | Placed, 1.03 mm miss |

These misses are relative to simulated goals. The original scene still
needs support association and scale verification. The two staged conditions
share the same geometry around the target and provide limited diversity.
Run `python -m pytest -q tests/test_scan_pick.py` with the optional robot
dependencies to check an independently constructed table and object fixture.

## Captured pick results

The original nine-scan pilot used RoboVision `2e85c7d`. See the [paired
comparison](#multiview-and-gripper-comparison) for the updated results.

For a calibrated RGB-D example, use the [combined video environment](gaussian.md#combine-splats-mesh-and-collision-geometry)
and a local YCB-Video BOP test archive. Then run the evaluator using the
MuJoCo environment above.

```sh
python examples/scan_ycb.py build/real/ycbv_test_bop19.zip --scene 50 -o build/gaussian/hybrid/tabletop.zip
python examples/evaluate_scan_pick.py build/gaussian/hybrid/tabletop.zip --mode capture
```

The example samples 12 evenly spaced entries from the sorted test stream.
It uses recorded camera matrices and axial depth up to 1.5 m, holds poses
fixed during Gaussian optimization and runs automatic detection and tracking.
No object annotations supply masks, labels or placements. The input IDs are
indices in the sorted stream. The example uses all selected frames and has
no held-out image score.

The following counts use one pair per arm and tracked box. Each simulation
starts from the captured layout. A rejected pair stops before motion.
Several detected groups have incorrect labels or represent only part of a
physical object. These are exploratory results on selected scans.

| Capture | Pairs | Missing support | Jaw clearance | No landing | Start overhang | Placed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YCB-Video 50 | 6 | 0 | 0 | 0 | 0 | 6 |
| YCB-Video 52, 53, 58 | 40 | 26 | 10 | 4 | 0 | 0 |
| ARKitScenes kitchen, continuous rebuild | 10 | 2 | 4 | 4 | 0 | 0 |
| Same kitchen, sink and stove passes | 16 | 8 | 4 | 2 | 2 | 0 |
| Office and scaled tabletop rebuild | 18 | 4 | 8 | 6 | 0 | 0 |
| Total | 90 | 44 | 26 | 12 | 2 | 6 |

The original [pilot inputs](gaussian.md#pilot-results) include the office
and the scaled tabletop from scene 49. The extra kitchen clips use
ARKitScenes 47895353 at [98687.1, 98689.55) and [98675.5, 98678) seconds
respectively, encoded at 10 fps. They use the pilot settings with resolution
192 and the median recorded depth near (128, 96) in each first selected
view as an anchor (1.154 m and 1.157 m).

For kitchen object 3, the first camera looked up at a cabinet. The local
fit assigned the two bottle tracks to a shelf and two cup tracks to a
counter. It extended the shorter bottle's base by 8.6 mm and inferred
1.2 mm of additional horizontal support. The shelf had no observed 18 cm
landing. In replace mode both arms contacted the neighboring bottle box
during approach. The oven group had no accepted support.

For scene 50, the three detected boxes moved 18 cm without staging. Final
simulated position errors were 0.78, 0.63 and 0.62 mm on Panda and 1.16,
1.89 and 2.08 mm on Sawyer. An earlier version tried to land one box
against a neighbor. Screening the descent against background samples and
ranking destinations by box clearance eliminated that collision on this
scene. This scene informed development. The six placements do not establish
generalization or physical accuracy. Background screening at the destination
does not cover the entire swept volume of the arm.

## Multiview and gripper comparison

The same nine saved meshes and labels were refitted and replayed. The
result remained **6 placements in 90 arm–track pairs**, all in scene 50.
A refit cannot recover a missed detection. The kitchen shelf still lacks
an observed 18 cm destination.

A separate comparison rebuilt all 12 calibrated YCB-Video test scenes
48–59. It used the same cached detector outputs, 12 cameras, depth maps
and initial Gaussian data for the baseline and revised voting. The new
archives were refitted on CPU before replay. Both arms attempted every
track in capture mode. A retry counts toward the original pair.

| Measure | Baseline 2e85c7d | Revised |
| --- | ---: | ---: |
| Mean intersection over union across 55 annotated objects | 44.6% | 47.2% |
| Annotated objects matched at IoU ≥ 0.50 | 28 | 31 |
| Placements of matched objects out of 110 arm–object pairs | 10 | 15 |
| Placements across all detected boxes | 10/120 | 16/122 |
| Scenes with a matched placement | 3 | 6 |

Matched placements increased in scenes 54, 55 and 56. Scene 57 gained
both arms on object 4 but lost Panda on object 12. Scene 59 lost Panda on
object 4. Both losses exhausted the sampled inverse kinematics routes.
One Sawyer placement in scene 59 used an unmatched box and is excluded
from the 15. Across all 122 revised pairs, 42 lacked support, 36 exceeded
jaw clearance, 12 lacked a landing, 10 had predicted collisions, four
failed inverse kinematics and two were too low for the pads.

Run the following after generating a fresh scan with the example above.
Use the MuJoCo environment for replay and the mesh environment for scoring.

```sh
python -m robovision scan-support build/gaussian/hybrid/tabletop.zip -o build/refitted-50.zip
python examples/evaluate_scan_pick.py build/refitted-50.zip > build/picks-50.json
python examples/score_scan_ycb.py build/real/ycbv_test_bop19.zip build/refitted-50.zip --scene 50 --trials build/picks-50.json
```

The [scorer](../examples/score_scan_ycb.py) reads visible masks only after
reconstruction. It projects triangle centers into the recorded cameras,
retains observations within two cells of measured depth, and pools counts
across views. A one-to-one assignment maximizes total IoU between tracks
and annotated objects regardless of class name. Unmatched objects score
zero. This metric weights repeated observations and omits unmeshed areas.
It measures labeling on reconstructed surfaces. The optional replay file
must cover both arms on every track and match the scene manifest digest.

These scenes informed development. The screen samples a finite path and
can miss contacts between samples. Simulated placements use rigid box
proxies and scripted motion. They establish neither physical accuracy nor
transfer to unseen environments.

## Add a view and retry

[rescan_pick.py](../examples/rescan_pick.py) uses a static RGB-D recording
to revisit rejected picks. It needs the original depth maps because the
Studio ZIP keeps review images and cameras without the raw depth. Install
the `mesh`, `camera` and `ml` extras alongside the MuJoCo dependencies
above. CPU is the default. Use `--device cuda` for Mask R-CNN on a GPU.

```sh
python examples/rescan_pick.py build/real/ycbv_test_bop19.zip --scene 56 --initial 4 --rounds 1 -o build/retry-56
python examples/score_scan_ycb.py build/real/ycbv_test_bop19.zip build/retry-56/scan-1.zip --scene 56 --trials build/retry-56/picks-1.json
```

For your own data, omit `--scene` and supply a RoboVision `scan`
recording directory with aligned RGB, axial depth in metres, intrinsics
and `world_from_camera` for each frame. Use equal image dimensions of
8–768 pixels per side and ordered frame IDs in 0–1799. Choose 3–32
initial views and leave some unused frames for retries.

```sh
python examples/rescan_pick.py build/take --initial 4 -o build/first
python examples/rescan_pick.py build/extended-take --from-scan build/first/scan-1.zip --rounds 2 -o build/continued
```

To continue, include the original frames in the extended recording.
Keep the first camera, frame IDs, calibration and scene fixed. The
script checks the review JPEGs, relative poses, intrinsics and depth
hashes. For older calibrated surveys without depth hashes it reports
`depth_verified: false`. Use an unedited survey with contact data and
unit scale. The supplied scan becomes round zero of a fresh comparison.
Each run writes a new directory and leaves its inputs intact.

1. Replay every track with Panda and Sawyer. Sum the [view scores](gaussian.md#choose-the-next-camera-view)
   over tracks rejected by either arm. Only camera parameters from unused
   views enter the ranking. Use `--selection next` for the earliest unused
   frame instead. The loop stops at the requested round count, 32 cameras,
   exhaustion of candidates, no positive ranked score or no rejected picks.
2. Fuse the selected frames again in first-camera coordinates. Recompute
   labels, boxes, supports and landing sites. Open any `scan-N.zip` in
   Studio. Its splats are back-projected depth samples without Gaussian
   training. The measured depth supplies the mesh.
3. Match tracks by mutual nearest labeled surface overlap within 1.5
   cells of the coarser mesh. Require 50% forward overlap, 25% reverse
   overlap and a 15 percentage point lead in both directions. This can
   lose split or merged tracks. It does not certify object identity.
4. Recheck both arms, including previous successes. For matched targets
   the first supported base position is projected onto the refitted
   support plane. Changes to the table edge alone cannot move the arm.
   Height and orientation can change with the fitted plane.

`picks-N.json` records the arm bases and all attempts. `report.json`
lists the chosen frames, scores and stop reason. Each `replay` compares
the last attempt per arm and track against round zero. Later rounds also
include `previous_replay` to expose reversals. Unmatched originals stay
in the report. New tracks cannot earn a recovery for a lost track.

The `geometry` counts use the original box and work surface sample
locations and tolerance throughout. `added` and `lost` count changes
in nearby labeled triangle coverage. `confirmed` counts additions that
also agree with an added depth map. Those observations contributed to
fusion, so this is an internal check. Remeshing and relabeling can
change coverage even on previously visible surfaces.

### One extra view across 12 scenes

On YCB-Video scenes 48–59, four initial frames produced 41 tracks and
12 successful placements in 82 arm–track pairs. Scenes 50 and 59 had
no rejections. For each other scene we started both strategies from the
same ZIP, reused cached Mask R-CNN detections and added one frame from
the remaining eight sampled views. The table covers the 36 original
tracks matched under both strategies, with 4,500 object samples and
1,440 work surface samples.

| New view | Object added / lost | Surface added / lost | Net gain | Additions confirmed by depth |
| --- | ---: | ---: | ---: | ---: |
| Ranked | 184 / 111 | 38 / 10 | +101 | 67 |
| Next in sequence | 103 / 91 | 19 / 7 | +24 | 39 |

Both strategies retained all four successes in the revisited scenes.
Of 70 rejected pairs, ranked selection recovered one, left 67 rejected
and lost the match for two in scene 54. Sequential selection recovered
one and left 69 rejected. All original tracks matched.

Both recoveries were Sawyer on track 4 in scene 56, previously missing
a landing. Its visible-mask IoU with annotated object 15 rose from 0.37
to 0.47 with ranked frame 74 and to 0.71 with frame 26. Only the
sequential result passed the final 0.50 threshold. The original track
was below threshold in both comparisons. A further CPU replay adding
frame 53 after frame 74 lost local support again. These results show
more coverage with ranking on this development set. They do not
establish better grasping or performance on physical robots.

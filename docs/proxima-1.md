# From a room scan to a scene a robot can use

**RoboVision target, 20 December 2026.** Scan a stationary room once, move one reconstructed object and reveal the surface under it. The object must leave with its appearance and collider. The support must remain visible and usable. Repeat the interaction in a second layout without rebuilding the scene by hand.

[SpAItial Proxima-1](https://spaitial.ai/proxima-1) is the product reference. Its strongest feature is the connection between room reconstruction, individual objects and simulation. Its own example reports show why we should test the result under contact.

## What the public examples establish

This audit covers public viewer metadata for Wooden Residence, Open Office, Art Studio and the Temple Courtyard scan layers. The counts below come from SpAItial's manifests and test reports. I did not submit paid scans, rerun SpAItial’s solver or evaluate a customer export. These are selected examples and give no estimate of performance on a new room.

| Demo | Exported objects | Dynamic / intended movable | Dynamic set to wake on interaction | Maximum drift in gravity test | Snagged in lift test |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Wooden Residence](https://assets.spaitial.ai/proxima-1/rc15-sim/wooden_residence/sim_report.json) | 283 | 184 / 229 | 151 | 0.06 mm | 6 / 48 |
| [Open Office](https://spaitial.ai/proxima-1) | 213 | 170 / 192 | 156 | 1.72 mm | 7 / 48 |
| [Art Studio](https://spaitial.ai/proxima-1) | 117 | 74 / 93 | 41 | 0.03 mm | 5 / 48 |
| [Temple Courtyard](https://spaitial.ai/proxima-1) | 222 | 122 / 147 | 100 | 0.01 mm | 5 / 48 |

**All four passed gravity settling. All four failed the broader plausibility check.** In each report, T1 ran for 5.002 seconds. T3 (10 cm drop), T4 (25 cm target lift and replace), T6 (room collision geometry) and T7 (object retention and background integrity) each returned FAIL at scene level. A scene can look stable while a particular object barely moves. The Art Studio metal water bottle rose 4.2 mm in its lift probe.

| Per-object verdicts across four rooms | Pass | Warn | Fail |
| --- | ---: | ---: | ---: |
| T1 gravity | 550 | 0 | 0 |
| T2 impulse | 188 | 4 | 0 |
| T3 drop | 166 | 10 | 16 |
| T4 lift and replace | 134 | 39 | 19 |

T2–T4 each cover 48 bodies per room. The 23 snag flags are separate from the 19 T4 failure verdicts. These are automated probes. They do not measure robotic grasp success. The reports identify 448 of 550 dynamic bodies as waking on interaction. A passive check alone says little about their response once disturbed.

The [Wooden Residence manifest](https://assets.spaitial.ai/proxima-1/rc15-sim/wooden_residence/sim_scene_manifest.json) illustrates the implementation detail worth preserving. It records source and adjusted poses, support parents, role rationale, visuals, collider references and physical estimates including inertia. Across the four manifests, all 550 dynamic entries reference colliders. There are 835 distinct visual paths counted within rooms. The bundles flag textures present and PBR maps absent in these viewer versions. Other exports may differ.

The reports count 661 intended movable objects, of which 550 remain dynamic. This measures how many candidates survived curation. There is no inventory of real objects missed during segmentation. The manifests record pose adjustments over 1 mm for 555 of 835 exported objects, with a maximum of 171 mm. The reference is the reconstructed pose. Surveyed positions were unavailable. Retain both poses and report every exclusion or change of role.

### Check the evidence

The [summary and SHA-256 fingerprints](proxima-1.json) identify the exact files observed. Open the [public showcase](https://spaitial.ai/proxima-1), select each room and choose **Explore simulation**. Save the viewer's public JSON responses as `bundle.json`, `sim_scene_manifest.json` and `sim_report.json` in a separate directory per scene. Some viewer links expire. Use the scene IDs to distinguish the courtyard loaded alongside the selected room. Keep one copy per ID.

```bash
python examples/audit_proxima.py build/showcase/*/ > build/showcase-summary.json
diff -u docs/proxima-1.json build/showcase-summary.json
```

The [reader](../examples/audit_proxima.py) joins by scene identity and checks the object samples against dynamic body names. A changed hash means the input bytes differ. Check the versions before comparing numbers.

## What to build toward

- **Capture.** The [API](https://docs.spaitial.ai/api/capture-worlds) accepts JPEG frames with pinhole intrinsics and optional poses, in one to eight scan archives. The API contract leaves the accuracy of absolute scale from an arbitrary MP4 open. The documented API price is $50 plus $0.01 per frame, or $62 for 1,200 frames. The page estimates 65 minutes to over four hours. No paid job was run.
- **Separable scene.** The [release](https://spaitial.ai/blog/proxima-1-release) describes filling occluded room surfaces after removing objects. The [guide](https://docs.spaitial.ai/create/proxima-1) distinguishes movable, support, fixed and excluded objects. It cautions that touching items can merge and motion can create duplicates. Inspect roles, collision shapes and estimates, then push, drag and reset.
- **Reusable output.** The [export documentation](https://docs.spaitial.ai/api/exports) lists a completed background and aligned object GLBs, MuJoCo MJCF, Isaac Sim USD and URDF with layout metadata. Check frame conventions explicitly. The demo manifests use metric Z-up poses while the raw room GLB in RoboVision uses first-camera glTF axes.
- **Robot evidence.** SpAItial's [release examples](https://spaitial.ai/blog/proxima-1-release) compare baseline and adapted π0.5 policies on TidyBot and Unitree G1 in simulation. The reviewed sources give no matched held-out success rates, real mass or friction errors, or physical transfer results. They also do not establish a particular training architecture for the reconstruction system.

## Where RoboVision stands

The audit used RoboVision `cb83b1c` and the dependencies pinned in [pyproject.toml](../pyproject.toml). The existing components solve different parts of the problem.

| Needed from one recording | Existing evidence | Missing connection |
| --- | --- | --- |
| Cameras and scale | [Room](room.md) estimates depth and camera motion for 2–32 views and accepts calibration and a range anchor. | Recover gravity and a common metric frame with documented uncertainty. Camera up can differ from gravity. |
| Persistent instances | [World](world.md) fuses named masks. [Object fusion](../src/robovision/fusion.py) reconstructs individual rigid assets. | [Room capture](../src/robovision/rgbmap.py) writes an empty entity map. Associate masks in the same poses used for meshing. |
| Empty background | [Room meshing](../src/robovision/room_mesh.py) textures observed surfaces and deliberately leaves unseen regions open. | Remove objects from geometry **and** texture sources. Bound and label inferred support patches. Full source frames remain embedded in the current atlas. |
| Contact and placement | [Scenes](../src/robovision/scene.py) load GGG assets and GLB skins. [Material priors](../src/robovision/materials.py) carry uncertainty. [Validation](../src/robovision/validation.py) checks support, intersection and drift. | Build those bodies in the scanned room. Keep a reason when a candidate is excluded. Test whether an object can actually leave its support. |
| Inspection and export | Studio opens a room GLB and source frames. [Scenario export](../src/robovision/exports.py) operates on object scenes. | Reload the same split room and poses in Studio and RoboPhysics. Check visual and collision alignment after movement before adding more formats. |

The [office development set](room.md#office-walkthrough) exposes a scale problem even before meshing. Over 33 withheld views in one office, RGB point maps covered 97.2% of valid depth pixels but only 18.2% were within 10 cm. Known intrinsics raised the latter to 28.3%, and adding one measured depth raised it to 53.1%. Score each input condition separately. A dense surface can still put a gripper on the wrong side of a target.

### Local replay

The [local inspection](room-replay.json) matched each GLB checksum and recording ID, then loaded the GLB. Eight calibrated photos with an anchor yielded 223,427 triangles. Twelve video frames with estimated scale yielded 223,241. Each had **one mesh node and zero recorded entities**. Neither office output provides a body to test under gravity.

A separate replay loaded 32 existing scene directories and ran [the validator](../src/robovision/validation.py) twice from the saved start. Each pass includes geometry checks and a fresh RoboPhysics world. At a 5 ms time step, the probe checks motion every ten steps. A pass requires simulated movable bodies, the requested elapsed time, no geometry issues, displacement at most 3 mm and rotation at most 0.09 radians. This compares duration within RoboVision. SpAItial uses different bodies, solver settings and verdicts.

| Saved input | Movable bodies | Pass at 0.5 s | Pass at 5 s |
| --- | ---: | ---: | ---: |
| YCB-Video, estimated scale | 68 | 2 / 12 | 2 / 12 |
| YCB-Video, depth scale | 59 | 9 / 12 | 9 / 12 |
| Fitted kitchens | 91 | 8 / 8 | 8 / 8 |

The same 19 scenes passed both checks. Nine of the ten failed estimated-scale scenes had intersections. In depth scene 49, an overhanging object went from 0.8 mm peak displacement at half a second to 4.7 mm after five seconds, adding an instability finding. All 127 tabletop bodies had GLB skins. The 222 kitchen nodes used no GLB skins. The kitchen passes establish stability of fitted assets only.

These are development artifacts. The two tabletop variants reuse YCB-Video scenes 48–59. The [eight kitchens](kitchen-review.md) use the original single-photo fits. The earlier local tabletop exports here are identified by their manifest hashes. Keep them separate from the [published video evaluation](ycbv-video.json), which used a different reconstruction run. In that evaluation, just 9 of 52 RGB targets reached 0.50 silhouette IoU from unseen views, rising to 34 with one range measurement. Correct placement needs its own check even when the bodies stay still.

To repeat with the same saved inputs, install the mesh and physics extras and use a fresh output filename. These local scans and fits are not bundled. The [script](../examples/audit_room.py) also accepts other recording directories with a `mesh/` child and scene directories containing `scene.json`. Keep the report local if paths are sensitive.

```bash
python examples/audit_room.py --rooms runs/office-photos runs/office-video \
  --scenes build/ycb14/*/video/recording build/ycb14/*/video-depth/recording \
  runs/kitchen-fitted/*/ -o build/room-replay.json
```

See the [single-photo assembly plan](assembly-plan.md) for the current implementation sequence. The scan protocol below remains a separate evaluation.

## Next experiment — remove and replace an object

For the first milestone, reserve one second layout and one unseen object–support pairing before tuning. Use two nearby objects on a table in a room. Keep an independently captured empty table and held-out side views for scoring only. Start with calibrated images and a measured scale anchor. Repeat without the anchor to measure the cost of estimating scale.

1. **Use one camera trajectory.** Attach consistent instance masks to the room recording. Start with reviewed masks as a diagnostic control, then score automatic tracks on the same frames. Count misses, mergers, duplicates and exclusions against a prespecified inventory.
2. **Split before fusion.** Omit object pixels from background depth and texture selection. Reconstruct each object in local coordinates with a saved transform into a gravity-aligned scene. Reuse observed support pixels first. Extend an inferred plane only inside the supported footprint, mark it as inferred and keep unknown space elsewhere.
3. **Remove one object.** Reload the background and two assets. Hide each in turn. Measure residual object pixels, holes, exposed surface depth error and remaining collider occupancy against the empty reference. Replace the object, render the withheld views and score silhouette overlap and metric position. Preserve raw and corrected transforms.
4. **Probe contact.** Use the same starting poses for five seconds of passive gravity, a push, a 10 cm drop and a 25 cm lift with replacement. Check initial penetration, displacement, snagging, support after release and motion of the untouched object. Log sleeping bodies and wake them for a separate stress test. Keep failed trials and role changes in the denominator.
5. **Test reuse.** Repeat in the reserved layout without case-specific changes. Hand the verified scene to RoboScenario for matched object A, object B and hold-still attempts. Record independent results, failures and simulation errors. Only a subsequent policy comparison against a frozen parent can establish whether the extra experience improved transfer.

The first deliverable is one reloadable room with inspectable objects, an empty support surface and a per-object report. A new viewer, more export formats and policy retraining can follow once that result survives the reserved layout.

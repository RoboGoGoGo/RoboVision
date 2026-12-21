# From one photograph to an interactive room

Updated 21 December 2026. Start from one ordinary RGB image. The output is an
editable description, a room with complete supports, and separate assets that
can be moved, inspected and reused in RoboPhysics. Additional views and
measurements can improve the result. Record which inputs each run used.
The [scan study](proxima-1.md) supplies useful contact tests. A phone scan is
optional for this experiment.

## First experiment

Use the [attic](assembly.md) as a development case. Keep its original hand-built
plan as the baseline. It already has a camera, named RoboAssets instances,
panels, support relationships, attachments, lights and physical assumptions.
The existing room has 77 meshes and 58 movable bodies. Individual books,
occluded surfaces and the scale are estimates. The original image stays local.

1. **Review the description.** Compare projected furniture, room boundaries and
   small objects with the photograph. Identify guesses, missing objects and
   grouped clutter. Keep the authored plan, resolved poses and source camera.
2. **Fit the appearance.** Recover usable material samples from the image.
   Attach them to local geometry so the TV, books and furniture keep their own
   appearance when lifted. Use catalog finishes on unseen surfaces. Inspect
   the cleared desk and cabinet for copies of removed objects.
3. **Measure the change.** Render the baseline and candidate with the same
   camera and dimensions. Record RGB error and inspect differences by eye.
   The input view measures fit only. Check cutaway, back views and edited
   poses separately. A texture can hide a geometry error.
4. **Verify interaction.** In Layout, move furniture with its contents.
   In Physics, settle, lift a book, place a plate, disturb the room and reset.
   Preserve failures, including snagging, drift and incorrect supports. Test
   exported assets and saved placements after reloading.

### First result

The [surface experiment](assembly.md#attic-comparison-21-december-2026) keeps
the original geometry fixed and improves the source view. The foreground
still has the largest measured regional error. Next, check the two chair backs,
table edge and dish positions against hand-marked landmarks. Refit dimensions
and poses with support constraints. Compare the silhouettes with the original
geometry before changing more textures. Reserve a second room for transfer.

## From reviewed plans to prediction

| Stage | Work and evidence required before advancing |
| --- | --- |
| Describe | Have RoboVision propose camera, room shell, object IDs, masks, dimensions, poses, appearance, support and attachment links. Track measured, inferred and unknown fields separately, including scale, mass and friction. Compare with reviewed inventories and report missed, merged and extra objects. |
| Match | Rank RoboAssets candidates by dimensions, shape, parts and rendered appearance. Resize and customize suitable designs. Reconstruct available views or author a missing design when retrieval fails. Record candidates, exclusions and reused assets. |
| Assemble | Use the existing RoboAssets assembler. Fit geometry and camera against silhouettes and landmarks before refining textures. Constrain support and intersections. Preserve initial and corrected poses. Keep unseen portions of supports usable after removal. |
| Test | Extend RoboPhysics as needed for compound contacts, grasp points and joints. Measure five seconds of drift, push, drop, lift and replacement from matched starts. Repeat with different objects in a reserved room. Use held-out camera views or empty-room references where available. |
| Learn | Render varied assemblies with known cameras, object identities and relations. Reserve rooms and asset families before training an image-to-plan model. Compare with the frozen retrieval baseline on real held-out rooms. Keep hidden simulator state out of model inputs. |
| Transfer | Run matched object A, object B and hold-still instructions through RoboScenario. Record success, failure and simulation errors separately. Compare robot policies on unfamiliar layouts and check retention on earlier tasks. |

Keep the resolver in RoboAssets, perception and review in RoboVision, and
contacts in RoboPhysics. Use [video reconstruction](gaussian.md) as a separate
source of geometry or evaluation views. Report one-photo and multi-view
results separately. The training and transfer stages are research goals.

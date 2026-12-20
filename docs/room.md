# Reconstruct a room from color images

For a stationary scene, move the camera sideways and forward with substantial overlap. Use an ordered set of 2–32 equal-sized photos or a short video. The model predicts per-view depth, intrinsics and camera motion jointly. A rapid pan, repeated textures and moving subjects can produce doubled or missing surfaces.

Install the room extra in a separate environment with GPU-enabled PyTorch. The tested version uses [MapAnything](https://github.com/facebookresearch/map-anything/tree/b9e220cd778b8559e8a868a553bc6890e684ae94) and the [Apache checkpoint](https://huggingface.co/facebook/map-anything-apache/tree/00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a). The loader uses local model files. The encoder may fetch its DINOv2 implementation via Torch Hub on first use.

```bash
python -m pip install -e '.[room]'
hf download facebook/map-anything-apache --revision 00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a --local-dir build/room-model
robovision room photos/*.jpg --model-dir build/room-model -o runs/photo-map
robovision room office.mp4 --stride 3 --limit 12 --model-dir build/room-model -o runs/video-map
```

Video sampling stops after the requested number of distinct views. Increase the stride for longer coverage while keeping the shots overlapping. Images are reduced to at most 1024 pixels on their longest edge. The optional `--intrinsics FX FY CX CY` uses the original image dimensions. For a known axial depth, add `--anchor U V Z` with an original first-frame pixel and its depth in metres. This rescales the camera translations and all depths together. Otherwise both are estimates.

Open `map/world.ply` in a point-cloud viewer or reload the [persistent map](world.md) with `World.load("runs/video-map/map")`. Each frame in `recording.json` has its own intrinsics and camera-to-world transform. The first camera is the origin with right, down and forward axes. Source photos use sequential indices as a synthetic clock. Video retains the selected frame IDs. The recording includes the full resized images. Keep private scans local. This path does not infer object identities, hidden backs or collisions.

## Export a textured mesh

```bash
python -m pip install -e '.[mesh]'
robovision room-mesh runs/video-map -o runs/video-map/mesh --resolution 216
```

This CPU step reuses the scan without running the model again. It combines axial depth in a truncated signed distance field, extracts observed surfaces and chooses an image per triangle using visibility, view angle and projected detail. Favoring photos that also cover neighboring triangles reduces abrupt texture changes without altering geometry. Resolution sets the number of cells across the longest scene dimension (32–320, default 180). Fine grids cost more memory and can expose holes or seams where the depth estimates disagree.

In Studio, open **Scenes** and search for **Room mesh**. Drag to orbit, zoom with the scroll wheel and select a recorded frame to inspect the input. The GLB button downloads the textured model. Studio can open a standalone folder with `room.json` and `room.glb`. To enable frame comparison, keep this folder directly under the matching scan in the Studio library.

You can also open `mesh/room.glb` in a glTF viewer. The first camera looks along −Z with +Y up. The mesh is visual only. Unseen areas stay open. **The embedded texture includes entire source images**, even regions outside the visible mesh. Check them before sharing. The accompanying `room.json` records the scan and mesh checksums, grid spacing and source camera.

On two overlapping office scans at resolution 216, the fraction of interior edges that switched source images fell from 16.5% to 5.4% for eight photos and from 24.2% to 8.0% for twelve video frames, compared with choosing each triangle independently. These counts measure texture splits. Blurred detail, misaligned cables and jagged monitor edges are still visible.

## Separate objects from a flat support

Use a stationary workspace with a visible tabletop or floor. Translate the camera while keeping both the objects and surrounding support in view. Start with a saved `room` scan. Tracking uses Mask R-CNN with the camera poses and depths from that scan. The first detector run may download weights. The original scan stays unchanged.

```bash
python -m pip install -e '.[ml,camera,mesh,physics]'
robovision room-tracks runs/video-map -o runs/tracked
robovision room-split runs/tracked --select object_001 object_003 \
  --resolution 216 --steps 1000 -o runs/layers
python examples/probe_room.py runs/layers
```

Replace the example IDs with tracks printed by `room-tracks`. Check the masks in `runs/tracked/frames` first. Nearby items can merge and IDs can change between views. If you already have a static recording from `video --record` with depth, poses and masks, use it directly with `room-split`. The split reconstructs new bodies from pixels in both cases.

Only frames showing all requested tracks contribute. Check `omitted_frames` in `layers.json`. At least two shared views with different camera centers are necessary. A rejected selection produces no partial directory. If the support estimate is unreliable, supply `--up X Y Z` in the first **shared** camera (right, down, forward) and `--height` in metres above that support. Confirm scale separately. An estimated scale affects the objects and the room together.

| File | What to check |
| --- | --- |
| `layers.glb` | Open in a glTF editor. Move one named object or hide it. The other objects and the room background have independent transforms. This visual file uses Y up. |
| `room.glb` | Inspect the background after removing the selected objects, in the reference camera's glTF axes. Unselected objects stay in the background. |
| `edits/*.png` | Per input pixel, black means unchanged, gray means removed with unknown depth and white means a candidate plane fill. These mark edits before fusion. |
| `scene.json` and `assets/` | Use `robovision.Scene.load("runs/layers")` to reload the selected GGG bodies and textured GLB skins. The scene uses Z up with the support at zero. Check each node's seating adjustment, mass and material estimates. |
| `validation.json` | Review intersections, support, drift and rotation. Without `--steps`, only geometry is checked. A saved result may contain failures. |
| `layers.json` | Check recording and file identities, first shared frame, background transform, simulation status and edit counts. |

Open **Studio → Scenes**, search for **Room layers**, and switch between **All**, **Background** and **Objects**. Select a body and drag **Preview lift** to inspect what remains below it. Switch to **Collision** to check the proxy. **Reset pose** restores the saved placement. The slider only changes the display. The GLB download and reported physics checks use the original placement. Put the split directory directly under the tracked recording to compare the shared source frames.

**Limits.** The background excludes each supplied mask plus a one-pixel margin from depth and color. Where a ray meets the support behind a removed pixel, the algorithm borrows color from the closest visible support sample. Samples must be within 8 mm of the plane. A proposed fill must lie inside their convex hull and within 12 cm of a sample. Direct observations take priority in depth fusion and texture selection. This can still bridge gaps, stretch colors, miss object edges or leave holes. The room atlas stores full edited frames and the tracked recording stores the originals. Treat both as sensitive.

Physics uses only the selected objects and an infinite plane. Walls, obstacles and support edges visible in the background have no colliders. The [probe](../examples/probe_room.py) runs each trial for five seconds from a fresh world, sampling every 50 ms. It applies a horizontal force of 10 N per kg for 50 ms to one body at a time, then separately releases each body from 10 cm above its initial pose. Offsets measure movement of body centers relative to the original resting pose. A push can tip an object. These checks do not test a robot grasp or establish real mass or friction.

### Development checks

[Per-body motion and recording identities](room-probes.json) for the two exported examples below.

- [Two synthetic layouts](../tests/test_room_layers.py) use analytic box masks, depth and camera motion. The cleared surface stayed within 3 mm of the known table, including samples under both boxes. Checks also cover object color removal from the background atlas, visual versus collider bounds and independent motion.
- On a saved RGB-D recording of YCB-Video scene 50, tracks `object_001` and `object_003` shared 11 views. Both stayed still under gravity. Pushing each separately moved it 112 mm and 12 mm along X respectively. The first also lost 52 mm of height. The other body moved less than 1 mm in each trial. Both returned within 1 mm of their starting centers after separate drops.
- On the anchored office photos, `object_001` (detector label “laptop”) shared three of eight views. It exported and passed five seconds of gravity. The lift preview exposed stretched texture and a hole in the inferred support. The same label in the unanchored office video failed the support-height check. A two-object selection in that video also lost one object to the height check and was rejected. These examples do not establish consistent identification, hidden surface accuracy in real scenes or whole-room physics.

## Office walkthrough

We evaluated 11 short sweeps from the [TUM Freiburg 1 room sequence](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/). Starting every 120 frames from index 0 through 1200, the model received eight RGB images at offsets 0, 10, …, 70. For each sweep we aligned the origin to the first camera only. Camera errors average the other seven input poses. Target poses project the map into three unseen images at offsets 15, 45 and 75. Two are intermediate views and one is beyond the sweep. The [benchmark calibration and units](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf) define the scoring camera. We used the nearest pose and registered depth within 20 ms, without lens distortion correction.

| Inputs | Mean camera position error | Mean rotation error | Coverage | Within 10 cm |
| --- | ---: | ---: | ---: | ---: |
| RGB | 17.2 cm | 4.58° | 97.2% | 18.2% |
| RGB + one range | 18.9 cm | 4.58° | 98.5% | 40.3% |
| RGB + intrinsics | 11.9 cm | 2.94° | 95.7% | 28.3% |
| RGB + intrinsics + one range | 11.5 cm | 2.94° | 96.5% | 53.1% |

These scores evaluate the point maps before meshing. Coverage counts valid target pixels with any prediction. The 10 cm score counts missing predictions as failures. Both are means over 33 views. The anchor uses the median of the nearest 11 × 11 range patch to image center with 80% valid pixels. One range helps surface depth on average but can worsen trajectory scale. These are development results from one office, with no full-loop alignment. In the [estimated](office-rgb.json) and [calibrated](office-calibrated.json) reports, `map_1` projects only the first depth map from the joint eight-image inference, and `map_8` fuses all eight. Values are coverage and fraction within 10 cm, in that order.

```bash
python examples/evaluate_office.py build/real/rgbd_dataset_freiburg1_room --model-dir build/room-model -o build/office-rgb.json
python examples/evaluate_office.py build/real/rgbd_dataset_freiburg1_room --model-dir build/room-model --calibrated -o build/office-calibrated.json
```

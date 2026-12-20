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

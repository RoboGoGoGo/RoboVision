# RoboVision Studio

Use **Library** to compare a source image with its 3D asset and inspect collision geometry. Use **VLA data** to review the robot observations, instructions and actions collected with that asset. **More tools** opens Live camera, Runs, Scenes, [Survey](http://127.0.0.1:3020/?view=survey), [Gaussian splats](../docs/gaussian.md) and Controls. Studio reads local results. The separate LeRobot indexer creates playback files on demand.

![Product inputs, fitted projections and exported models](../docs/twins.webp)

[Room assembly](../docs/assembly.md) opens a photo comparison or catalog layout. Switch between **Layout** to edit poses freely and **Physics** to test drops and contacts in RoboPhysics.

## Run locally

Use Node.js 22.13 or later and npm. From the repository root run

```bash
make run
```

Open [127.0.0.1:3020](http://127.0.0.1:3020). Use `make run PORT=3040` to choose another port. The first launch installs the locked npm dependencies. Without Make, change into `studio`, run `npm ci --no-audit --no-fund` and then `npm run dev`. For a production build use `make preview`. The app needs a local Node server for indexing files and seeking inside video shards.

The examples include reduced, vertex-colored GLBs, renderings of the original meshes, isolated source crops, reference-mask comparisons, two YCB-Video scene previews and a simulated drawer episode. The scene previews keep object poses, proxy boxes, frame regions and validation results. The drawer preview keeps all 313 observations and 3,120 simulated commands. The small WebM replaces the original observation images in this example. See [NOTICE](../NOTICE) for data attribution.

## Inspect separated objects

Open **Scenes** and search for **Room layers** after [splitting a scan](../docs/room.md#separate-objects-from-a-flat-support). Compare the background with the assembled room from the same viewpoint. Select a body to preview a lift, inspect its collision shape or download its GLB and GGG. The preview leaves the saved files unchanged. Physics checks cover the selected bodies on one plane. The room background is visual only.

## Live camera

Open [Live camera](http://127.0.0.1:3020/?view=camera) in a WebGL 2 browser. **Photo** is the default. Choose **Start camera**, frame the room with the counters and floor visible, then choose **Take photo**. Preview runs in the browser until you press the shutter. Studio sends one JPEG up to 1920 pixels on the long edge (4 MiB maximum) and releases the camera. The photo remains beside the 3D result. Use **Show detections** to see source boxes, or **Retake photo** to open a new preview. **Try sample** uses an indexed kitchen photo with the selected mode.

Photo mode runs full-size Grounding DINO and SlimSAM with separate fixture and furniture prompts. If installed, Mask R-CNN adds detections and CLIP helps rank compatible RoboAssets designs. Studio fits the same detections with each local Depth Anything V2 Metric Indoor model. It checks static contacts and compares projected part outlines with the detector masks, giving extra weight to furniture. Without OpenCV the comparison uses bounding boxes. The summary identifies the selected depth model and number of usable layouts. The fit is an estimate. Hidden surfaces, actual dimensions and missed detections still require review.

Studio runs a local Python process from the RoboVision root. Use a Python environment with `robovision[vision,mesh]` and the local weights from the [fitted kitchen worker](../README.md#keep-the-kitchen-models-loaded) in `build/models/grounding-dino-tiny`, `build/models/SlimSAM-uniform-77` and `build/models/depth`. Studio uses `runs/catalog-clip.npz` when present. Set `ROBOVISION_PYTHON` in `studio/.env.local` to the interpreter path if `python3` uses another environment. An optional `ROBOVISION_CAMERA_PATH` overrides the worker’s Python module search path and should include `src`. Restart Studio after changing the environment.

For the full photo setup install `robovision[vision,mesh,camera]`. Keep the Small model in `build/models/depth`. Optional Base and Large checkpoints go in `build/models/Depth-Anything-V2-Metric-Indoor-Base-hf` and `build/models/Depth-Anything-V2-Metric-Indoor-Large-hf`. CLIP requires `build/models/clip` and an index with text embeddings. Mask R-CNN uses `build/torch/hub/checkpoints/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth` or the Torch Hub cache. Photo and Live have independent workers and neither saves a photo or a scene. Hiding the tab or navigating away stops capture.

### Inspect a kitchen from another angle

Run `robovision surface runs/fitted/galley --depth-model da3 --device cuda -o runs/visible` on a saved kitchen with the [depth model installed](../README.md#predict-a-nearby-view-from-a-photo). Refresh **Scenes**, open the kitchen and choose **Photo mesh**. Studio matches exports to every version of the same photo by its file digest. Orbit slightly to see depth errors and gaps where the camera could not see behind objects. The downloadable GLB contains the full photo. Keep it private if the source is sensitive.

Switch to **3D scene** to inspect the separate fitted objects and collisions. The photo mesh has no collision geometry and its estimated scale can differ from the fitted room.

### Compare placement reviews

Run [kitchen-review](../README.md#review-kitchen-placements-with-a-local-vision-language-model) on a saved kitchen. Refresh Studio and search Scenes for `Qwen3-VL` or `Geometry`. Versions of the same photo share a card. Switch between the fitted room and each reviewer in the inspector. **Placement review** lists proposed objects, the decisions and projected mask overlap for accepted edits. Scores reuse the source mask. They do not verify that a label is correct. Select a row to inspect its source region or choose **3D scene** to inspect its placement. A declined proposal can refer to an existing object or to an unplaced detection.

### Continuous updates

Select **Live** before starting. **Stop camera** releases the device and leaves the last result on screen. Keep the camera stationary. The first usable frame sets the camera intrinsics, depth scale, estimated height, floor orientation and room axes. The session reuses the extra furniture masks from that frame. The main detector still runs on every update. Reset the world to rescan after moving furniture. **Reset world** starts a new coordinate frame without closing the camera. **Reset view** returns the orbit to an approximation of the source camera with a level horizon. A low-resolution brightness pattern helps detect large changes in viewpoint. Smaller movements can still cause drift. The tracker has no moving-camera SLAM.

| View | What to inspect |
| --- | --- |
| Anchors | Support links to the floor, inferred wall, shelves, appliances and other objects. Amber marks a temporarily missing object. |
| Coarse | Oriented boxes at the tracked poses. Studio receives this layout before mesh export and static validation finish. |
| Assets | Current detections with their single-frame mesh and pose. |
| Refined | Stabilized layout with retained structures, filtered local poses and higher-confidence asset replacements. |

Select an object to highlight it in 3D and on the paired source image. The inspector traces its parent chain. Offsets are in metres from the parent's bottom center to the child's bottom center, in the parent's yaw frame. A world anchor means the support is unknown. The score averages detector confidence across observations. It does not measure pose accuracy.

Within one session, RoboVision matches detections one-to-one using category, mask bounds, color distribution and 3D distance. It holds a missing track for three successful updates. A movable object needs two consecutive observations on a new support to switch anchors. Similar or fast-moving objects can still exchange IDs. Structures stay fixed. Scale, contacts and wall mounts remain estimates.

The browser sends one JPEG at a time, up to 640 pixels on the long edge. The worker streams a box layout and then a mesh result. Detailed views keep the last complete scene visible during refresh. The displayed update time includes transfer and 3D loading. Reconstruction time covers Python processing after startup. The worker retains up to three worlds in memory and expires idle sessions after 60 seconds. A fresh camera start creates a new session. Studio requests no audio and saves no camera recording or scene. Live previews run static contact checks with physics stepping disabled. Use the [photo pipeline](../README.md#build-a-kitchen-from-a-photo) for persistent simulation assets.

## Connect local data

The default data folder is `runs/` at the root of RoboVision. To keep results where they already live, create the ignored file `studio/.env.local`. Use absolute paths or paths relative to `studio/`, separate folders with the platform path delimiter and restart the app after editing the configuration. This example uses Unix paths.

```dotenv
ROBOVISION_RUNS=../runs:../build/rgb:../build/refined:../build/calibrated:../build/masks:../build/video-results:../build/pick/episode:../build/hub/droid_100
ROBOVISION_VIDEOS=../build/hub/uco3d
```

Only point Studio at trusted result directories. The server binds to the loopback interface. It checks the request host and origin and serves only registered media keys. Local paths, recordings and exports can contain private data. Keep them out of version control. Bookmark IDs are stored in the browser. Links identify items in this local catalog and require access to the same files.

| Local output | How Studio uses it |
| --- | --- |
| `scan.json`, `model.glb`, `model.ggg` | Group siblings as a run. Open the GLB and inspect its physical proxy and report. An optional adjacent `preview.webp` supplies the grid image. Scans with no benchmark stay unscored. |
| `progress.json`, `scores.json` | [evaluate_uco3d.py](../examples/evaluate_uco3d.py) publishes progress before each clip and final scores after the run. The monitor checks visible tabs every eight seconds. **No update** means more than two minutes have elapsed since the last progress report. A large clip may still be in progress. |
| `scene.json`, `assets/` | Load each placed object in its Z-up coordinate system. `recording.json` adds timed RGB frames, boxes and masks. `validation.json` adds the reported placement checks. An absent report is shown as unchecked. |
| `episode.json`, `steps.jsonl`, `observations/` | Play the recorded timestamps. State and action vectors remain optional. Studio checks the step checksum, shape, ordering and terminal observation before displaying actions. |
| `discovery.json` with optional `parts.json`, `model.ggg` and `preview.glb` | Review independent motion, simulated travel checks and learned responses. Studio reads the fixed filenames and checks the referenced file digests. |
| LeRobot v3 folder with `.robovision/index.json` | Seek directly into local camera shards. Switch cameras at the same observation and inspect the recorded vectors. |

The index looks up to five levels below each configured folder. Point directly at deeper result folders. Local collections replace the bundled examples independently for scans, scenes, episodes and controls. **Live** toggles background checks. **Refresh** in [Runs](http://127.0.0.1:3020/?view=runs) requests an immediate rescan.

### Review catalog matches

Choose **Matches** or **Review matches** in Library to open [the local comparison grid](http://127.0.0.1:3020/?view=matches). Studio discovers `matches.json` from the [catalog evaluation](../docs/catalog.md) in any configured results folder. The newest evaluation opens first.

The default view uses CLIP with measured size estimates when available. Change the matching method to compare visual features, CLIP or recorded tracks. Select **Wrong type** to isolate misses. Open a pair to rotate any of its top five designs, inspect dimensions or download GLB and GGG files. **Nearest view** shows the rendered angle used for the original suggestion's silhouette check. The simulation and silhouette results apply only to that design.

**Open fitted asset** links to the original product fit through its scan checksum. Matches stay separate from the fitted Library and VLA episodes.

### Inspect a product fit

**Pairs** shows each masked source crop beside its converted 3D asset. Click the crop to compare the input and the model at the same camera angle. Click the asset to rotate it and inspect its collision shape. The caption identifies the conversion method. **3D models** and **Source** show one side at a time. A fit without a recorded pair keeps its single preview.

Library opens the current product release when a configured root contains a matching `products.json`. Each object in that file identifies one fit by `scan_sha256`, the digest of its exact `scan.json`. Entries appear in file order. Optional `display_name` and `overview_sha256` fields supply the card name and a verified `overview.png`. The comparison view continues to use the camera-aligned preview. Point Studio at the extracted asset pack root to use its product list.

The optional `roboassets_version` identifies the design release in the inspector. A product can point to an earlier fit through `previous.scan_sha256`. When that scan is also present, its episodes remain available under **earlier fit**. Episode playback opens the exact model used for the recording.

Choose **All product fits** to see experiments and newly added scans, newest first. Without a matching release, Library opens all fitted products. To inspect an older benchmark, choose **More tools → Runs**, select the run and click **Open library**. Saved scans keep their own cross-run view.

### Choose which recordings to review

**VLA data** lists local recordings and indexed datasets. A match to a
Library asset can put a dataset first. That match identifies the source
scan. It does not establish task success or demonstration quality.

Choose **Episode source**, then **With instruction** to focus on labeled
episodes. Check that the requested action is visible, compare starts and
outcomes, and inspect repeated commands before counting examples. Multiple
windows from the same trajectory share observations and commands.

To hide one LeRobot dataset without moving its recordings, rename its
`.robovision/index.json` to an unused name such as
`.robovision/index.archived.json`. Refresh Studio and reopen **VLA data**
without a dataset filter. Restore the original name to show it again.
Rebuilding the index also makes that dataset visible. The recordings,
camera files and Library scans stay in place.

### Follow an asset into VLA data

When an episode index includes a matching `scan_sha256`, Studio links that episode to the corresponding released asset. Select an asset with an episode count and click **View VLA episodes** to see its simulated demonstrations. Or open [VLA data](http://127.0.0.1:3020/?view=episodes), choose an asset and search by instruction. The first dataset with a matching release opens by default. The source selector still lists the other recordings. Open an episode and click the asset name to return to its 3D model.

Open [Fitted products](http://127.0.0.1:3020/?run=products) after a [twin export](../docs/twins.md). Search for the supplied name, detector prompt or chosen RoboAssets reference. **Compare** pairs the original crop with a projection of the saved mesh when the export used `--preview`. Check the input overlap, alternatives and size source before using a fit. A shape substitute borrows geometry. Even a close appearance match leaves the product identity unverified. Studio hides camera paths for independent profile fits.

The collision view uses the native boxes or polygonal radial sections, including changes in neck and cap width. [Product orbit evaluation](../examples/evaluate_product_orbit.py) with `--preview` also writes 24 later frames under `.robovision/<scan>/` next to the scan folder. Point Studio at the parent folder. It checks the scan digest, input frames and visual asset ID against the evaluation and verifies both comparison images when serving them. Only held-out projections contribute to the library score.

### Inspect moving parts

Open [Controls](http://127.0.0.1:3020/?view=controls). The bundled synthetic panel works without Python or a model download. For a local result, run [discovery](../README.md#discover-independent-controls-in-one-recording) with an output under `runs/`. A `discovery.json` alone is enough for a recording with no accepted controls.

- **Replay** moves the links using their measured coordinates. Choose a joint or indicator and drag the frame slider. Arrow keys step by one frame. A gap hides that link. If source timestamps are unavailable, Studio uses the preview frame rate or 30 fps.
- **Travel** is normalized by the measured stroke. **Observed** is normalized indicator brightness. **Predicted** is the selected rule’s output with the learned delay and memory. The shaded area is held out. Select the split badge to jump there.
- **Try controls** starts at rest. Click the 3D part, use the named buttons, or move the position slider. Each change holds that pose through the delay. A second press can have a different outcome from the first. **Reset all** clears memory. Positions are set directly without a dynamics engine.
- **Collision** shows the native proxies. Orange marks the selected joint. For the regular view, `--appearance` adds source colors to the GLB. A result without a GLB uses the native parts. Keep previews with captured pixels private when appropriate.
- **Evidence** distinguishes logged interventions from observations. Check the reported fit and held-out errors separately. **Stops verified** means that an unloaded simulation reached both travel limits. Contact, force and behavior on a physical device need their own tests.

### Review predicted names

Add `--recognize` to `robovision object` or use `--labels names.txt` for a custom list. Open the run in **Library**, select **Filters → Object name → Review name** to find unresolved scans, or choose **Predicted name** or **Supplied name**. Search includes candidate names, so a search for *muffin* can also find a capture where the two leading choices were *cupcake* and *muffin*.

In the inspector, expand **Ranked names and votes** to see similarities, input frame votes and the closest outside alternative for custom lists. A label you supplied takes priority. Studio reads the report without changing the scan. [Evaluation and decision rules](../README.md#name-an-object-from-several-views).

To confirm or correct a name, choose **Review catalog name** on a checksummed local scan with recognition. **Download review** saves a small JSON file through the browser. It contains the name and scan digest, with no image or local path. Apply it when [exporting to RoboAssets](../README.md#correct-a-name-before-importing-into-roboassets). Studio keeps showing the original result.

### Compare a scan with a photo from your recording

Use `robovision object my-sweep.mp4 -o runs/tool --preview` or `scan.save("runs/tool", preview=True)`. In the **Library**, open the scan and select **Compare**. The masked source and the unlit GLB share a camera and crop. Their silhouette overlap is measured on an input view used for reconstruction. It does not contribute to held-out quality scores. Video frames are zero-based. Ordered photo numbers in the UI start at one.

The optional `source.webp` can contain private pixels, including anything the mask selected by mistake. Studio only registers it when the report identifies the paired thumbnails by SHA-256 and input index. For an existing textured camera scan without these images, `robovision preview runs/tool -o runs/tool/preview.webp` adds a grid thumbnail without rerunning inference. [Rendering options](../README.md#preview-a-scan-without-running-the-models-again).

### Compare reconstruction quality

Both **RGB video** and **Refined RGB** include previews of the same 52 sweeps. Open **Runs**, select **Refined RGB** and sort by **Largest drop** or **Largest gain**. Changes are percentage points of median silhouette IoU. The monitor pairs scans only if they have one matching original RGB run, object key, sequence and held-out frame numbers. Local runs can be generated using the [evaluation commands](../README.md#how-well-does-an-object-sweep-reconstruct-the-shape).

Select a scan and choose **Compare** for the source crop and both renders. In the report, **Camera refinement** shows whether the fit was used and the pixel error of tracked features. **Cloud within 5%** measures coverage of the reference points. **Surface within 5%** measures support for the mesh in that cloud. Input bars show agreement between masks and a coarse silhouette estimate. Rejected views appear in orange. These diagnostics measure different kinds of error.

### Review color against a test frame

Use the [texture evaluation](../README.md#check-the-exported-texture-on-held-out-video-frames) with `--appearance` to write matched previews. In **Runs**, sort by **Highest RGB error**. Select a scan and click one of the four held-out frames. Studio shows the rectified test photo, the full GLB’s unlit texture at the same camera and the silhouette overlay. The arrow buttons step between frames. The selected frame is included in the address, so a copied link reopens it in the same catalog.

The error is the mean absolute RGB difference from 0 to 255 over overlapping pixels only. A small overlap or a blurred texture can give a misleadingly low error. The compact example viewer uses simplified display meshes, while the comparison images come from the full reconstructions. Studio ties the local `.robovision/<category>/` previews to the model digest in the score report. The original GLB and GGG stay separate from the test images.

If you evaluate the same clip with `--texture patches --appearance` in a separate directory, load both directories. Studio shows both GLB projections for a matching test frame and reports the before and after color errors. It requires a unique comparison with matching cameras, proxy checksum, shape statistics, support assumption, test frame indices and overlap. A different camera fit or base makes this a different geometry experiment.

### Source video

`ROBOVISION_VIDEOS` points at the root that contains the uCO3D `family/category/sequence/rgb_video.mp4` hierarchy. Studio joins clips by the sequence in the score report. The browser reads compatible MP4s with byte-range requests. For older MP4V files, set `ROBOVISION_FFMPEG` to the absolute path of an existing FFmpeg executable that supports VP9 and MJPEG. For example, find the executable using `command -v ffmpeg` and paste the resulting path into the configuration.

The optional decoder pipes a selected still or a 15 fps WebM preview to the browser, with at most three simultaneous processes and two minutes per stream. It does not write a transcoded video to disk. This compatibility path is specific to the object clips. LeRobot camera shards use the browser’s native decoder.

### Index an existing LeRobot dataset

Use the Python environment with [RoboVision’s LeRobot extra](../README.md#stream-robot-commands-from-hugging-face) and run the following from the repository root. The dataset must already be on disk.

```bash
python studio/scripts/prepare_episodes.py build/hub/droid_100
```

Include that dataset directory in `ROBOVISION_RUNS`. The indexer writes `.robovision/` with a small thumbnail per episode, compressed state and action arrays, camera offsets and a manifest. Original videos and Parquet files stay in place. Rerun the indexer when the dataset changes.

The player preserves missing instructions. A labelled episode with `N` observations, action supervision and a horizon of `H` intervals contributes `max(0, N − H)` unpadded windows. A window in the simulated drawer episode has ten commands per interval. The last observation has no next command. Displayed channel names come from the recording. Their units and controller semantics depend on the source.

## Review controls

- Press `/` to focus search. Escape clears search, closes a dialog or returns to the collection. Left and right arrows move between items outside an active control.
- Drag a model to orbit, scroll or pinch to zoom, and right-drag to pan. With the canvas focused, use the arrow keys, `+`, `-` and `0` to rotate, zoom and reset.
- Switch **Color**, **Clay**, **Wireframe** and **Collision** to inspect geometry and proxies. **Camera path** shows retained camera poses. Click a test frame to review missing and excess pixels. A high overlap can coexist with wrong depth or unseen surfaces.
- In a scene, choose an object in the list or the 3D view, then use **Isolate selected object**. Check the source regions and support relations. Detector labels can be wrong even when the region is correct.
- In the episode player, click a signal channel and drag across its graph. Space toggles playback. Comma and period step through observations when focus is outside an input or button.

## Local validation

```bash
make check
make browser-test
```

The browser suite uses an existing Playwright Chromium installation or a Chromium executable selected with `CHROMIUM_PATH`. It launches an isolated local production server and tests the included examples, including GLB downloads, rendering, navigation, accessibility and terminal playback. Screenshots go to the ignored `studio/test-results/` directory. The optional `STUDIO_LOCAL_TEST=1` variant expects the full uCO3D preview evaluation and local scene and episode results. Keep screenshots containing private recordings local.

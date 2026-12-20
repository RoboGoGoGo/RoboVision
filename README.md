# RoboVision

**Turn photos and video into simulation assets and robot training data.** Start with one object. Match its shape and colors to a RoboAssets design, or build it from simple solids. Check the model against the source before collecting robot actions in simulation.

![A rendered milk bottle and three real products with their masked inputs, fitted projections and exported models in another camera](docs/twins.webp)

## Choose the reconstruction

| Input | Start with | Check before simulation |
| --- | --- | --- |
| Kitchen photo | [Assemble a virtual kitchen](#build-a-kitchen-from-a-photo) with `scene --kitchen` | Review masks, unplaced detections, surface heights and physics checks in Studio. |
| Bottle or can | [Fit a product](docs/twins.md) with `robovision twin` | Compare the shoulder, cap and silhouette across views. Confirm size and whether the cap must move. |
| Rectangular package | Build a cuboid from [one photo](#rebuild-a-box-from-one-photo) or [video](#rebuild-one-box-from-video) | Measure one edge. Use `box` for photographed faces or `twin` for clean color regions and supplied lettering. |
| Calibrated RGB-D recording | Fit [a connected assembly of blocks](docs/twins.md#choose-an-input) with `twin --method blocks` | Inspect the contact surfaces and any hidden volume that the fit filled in. |
| Irregular rigid object | [Reconstruct from calibrated views](#reconstruct-a-shape-outside-the-catalog) | Compare a new camera angle and inspect the collision blocks in narrow gaps. |

## Match a product or build it from solids

From the repository root, use a Python 3.12 environment with Git installed. Try the included examples on CPU. The milk bottle uses three renders of a known library design. The comparison image above uses the calibrated focal length for each render. The flask and sugar box use real images.

```bash
python -m pip install -e '.[camera,mesh]'
robovision twin examples/images/twin/view-*.png --preview -o runs/bottle
robovision twin examples/images/twin/flask-*.png --family flasks --label "water bottle" \
  --intrinsics 620.65 620.65 320 180 --palette library --preview -o runs/flask
robovision twin examples/images/box/sugar.png --mask examples/images/box/mask.png \
  --intrinsics 1066.778 1067.487 312.9869 241.3109 --longest 0.176 \
  --label "sugar box" --mark SUGAR --preview -o runs/carton
robovision asset runs/bottle runs/flask runs/carton -o runs/products
```

**Working with clutter?** Install the optional `vision` extra. Replace `--mask examples/images/box/mask.png` above with `--find "sugar box"` or `--at 330 213`. [Select an object by text or a point](docs/twins.md#select-an-object-in-clutter).

**Moving the camera around a stationary bottle?** Install `.[vision,metric,mesh]` and run `robovision twin bottle.mp4 --find "water bottle" --orbit --preview -o runs/steel`. The joint fit keeps the cap at one end throughout the clip. On one real video, median silhouette overlap on 24 later views reached 92.1%, compared with 61.2% for the earlier mesh. [See both assets, their inputs and the contact shape](docs/twins.md#fit-one-stationary-bottle-across-a-video).

**Read `twin.json` before using the result.** A built asset includes `model.ggg`, `model.glb` and a checksummed `scan.json`. A review result explains why the fit failed and lists available candidates. In a single photo the apparent size depends on distance. Set `--height` and/or `--diameter` in metres for a round product, and supply `--mass` and `--friction` when known. The report distinguishes a borrowed design from the object label. A reference does not establish a brand, contents or weight.

## Explore the results in RoboVision Studio

Run `make run` from the repository root with Node.js 22.13 or newer and npm. Studio reads `runs/` by default. [Connect other folders](studio/README.md#connect-local-data) if your results live elsewhere.

- **[Library](http://127.0.0.1:3020/)** pairs each source crop with its converted 3D asset. Click the crop to compare the model at the input camera angle. Click the asset to rotate it, inspect collision geometry or download the files. Choose **All product fits** for new experiments.
- **[VLA data](http://127.0.0.1:3020/?view=episodes)** shows instructions, camera observations, state and actions. When a Panda export and a released asset share the same scan digest, the asset links directly to those episodes. [How to link an export](studio/README.md#follow-an-asset-into-vla-data).

With no local results, Studio shows bundled examples. **More tools** opens Live camera, Runs, Scenes and Controls.

## Collect simulated robot actions

Use a rebuilt package to collect new front and wrist RGB, language, robot state and controls. A Panda grasps the saved collider in RoboPhysics. The cameras show its GLB. The source photo or video supplies the object. Each action comes from the simulated controller. [A bottle wider than the gripper](docs/panda.md#grasp-a-bottle-by-its-fixed-cap) can be lifted by its fixed cap when the shoulder and neck allow the fingers to clear it.

```bash
python -m pip install -e '.[panda]'  # Python 3.11 or 3.12
robovision panda runs/carton --workers 4 -o runs/panda-carton
robovision panda-audit runs/panda-carton --workers 4
```

[Watch a learned policy move a video-derived box](docs/panda-transfer.webp) · [Read the training data and reproduce the transfer test](docs/panda.md)

To use these recordings in LeRobot v3, install `.[panda-export]` in a separate Python 3.12 environment and run `robovision panda-export runs/panda-carton -o runs/carton-rgb`. The default export checks every decoded RGB frame against the original. It selects successful training demonstrations, preserves the final command and keeps the post-action image outside the training rows. See [export and verify a training set](docs/panda.md#export-and-verify-a-training-set).

To review the export, run `python studio/scripts/prepare_episodes.py runs/carton-rgb` with the `.[lerobot]` extra installed. Select that dataset in **VLA data**. For actions recorded on a real robot, see [importing LeRobot datasets](#stream-robot-commands-from-hugging-face).

## Reference

<details>
<summary>Box geometry and face textures from photos or video</summary>

## Rebuild a box from one photo

![Input sugar box, second photograph and the reloaded GLB projected into the second camera](docs/box.png)

From the repository root, install the camera and mesh extras. The included example uses one YCB-Video photo, a saved detector mask, calibrated intrinsics and a 176 mm longest edge. It runs on CPU without downloading weights.

```bash
python -m pip install -e '.[camera,mesh]'
robovision box examples/images/box/sugar.png --mask examples/images/box/mask.png \
  --intrinsics 1066.778 1067.487 312.9869 241.3109 --longest 0.176 \
  --preview -o runs/sugar-box
```

**For your own package**, photograph the whole closed box from above and to one side. Keep the horizon nearly level and show the top and two sides. Use a plain background, a transparent PNG or a white-on-black mask. Keep small print in focus. Use the actual camera calibration if available. Otherwise the command estimates it and records the method in `scan.json`.

```bash
robovision box my-box.jpg --longest 0.24 --mass 0.42 --preview -o runs/my-box
```

Replace the example length in metres and mass in kilograms. A single view cannot determine absolute scale. With `--longest`, X follows the shorter horizontal edge and Z is vertical. For accurate contact dimensions, replace `--longest 0.24` with measured `--size 0.24 0.16 0.08` in X, Y, Z order with Z vertical. This also works for a front view that hides the depth. Set `--friction` and `--finish` if known. The default paperboard mass and friction estimates can be far off for filled packages.

The fit projects eight corners onto the silhouette, then checks nearby color edges for coarse masks. Each visible plane gets its own perspective correction. Hidden faces use the median foreground color. Small print on a foreshortened side can still be blurry. Use this for rigid cuboids. An open box needs a different collision model.

Open the scan in **Studio → Library** or load `robovision.Node.from_scan("runs/sugar-box")`. Keep `model.glb` (textured visual), `model.ggg` (physical asset) and `scan.json` together. The optional preview saves source pixels. Use a new output directory for each scan.

**Real photo check.** This example fitted 87.3 × 176 × 36.2 mm, with the middle dimension supplied. The saved GLB reached **86.9% median silhouette IoU** in the other 74 cameras of YCB-Video scene 49. The [evaluation](examples/evaluate_box.py) uses the recorded camera motion without realigning the box to the other masks. The comparison above shows frame 521. This measures one object's projected shape and placement. It does not establish that its dimensions or mass are exact.

```bash
python examples/evaluate_box.py runs/sugar-box /path/to/ycbv_test_bop19.zip --preview comparison.png
```

### Rebuild one box from video

Move the camera around a stationary, closed package in a textured scene. Start with a tight white-on-black mask. Keep the horizon level or supply `--up X Y Z` in first-camera coordinates (right, down, forward). Provide a length in metres to scale RGB video. An existing recording with sensor depth or a measured baseline already has scale.

```bash
robovision box orbit.mp4 --mask first-mask.png --longest 0.176 --label "sugar box" \
  --intrinsics 1066.778 1067.487 312.9869 241.3109 --record --preview -o runs/orbit
robovision box runs/rgbd-recording --select object_001 --label "sugar box" \
  --record --preview -o runs/depth-carton
robovision asset runs/orbit runs/depth-carton -o runs/packages
robovision scenario runs/depth-carton --steps 100 -o runs/carton-scene
robovision demonstration runs/orbit --instruction "Inspect the sugar box." -o runs/inspection
```

The solver fits one cuboid to the registered masks and image edges. It needs at least three views, 4° of parallax and median input mask overlap of 90%. It drops views below 85%. With a single ruler measurement and unknown up direction, the solver also checks a fit from the initial mask against triangulated foreground features and all tracked views. This can correct accumulated drift. If tracking fails later, the earlier views still have to pass the same geometric checks. `scan.json` lists the fit decision, retained views, tracking recoveries, any early stop and the source view for each rectified face.

Use `--record` to save full retained frames, sensor depth when available, masks, timestamps and a one-object scene. The support plane is the inferred box base. Each pose is an estimate for a stationary object. The inspection episode has no action labels. In Python, `robovision.fit_box_views` accepts masked frames and an optional `Registration` relative to the first camera.

**Video check.** On the 60-frame MJPEG input from [real_capture.py](examples/real_capture.py) for YCB-Video scene 49, the example mask plus a 176 mm edge gave 87.4 × 176 × 36.1 mm. The recorded depth track gave 86 × 169 × 36 mm without a supplied length. On the same 15 withheld views, median silhouette IoU was 86.8% for RGB, 80.9% for depth and 80.7% for the earlier depth mesh. The first photo reached 86.9%. Selecting the box from the compressed video with `twin --find "sugar box"` gave 76.1%. Small mask changes can shift the inferred depth even with good input overlap. Pass `--video-split` to [evaluate_box.py](examples/evaluate_box.py) for this split. Use only the 60 input frames for reconstruction.

[Across 23 overlapping clips](docs/box-orbits.json), 14 passed the checks, up from 12 before the first-view check and tracking recovery changes. Among the 12 common exports, median full-silhouette IoU on withheld views rose from 78.5% to 91.9%. Seven improved, four tied and one declined. These clips come from five scenes and use annotated first masks, known calibration and rounded model lengths. They are a development comparison. [Reproduce the evaluation](docs/twins.md#reproduce-the-checks).

</details>

<details>
<summary>Studio tools, earlier screenshots and reconstruction comparisons</summary>

![RoboVision Studio showing reconstructed objects, per-scan silhouette quality and camera and mask settings](docs/studio-library.png)

| View | What to check |
| --- | --- |
| [Library](http://127.0.0.1:3020) | Search by name or sequence, filter for weak scans, switch to source crops and save bookmarks. Open a scan to orbit the mesh, inspect the collision boxes and camera trajectory, or compare the held-out frames. |
| [Runs](http://127.0.0.1:3020/?view=runs) | Check evaluator progress, failed objects, median overlap across frames and per-scan scores. Select **Needs review** to see the lowest-scoring objects first. |
| [Scenes](http://127.0.0.1:3020/?view=scenes) | Choose a recording and method. Select a placed object in 3D, inspect its pose and dimensions, then check its support relationships and the corresponding regions of the source frames. |
| [VLA data](http://127.0.0.1:3020/?view=episodes) | Scrub observations and recorded commands together, switch cameras, inspect individual action or state channels, and count training windows for a chosen horizon. Episodes with missing instructions remain viewable and contribute zero language-conditioned windows. |
| [Controls](http://127.0.0.1:3020/?view=controls) | Replay a mechanism discovery, compare observed and predicted indicators, try new combinations and download the asset, plan or report. |

**Press the controls yourself.** Open **Controls → Try controls** in the included synthetic recording. Press Button 1, then release it. The green light follows the press. The pink light stays on. Button 2 clears the pink light and toggles the yellow one. Turn the dial halfway to dim the blue light. These are rules learned from the recording. The browser applies them to the chosen positions. It does not simulate contact forces.

![Studio showing a button press, a set/reset indicator and a replay plot with observed and predicted levels](docs/studio-controls.png)

**Review your own mechanism.** Write a [discovery](#discover-independent-controls-in-one-recording) under `runs/`. Select **Replay** to compare motion and brightness. The shaded region contains observations withheld from fitting the rule. **Collision** shows the shapes used for contact. Open the sections under **Evidence** below the plot for travel, axis, rejected candidates and held-out errors. An export with no accepted joints still shows the rejection report.


![Full local reconstruction of a flashlight with estimated scale and mass, geometric statistics and four held-out test projections](docs/studio-detail.png)

**What the scores mean.** A scan’s score is its median silhouette intersection over union on held-out frames. Orange marks extra pixels and blue marks missing ones. Strong starts at 75%, fair at 50%. For example, the RGB basketball exceeds 80% but has a tapered back when viewed from the side. Rotate the model before trusting the shape. The score cannot validate scale, mass, object names or functional behavior. In the scene screenshot below, the detector calls the yellow sugar box a book and the layout check flags an overhang.

**[Name objects across views](#name-an-object-from-several-views).** Add `--recognize` to compare up to eight masked views. Names with weak or conflicting evidence stay unresolved. The recognition report follows the scan into RoboAssets.

**Compare your own sweep.** With [the scanner installed](#scan-one-object-from-an-ordinary-video), run `robovision object my-sweep.mp4 -o runs/tool --preview`. Select the new scan in **Library** and open **Compare** to see a masked input photo beside the saved GLB from the same camera. This optional export contains source pixels. The comparison shows an input view and stays separate from the held-out scores.

**Use existing results.** Studio reads `runs/` in the checkout by default. Place exports there or point it at existing folders without copying files. In `studio/.env.local`, paths are relative to `studio/` or absolute. For example, if you already have the four [evaluation runs](#scan-one-object-from-an-ordinary-video), scenes, an episode and their local uCO3D inputs, use

```dotenv
ROBOVISION_RUNS=../runs:../build/rgb:../build/refined:../build/calibrated:../build/masks:../build/video-results:../build/pick/episode
ROBOVISION_VIDEOS=../build/hub/uco3d
```

Restart Studio after changing folders. It checks for new exports every eight seconds in a visible tab. The evaluator publishes `progress.json` and a final `scores.json`. The UI reads the files without starting a scan or training job. Open a full scan’s **Download** menu to save its GLB, GGG or JSON report.

| [Run monitor](docs/studio-runs.png) | [Scene inspection](docs/studio-scene.png) | [Robot playback](docs/studio-episode.png) |
| --- | --- | --- |
| ![Comparing RGB and calibrated evaluation results](docs/studio-runs.png) | ![Selecting an object in a tabletop recording](docs/studio-scene.png) | ![Drawer transfer with recorded robot controls](docs/studio-episode.png) |

The checkout includes **52 object sweeps in both RGB modes**, two tabletop scenes, a simulated drawer episode and an interactive panel with three controls and four indicators. The screenshots above also show full local exports. Example measurements come from the original reconstructions. Each collection falls back to examples when no matching local results exist. See the [Studio guide](studio/README.md) for local LeRobot indexing, MP4V playback, keyboard controls and validation. [Attribution and licenses](NOTICE).


**Compare both RGB pipelines.** In **Runs**, select **Refined RGB** and sort by **Largest gain** or **Largest drop**. Open a result and select **Compare**. The muffin below shows why the foreground matters. The original scan followed the towel. Rechecking image edges and camera geometry raised median silhouette overlap from 7.9% to 91.1%. The bottom still extends below the visible wrapper. Dimensions and mass are estimates.

![Studio comparing the source muffin, a mesh of the towel beneath it and the refined reconstruction](docs/studio-comparison.png)

**Inspect the texture.** In **Runs**, sort by **Highest RGB error**. Open a scan and select a held-out frame. Step through the test photos alongside the unlit GLB and the silhouette overlay. The flashlight below overlaps well, but the switch markings are broken. [How the comparison works](#check-the-exported-texture-on-held-out-video-frames).

![Studio comparing the held-out flashlight photo, projected GLB color and extra or missing silhouette pixels](docs/studio-appearance.png)

### How well does it work on real images and videos?

[**Photo comparison**](https://raw.githubusercontent.com/RoboGoGoGo/RoboVision/main/docs/real-review.zip) · [**Video comparison**](https://raw.githubusercontent.com/RoboGoGoGo/RoboVision/main/docs/video-review.zip) · [Video scores and physics](#what-changes-with-video) · [Detection results on 5,000 COCO images](#can-it-name-and-outline-the-object) · [52 real object sweeps](#how-well-does-an-object-sweep-reconstruct-the-shape) · [Get videos from Hugging Face](#public-video-data) · [Reproduce the tests](#real-image-checks)

Unzip the report and open `index.html`. Switch between **Centered models** to examine shape and **Original placement** to see the errors in the camera frame. White pixels overlap, orange pixels are extra and blue pixels are missing. The report runs locally.

![A power drill, sugar box, bowl and marker photographed from two viewpoints and reconstructed by four methods](docs/real-objects.webp)

In 12 real [YCB-Video](https://huggingface.co/datasets/bop-benchmark/ycbv) sequences, the photo pipeline matched 51 of 52 visible targets by mask. The RGB-only DA3 model got 38 diameters within 20% of the reference, yet only one object reached 0.50 silhouette IoU at its original placement in the unseen view. Camera calibration and one center-pixel range raised that to 39, full aligned depth to 45. The current depth video pipeline recovered 48 targets. Of the 52, 40 passed the unseen-view check. RGB video reached 9, rising to 34 with one axial depth reading per clip. Use measured depth when placement matters. Treat RGB-only scans as editable drafts.

These are selected examples of both successes and failures. The video can lose the front of the drill. The marker can acquire a wedge of background in a single view. Texture can smear across unseen sides. The meshes carry estimated collision shapes. A scan of a drill does not identify the trigger mechanism or motor behavior.

**Earlier in 0.13** · [Recover a moving object after occlusion](#track-through-occlusion-and-camera-motion), [retry saved tracks without a neural model](#track-through-occlusion-and-camera-motion) or [fit an opening drawer or door from video and one distance](#fit-storage-from-a-video-and-one-distance).

![The camera pans across two cups. ID 2 disappears behind two cartons, then returns with the same ID. The display compares raw and stabilized motion of the stationary blue cup.](docs/occlusion.webp)

In this [controlled test](examples/occlusion.py), the red cup disappears from the detections for nine frames and recovers its ID on frame 34. Background compensation reduces the blue cup's apparent displacement from 147 px to 0.32 px. The test uses renderer masks and a scripted camera pan. [Real footage still has gaps](#track-through-occlusion-and-camera-motion).

**Follow a cup into a cabinet.** The [example](examples/cabinet_graph.py) estimates the door angle from depth and detects when the gripper and cup move together. The labels with a question mark are hypotheses.

![A gripper lifts a mug, the door swings open, the mug enters the cabinet and the door closes. The strip below shows the fitted angle and event milestones.](docs/cabinet.webp)

This is a scripted RGB-D test with known models and renderer masks. The door moves independently. No angle or event labels enter the estimator. It fit all 92 frames with a maximum angle error of 0.94°. The starting layout passed 100 gravity steps. [Run the example and see where real footage breaks down](#follow-parts-and-interactions-through-time).

**From a recorded drawer to a simulated pick.** [Recover motion from a fixed camera](#turn-a-control-video-into-a-working-asset), transfer it to an interactive template and [try the robot task](#pick-a-block-and-close-the-drawer).

[![Simulated gantry opens a fitted upper drawer, picks the orange block, places it on the floor and pushes the drawer closed](docs/drawer.webp)](docs/drawer.mp4)

[Watch the full simulation](docs/drawer.mp4) · [Original recording on ArtModeling](https://artmodeling-iclr.github.io/artmodeling-iclr/assets/experiments/cabinet17.mp4) · [Controller source](examples/drawer_task.py)

The recording supplies the handle motion. Cabinet dimensions and camera scale are assumptions. A RoboAssets template supplies the case, tray and physical handle. The block and robot are added in simulation. Four fingertip contacts move the drawer and block. The controller reads the block position from the simulator once after opening.

**Tabletop video** · [Reconstruct tabletop stacks](#start-with-a-video), [estimate physical materials](#estimate-an-object-material) and [bake textures on CUDA](#color-markings-and-material-finish). On 12 calibrated RGB-D recording sequences, all 12 recovered scenes passed contact checks and 100 gravity steps, up from 11 in 0.9. [See the full results](#real-video-results).

[![A real box resting on another object, its reconstructed stack and a simulated drop of the collision blocks](docs/stack.webp)](docs/stack.mp4)

[Watch the corrected stack](docs/stack.mp4) · [Compare the overlap in 0.8](docs/ycbv-49.mp4) · [Watch another tabletop example](docs/ycbv-52.mp4)

In this [YCB-Video](https://huggingface.co/datasets/bop-benchmark/ycbv) sequence the yellow box rests on the red object. The solver uses their recovered heights and contact patches to place the box. The largest displacement in the 0.5-second stability test was 1.1 mm. The right panel shows a separate experiment dropping the collision blocks from 8 cm above the recovered layout. The original objects are stationary. The inputs include aligned depth, camera intrinsics and an up direction. RoboVision estimates masks and camera motion.

For still images, [fuse overlapping photographs](#fuse-photographs-of-one-object) or [rebuild the carton on CPU](#rebuild-the-carton-on-cpu) without downloading neural models.

![Three masked views of a milk carton and a new view of its reconstructed textured mesh](docs/multiview.png)

The [carton example](examples/carton.py) uses seven synthetic RGB-D views, supplied masks, camera intrinsics and an up direction. Three inputs are shown with the background removed. The right panel shows the reloaded mesh. RoboVision recovered a height of 223 mm for a 222 mm carton. The unseen back extends too far, giving a depth of 96 mm against 73 mm. The collision model passed a 100-step gravity check.

![A single calibrated input of a bridge, recovered lettering and arch from another angle, and the coarser contact blocks](docs/single-view.png)

The [single-view example](examples/single_view.py) reconstructs an unknown rigid object from one synthetic RGB-D image, its mask and a calibrated camera. The center and right views show the saved GLB and GGG reloaded at a different angle. The opening and lettering come from the image. The block approximation passed a 100-step RoboPhysics gravity check.

![A rendered desk, its recovered scene after reloading the files, and the same layout from above](docs/scene.png)

The [desk example](examples/desk_scene.py) uses rendered RGB-D, supplied masks, category labels and camera calibration. RoboVision estimates the object poses and sizes. The middle and right views show the saved assets reloaded in RoboGraphics. The desk surface and legs are approximations. The scene passed a 100-step simulation check. [Real photos are more challenging](#what-works-on-complete-photographs).

![Four rendered inputs and one drawn silhouette above new camera views of the five exported GGG objects](docs/gallery.png)

The first four inputs are synthetic views held out of the index. The rightmost input is a drawing. Each bottom view comes from **reloading the exported file** and moving the camera. The desk fan retains its switch, dial and airflow model. The vase has a new shape, an open neck and a collision surface inside.

| What you have | Command | What you get |
| --- | --- | --- |
| Saved recording | [`graph`](#follow-parts-and-interactions-through-time) | Object and part hierarchy, timed observations, relations and events |
| Moving camera, stationary objects | `video` | Tracked masks, camera trajectory, editable objects, preview and validation report |
| Overlapping masked photos | `fuse` | Estimated camera poses, textured GLB and GGG contact geometry |
| Video of a stationary object and a first-frame mask | `keyframes` | Selected views, tracked masks and a manifest for `fuse` |
| Indoor photo or RGB-D frame | `scene` | Editable Z-up objects, camera, relationships and validation report |
| A cluttered scene | `segment` | Object masks, individual cutouts and optional category proposals |
| Registered silhouettes or RGB-D views | `reconstruct` | Textured GLB, GGG collision model and provenance report |
| Fixed camera showing several moving controls | [`discover`](#discover-independent-controls-in-one-recording) | Measured displacements, stop transitions and one multi-link GGG |
| Scan or recorded scene with a moving part | [`parts`](#make-a-rigid-scan-interactive) | Reviewed links, collision shapes and controls for `asset` and `scenario` |
| Fixed camera, moving control | [`mechanism`](#turn-a-control-video-into-a-working-asset) | Travel, moving region, interactive template and optional physics check |
| Two part scans and a metric point track | `articulate` | A GGG fixture with a simulated slide or hinge |
| One photo, cutout or render | `rank` | A shortlist of distinct designs with similarity scores and nearest reference angles |
| A design you want to reuse | `fit` | A pinned GGG recipe with the design's parts, joints, materials and behavior |
| Side view, height and mass | `revolve` | A self-contained GGG body with generated geometry and optional interior walls |

[Search all 5,782 designs across 414 families](docs/catalog.md) with a local index built from eight views per design. Use a masked image, multiple views or a recorded object track. Add measured dimensions or a local CLIP model to improve product matching.

Without `--index`, the bundled CPU matcher searches **261 annotated designs, eight views each**. Optional pretrained MobileNetV3 features improve retrieval on the synthetic evaluation below. Image processing and inference run locally. Once the object is saved, downstream applications can use it without RoboVision or a neural model.

</details>

<details>
<summary>Recordings, object tracking, scenarios and robot demonstrations</summary>

## Try it with the included images

Use Python 3.10 or later and Git. The core install pulls a pinned public RoboAssets revision, NumPy, Pillow and SciPy. No GPU is required.

```bash
git clone https://github.com/RoboGoGoGo/RoboVision.git
cd RoboVision
python -m venv .venv
source .venv/bin/activate
python -m pip install .

robovision rank examples/images/fan.png --limit 3
robovision fit examples/images/fan.png --reference cooling_fan --height 0.40 -o fan.ggg
robovision revolve examples/images/vase.png --height 0.20 --mass 0.42 --wall 0.004 -o vase.ggg
```

## Process a recording once

The three exporters read the same `robovision/recording/1` directory. Run them separately, on another machine if needed. They reuse object IDs, masks, timestamps, calibration and any reconstructed geometry without running perception again. The original inputs can stay on the capture machine.

For a first run with the included RGB-D desk, use the [installation commands](#try-it-with-the-included-images) and install `.[physics]` for the gravity check.

```bash
robovision scene examples/images/desk/rgb.png --instances examples/images/desk/instances.json \
  --depth examples/images/desk/depth.png --depth-scale 0.001 \
  --intrinsics 697 697 479.5 319.5 --up 0 -0.8 -0.6 --camera-height 1.54 \
  --record -o build/desk-take
robovision asset build/desk-take -o build/library
robovision scenario build/desk-take -o build/workspace --steps 100
```

**Choose the input path by what moves.** The `camera` extra supplies video decoding and tracking. The `mesh` extra supports multi-view reconstruction. The `vision` extra supplies learned segmentation and monocular depth estimation. Raw inputs default to the hybrid detector and may download model weights on first use.

| Input | Capture command | What is retained |
| --- | --- | --- |
| One image | `scene --record` | RGB, masks, optional sensor depth and estimated layout |
| Moving camera around stationary objects | `video --record` | Selected keyframes, masks, camera trajectory, reconstructed objects and GLB skins |
| Moving people or objects | `record` | Regular frame samples, including pauses, track IDs, masks and optional depth |
| Fixed RGB-D camera observing a task | `record --snapshot` | The action recording plus the starting layout from the first frame |
| One calibrated opening stroke | `mechanism --record` | RGB, supplied depth if present, initial moving mask, control trajectory and interactive fixture |

For a single output, give the exporter raw input directly. `--keep-recording` saves the intermediate data. Omitting it discards that temporary copy.

```bash
python -m pip install '.[vision,camera,mesh]'
robovision asset examples/images/desk/rgb.png --scan-all --keep-recording build/photo -o build/photo-library
robovision scenario build/photo -o build/photo-workspace
robovision scenario walkaround.mp4 --keep-recording build/scan -o build/layout
robovision demonstration transfer.mp4 --instruction "Move the carton to the tray" -o build/episode
```

A walkaround requires overlapping views and a static scene. The layout covers observed objects. Complete architecture, unseen racks and clearance throughout a warehouse still require review. For camera calibration, aligned depth and explicit scale, use [the video options](#start-with-a-video).

## Track through occlusion and camera motion

Use `record` for a task video. When the camera moves, add `--stabilize` to estimate background translation, rotation and scale. This preserves the source images and their pixel coordinates. The tracker uses corrected motion to compare detections and the graph uses it to assess shared movement.

```bash
python -m pip install '.[camera,vision]'
robovision record task.mp4 --interactions --stabilize --stride 2 --max-gap 8 -o build/pan
robovision graph build/pan -o build/pan-graph
robovision demonstration build/pan --graph build/pan-graph \
  --instruction "Move the cup past the cartons" -o build/pan-episode
```

**Retry an earlier recording.** The `camera` extra is sufficient for `retrack`. It reuses the saved masks without downloading weights or running a detector.

```bash
robovision retrack build/pan --stabilize --max-gap 12 -o build/retry
robovision graph build/retry -o build/retry-graph
```

The original recording stays intact. The new one preserves RGB, depth and timestamps, has a new recording ID and identifies each source mask by `source_track`. Rebuild the graph and check any associated control log against the new ID. Retracking accepts unbound action recordings. Fixed-camera layouts and mechanisms retain their original model associations.

- `--max-gap` counts missing **sampled observations** and defaults to four. A longer gap allows additional recovery attempts. Optical flow, predicted position, apparent size and color help distinguish similar instances. Competing matches can still split identities. Recovery never fills in a missing mask.
- `center_px` is the measured image position. `stabilized_px` refers to the first frame of the current segment. `stabilization.anchor_from_image` is a 3 × 3 image transform. `delta_stabilized_px` in an episode is available only for adjacent, continuous observations. These units are pixels.
- Sparse background features are checked in both directions. A failed fit starts a new segment. A strong local mask match can keep its ID across a reset, while carry inference stops. Parallax, sparse texture and rapid turns can cause drift or resets. Use a smaller stride to reduce inter-frame motion. Use `--snapshot` or `--layout` separately for a fixed metric camera.

To reproduce the animation with a working RoboGraphics renderer, run `python -m pip install '.[camera,render]'` and `python examples/occlusion.py build/occlusion`. The example uses an orthographic camera and 60 frames, drops heavily occluded detections, changes detection order and checks the IDs and drift. It uses a 16-sample gap budget.

**Real video replay.** On the [RoboX-EgoTask](https://huggingface.co/datasets/RoboXTechnologies/RoboX-EgoTask) plate clip below, a 640 × 480 run with stride 2, threshold 0.24 and labels hand, plate, fork, spoon and dishwasher retained 165 observations. Stabilized replay reset 17 times and found plate carry candidates including frames 22–48 and 72–150. At stride 6 the same prompts produced 55 observations, 11 resets and no sustained plate carry. On the [robot clip](https://co-training.github.io/resources/rollout/rollout_panda_countertocab.mp4) the stricter tracker split the 85 samples into 86 IDs, up from 73 in 0.12. It still missed the can transfer. A separate run on the first 55 video frames, with stride 1, threshold 0.18 and prompts `green can`, `robot gripper` and `gripper fingers`, kept the can ID through frame 32. The graph proposed carries over frames 21–26 and 25–29 from two gripper tracks. The later placement still lacked a continuous track. These checks show sensitivity to sampling and detection quality. An ID recovery count alone cannot establish tracking accuracy.

## Follow parts and interactions through time

Run the [cabinet example](examples/cabinet_graph.py) with a working RoboGraphics renderer. It creates a recording, graph, animated preview, native asset catalog, scenario and observation-only episode. All three exports use the same recording ID.

```bash
python -m pip install '.[render,physics]'
python examples/cabinet_graph.py build/cabinet
```

To repeat the analysis on CPU, use the saved observations. The link maps the model part `case.door_panel` to the visible mask track `panel`. The graph command works offline with the core install.

```bash
robovision graph build/cabinet/recording --link case.door_panel=panel -o build/events
robovision asset build/cabinet/recording --graph build/events -o build/catalog
robovision scenario build/cabinet/recording --graph build/events -o build/room
robovision demonstration build/cabinet/recording --graph build/events \
  --instruction "Put the cup in the cabinet and close the door" -o build/transfer
```

```python
import robovision as rv

g = rv.SceneGraph.load("build/events", "build/cabinet/recording")
print(g.at(45)["observations"]["case"]["q"])  # radians
print(g.position("case.part.door_pull", 45))  # world XYZ in metres
for event in g.data["events"]:
    print(event["start_s"], event["end_s"], event["event"], event["object"])
```

| Source frames at 12 fps | What the graph inferred | Evidence |
| --- | --- | --- |
| 5–13 | Possible pickup | The gripper and cup rose together by over 3 cm |
| 22–31 | Door opened | Fitted hinge moved from the closed band to at least 80% travel |
| 63–65 | Possible release and placement | The gripper withdrew. The cup surface stayed inside the cabinet bounds |
| 75–84 | Door closed | Fitted hinge returned to the bottom 10% of travel |

`graph.json` uses `robovision/graph/1`. `nodes` and `edges` describe objects, joints, parts, interaction sites and their owners. `initial_relations` describes the reconstructed layout. `states` keeps source frames and times, visible measurements, joint transforms and per-frame relations. `events` contains intervals in both frames and seconds. Missing measurements break continuous tracks. `position` rejects an unobserved moving link or an unknown later free-body pose.

**Use your own video.** For RGB, install `.[camera,vision]`. The `--interactions` preset uses Grounding DINO and SlimSAM for hands, grippers, common objects, cabinets and controls. Add names with `--label`. Use `--backend grounded` with just your own labels for a narrower search.

```bash
robovision record workspace.mp4 --interactions --label spoon --stride 3 -o build/hands
robovision graph build/hands -o build/relations
robovision demonstration build/hands --graph build/relations \
  --instruction "Move the spoon" -o build/observations
```

**For a known fixture**, supply a saved `Scene` directory with the fixed camera calibration and correctly placed model. Align depth to the input RGB frames. Inspect the track names in `recording.json` and substitute your actual identifiers below. Automatic tracks have the prefix `track_` to keep them separate from model names.

```bash
robovision record task.mp4 --layout calibrated-scene --sensor-dir depth \
  --interactions -o build/known
robovision graph build/known --link case.door_panel=track_object_001 -o build/fitted
```

The fitter compares sampled surface points against 161 positions of a rectangular panel along a known hinge or slide. It rejects ambiguous fits, fewer than 64 valid pixels and median residuals above 15 mm. Use one panel per fixture. A `mechanism --record` take already has joint observations and needs no `--link`. Button templates also support press and release events.

**How to interpret the evidence**

- `part_of` comes from model geometry. `part_of_candidate` uses labels and at least 75% mask inclusion. Two successive observations are needed for a candidate hierarchy edge.
- `near_image` means outlines approach within 1.5% of the shorter image dimension, with a two-pixel minimum. With aligned metric depth and intrinsics, `near_3d` requires at least three distinct close surface matches within 25 mm. Neither proves force or grasp.
- Contact candidates require two observations. Carry requires repeated shared displacement. Pickup and placement require fixed-camera world measurements. A visible surface median inside a model bounding box can still lie outside its usable cavity. A disappearing object alone cannot establish placement.
- `--graph` checks recording identity, frame numbers and timestamps. A single-recording catalog stores parts and events per occurrence. A standalone GGG contains only its asset definition. `Scenario.graph` keeps observations separate from task goals. `Episode.info["graph"]` and per-step `relations` and `joint_states` keep inferred events separate from supervised [robot commands](#build-a-vision-language-action-episode).

**Earlier 0.12 checks without stabilization.** On [RoboX-EgoTask](https://huggingface.co/datasets/RoboXTechnologies/RoboX-EgoTask) clip `rec_egotask_7dae94e4_clip_0002`, two hand tracks produced plate carry candidates over frames 0–144 and 0–156. The run used 640 × 480 RGB, stride 12, threshold 0.24 and extra labels for fork, spoon and dishwasher. It produced 83 track IDs across 28 samples, including duplicates and fragments. On a [robot cabinet rollout](https://co-training.github.io/resources/rollout/rollout_panda_countertocab.mp4), the gripper and can appeared close but the can track fragmented during lifting. On the [ArtModeling drawer recording](https://artmodeling-iclr.github.io/artmodeling-iclr/assets/experiments/cabinet17.mp4), the fitted template crossed the opening thresholds from frame 59 to 70. These are individual checks. Camera motion, occlusion, scale and model alignment still matter. A complete human cup-to-cabinet transfer from uncalibrated RGB remains unverified.

### Enrich an asset library

```bash
robovision asset build/desk-take --select object_001 -o build/item.ggg
robovision asset build/desk-take build/scan -o build/combined
```

A saved `rv.Scan` directory containing `model.ggg`, `model.glb` and `scan.json` can be combined with other scans and recordings. The catalog retains the visual skin, scale source and physical assumptions. New scans include SHA-256 checksums for both models. Older scans without these digests are marked `unverified_scan_files`. Place a saved scan directly in a scene with `rv.Node.from_scan("build/scan", name="item", bottom=(0.3, 0.1, 0))`. No neural inference or mesh baking is repeated.

To scan what is visible, including objects with familiar labels, use `--scan-all`. For a photo with registered sensor depth, pass the pinhole intrinsics and the unit conversion. This example uses only included data and the `mesh` extra.

```bash
robovision asset examples/images/desk/rgb.png --scan-all \
  --instances examples/images/desk/instances.json \
  --depth examples/images/desk/depth.png --depth-scale .001 \
  --intrinsics 697 697 479.5 319.5 --up 0 -.8 -.6 --camera-height 1.54 \
  --keep-recording build/measured -o build/measured-library
```

- `--mesh` scans unknown objects and permits label-based templates. `--scan-all` skips automatic template substitution. Explicit reference overrides still take precedence. A failed mesh fit keeps a box with a warning. Unseen backs and collision shapes are estimates.
- On a raw photo, `asset` can retain objects even without a dominant supporting plane. It uses image vertical and an arbitrary origin in that case. `unanchored` means the placement is unsuitable for scene physics. Scenario export refuses it. Supply a measured up vector and camera height to establish the frame. `scene` keeps strict calibration by default and supports `--allow-unanchored` for extraction.
- Depth, reviewed masks and anchors are per-photo inputs. Use separate recordings to combine different calibrations in one catalog.

A `.ggg` destination requires one distinct definition. A directory produces a native clustered [RoboAssets](https://github.com/RoboGoGoGo/RoboAssets) catalog, a `library.json` occurrence list and available GLB skins. Identical binary definitions share one key. Different scans of the same physical item can produce different definitions. The library keeps labels and source track IDs for review. Nothing is published automatically.

```python
import roboassets as ra

with ra.ObservationLibrary("build/library") as library:
    for item in library:
        print(item.track, item.label, len(item.asset.parts), item.data.get("evidence"))
    first = next(iter(library))
    ra.build_collection("build/review", [
        ("capture/sample", first),
        ("reference/fan", ra.reference("cooling_fan")),
    ])
```

The reader runs with RoboAssets alone. `item.record()` checks the GGG checksum. `item.visual()` returns a verified GLB or `None`. For rendering, load `item.skin()` with the optional graphics dependencies. `library.search(event="open", mechanism="slide")` finds sliding objects with an opening event when exported with `--graph`. Use `library.get(recording_id, track)` to retrieve one observation.

Each new occurrence includes the scale source, geometry method, warnings and available fit diagnostics. A mask score describes a 2D prediction. Projected area describes texture coverage. Neither measures 3D accuracy. Check scale, unseen surfaces and physical parameters before curating an object. `build_collection` writes a new catalog with selected observations, skins and their evidence alongside native definitions. The example copies the first item for inspection. It does not certify it for simulation.

### Create a scenario

The scenario directory contains placements in metres with Z up, reusable geometry and proposed task goals. Camera frames and masks stay in the recording. An ordinary layout includes an editable `scene.json` with relationships. A mechanism export includes its GGG and aligned origin. Look at the validation result before using the world. The default layout check is geometric. `--steps` adds a physics probe.

```python
import robovision as rv

layout = rv.Scenario.load("build/workspace")
world = layout.world()
print(layout.goals)
# With RoboScenario installed, use its native success predicates.
for task in layout.tasks():
    print(task.name, task.success(world))
```

The adapter creates [RoboScenario tasks](https://github.com/RoboGoGoGo/RoboScenario) for raising free objects by 10 cm or moving joints through 80% of travel. These are suggested checks. Reachability, grasp success and the intended use of unfamiliar controls need separate verification. Recheck goals after editing poses. A physics world needs at least one simulated body or joint.

### Build a vision-language-action episode

A scan selects viewpoints. For a demonstration, keep timing and pauses instead. The following commands use a fixed camera, example calibration and aligned depth named by original frame number, such as `000000.png`. Depth scale is metres per unit. Omit `--snapshot`, `--up` and `--camera-height` for tracking alone. RGB-only tracking also works without the sensor directory or intrinsics.

```bash
robovision record transfer.mp4 --stride 2 --sensor-dir depth --depth-scale 0.001 \
  --intrinsics 600 600 320 240 --up 0 -0.8 -0.6 --camera-height 1.2 \
  --snapshot -o build/take
robovision asset build/take -o build/parts
robovision scenario build/take -o build/start
robovision demonstration build/take --instruction "Move the carton to the tray" -o build/visual
```

`recording.json` records original frame numbers, timestamps in seconds, the clock source, semantic labels, confidence scores, object IDs and payload hashes. Decoder times take precedence over nominal frame rate unless `--fps` overrides them. Fixed-camera depth tracks report medians of visible surface points. These can move with occlusion. Image-plane displacement also includes camera motion. Reappearing identities are marked, and the exporter skips motion across gaps.

Each `robovision/episode/1` folder contains `episode.json`, one row per observation in `steps.jsonl` and content-addressed RGB, depth and masks in `observations/`. The final row has no next command. `observed_change` describes what changed between observations. **Video alone supplies no robot action labels.** Such rows have `actions: null` and `action_valid: false`. Instructions are supplied by the caller.

For supervised examples add `--controls controls.json`. The log must match `rv.Recording.load("build/take").id` and contain one state for every retained frame. Use ordered channel names including units. Each nonterminal sample supplies a fixed number of command vectors for the interval beginning at that frame. Keep exact frame IDs even with a stride. The exporter checks identifiers, ordering, numeric values and dimensions. Sensor and robot clock synchronization must happen before conversion.

```json
{
  "recording": "<recording ID>",
  "source": "robot",
  "controller": "cartesian_velocity",
  "state_names": ["x_m", "y_m"],
  "action_names": ["vx_m_s", "vy_m_s"],
  "commands_per_step": 1,
  "samples": [
    {"frame": 0, "state": [0.2, 0.1], "next_frame": 2, "actions": [[0.1, 0.0]]},
    {"frame": 2, "state": [0.21, 0.1]}
  ]
}
```

### Replay a supervised episode

The [drawer example](examples/drawer_episode.py) starts from the [cabinet recording and calibration](#turn-a-control-video-into-a-working-asset). Download the video and copy the manifest as shown there. These commands reuse the same reconstruction across all three outputs.

```bash
python -m pip install '.[camera,physics,render]'
robovision mechanism build/drawer/drawer.json --record --validate -o build/drawer-take
robovision asset build/drawer-take -o build/drawer.ggg
robovision scenario build/drawer-take -o build/drawer-scene --steps 100
robovision demonstration build/drawer-take --instruction "Open the upper drawer" -o build/opening
python examples/drawer_episode.py build/drawer-take build/pick
```

The opening clip gave 120 real observations with no control log. The separate simulated pick gave 313 clean RGB observations at 30 ms intervals and 3,120 five-axis effort commands at 3 ms intervals. Resetting the simulation and replaying the exported commands reproduced the recorded robot positions and velocities at all 313 observations within an absolute tolerance of 1e-8.

| Frame 0 | Frame 131 | Frame 312 |
| --- | --- | --- |
| ![Initial simulated cabinet](docs/episode-start.png) | ![Gripper transporting the block](docs/episode-transfer.png) | ![Placed block and closed drawer](docs/episode-end.png) |

```python
import robovision as rv

episode = rv.Episode("build/pick/episode")
sample = next(episode.training_windows(horizon=2))
print(sample["rgb"].shape, sample["state"].shape, sample["actions"].shape)
# (320, 480, 3) (10,) (20, 5)
```

Each of the 311 two-interval windows uses the first observation, instruction and robot state with the following 20 command targets. No overlay or future image enters the input. The reader refuses observation-only episodes for action training. Use `episode.steps` and `episode.read(episode.steps[0]["rgb"])` for visual learning. This is a portable source format. Policy-specific normalization, tokenization and retargeting remain downstream work.


### Stream robot commands from Hugging Face

From a checkout, install the optional reader. The [download](#public-video-data) is about 964 MB. Inspect the camera keys, then export an episode with the wrist camera.

```bash
python -m pip install -e '.[lerobot]'
python examples/huggingface_data.py build/hub --droid
robovision lerobot build/hub/droid_100
robovision lerobot build/hub/droid_100 --episode 0 \
  --camera observation.images.wrist_image_left --source robot \
  --controller "lerobot/droid_100 action" -o build/wrist-0
python examples/check_droid.py build/hub/droid_100
```

For multiple views, read from the compressed MP4 and Parquet files directly. This avoids expanding an entire dataset into PNGs.

```python
import robovision as rv

data = rv.LeRobotSource("build/hub/droid_100")
episode = data.episode(data.labeled_episodes[0])
sample = next(episode.training_windows(horizon=8))
print(sample["instruction"])  # Put the marker in the pot
print(sample["state"].shape, sample["actions"].shape)  # (7,) (8, 7)
for camera, image in sample["images"].items():
    print(camera, image.shape)  # (180, 320, 3)
```

[LeRobot v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) stores many episodes in shared files. The reader checks frame indices, timestamps, camera offsets, vector widths, finite values and the task label. Each window starts at one observation and ends inside the same episode. Windows exclude a final command unless the dataset includes its successor in a verified Panda export. `sample["rgb"]` selects the first view. Use `cameras=[data.cameras[0]]` to decode one stream. For uncaptioned footage, `episode.frames()` still returns the synchronized images.

The [DROID 100 audit](examples/check_droid.py) matched all 96,636 decoded camera frames to independent sequential reads and checked all 32,212 state and action rows. **46 of 100 episodes have nonempty instructions.** Those 15,898 observations yield 15,530 windows with eight actions each. The other 54 episodes require an independently verified instruction for language training. Supply one with `--instruction` or skip them. No labels are generated.

The reader supports a single task per episode, flat state and action vectors, and constant-rate RGB MP4 streams with episode metadata. DROID 100 requires an AV1 decoder. This release labels both vectors `motor_0` through `motor_6` without units. Preserve the source encoding and verify its controller semantics before mapping commands to a robot. The CLI exports a single camera to a portable `rv.Episode` and records whether the instruction was supplied.

</details>

<details>
<summary>Scene reconstruction, segmentation, depth and scale</summary>

## More examples

### Rebuild the carton on CPU

```bash
python -m pip install '.[camera,mesh]'
robovision fuse examples/images/carton/views.json -o carton-scan
```

Open `carton-scan/model.glb` in a glTF viewer. The same folder contains `model.ggg` for simulation and `scan.json` with the camera poses, size and estimated physical properties. To try color alone, run `robovision fuse examples/images/carton/rgb.json -o carton-rgb`. That manifest supplies the distance between the first two cameras for scale.

To render the source views and repeat the gravity check, install `.[camera,mesh,render,physics]` and run `python examples/carton.py build/carton-demo`.

### Rebuild the pictured arch without model downloads

```bash
python -m pip install '.[mesh,physics]'
robovision scene examples/images/arch/input.png --instances examples/images/arch/instances.json \
  --depth examples/images/arch/depth.png --depth-scale 0.001 \
  --intrinsics 1450 1450 399.5 319.5 --up 0 -0.8 -0.6 --camera-height 0.445 \
  --mesh --resolution 80 -o arch-scene
robovision validate arch-scene --steps 100
```

Open the GLB in `arch-scene/assets` in a glTF viewer or install `.[render]` and run `robovision preview arch-scene --overview -o arch.png`. Use `python examples/single_view.py build/arch-demo` to regenerate the input frame and comparison with the render, physics and mesh extras.

### Rebuild the pictured desk without model downloads

```bash
robovision scene examples/images/desk/rgb.png --instances examples/images/desk/instances.json \
  --depth examples/images/desk/depth.png --depth-scale 0.001 \
  --intrinsics 697 697 479.5 319.5 --up 0 -0.8 -0.6 --camera-height 1.54 -o recovered
robovision validate recovered
```

For physics and rendering, install the optional extras below. The render extra requires a compatible graphics driver and Rust to build RoboGraphics. The scene files themselves contain no trained model weights.

```bash
python -m pip install '.[physics,render]'
robovision validate recovered --steps 100
robovision preview recovered -o camera.png
robovision preview recovered --overview -o overview.png
```

For a script that already has its own images, install directly with `python -m pip install "git+https://github.com/RoboGoGoGo/RoboVision.git"`.

`fit` requires an explicit choice on the command line. Use `--reference` after review or `--auto` for guarded retrieval. `--accept-best` explicitly bypasses the guard. It prints a JSON report with the dimensions, foreground method, parameters, fidelity, byte count and ranked matches. Output paths are overwritten. A recipe stores its reference and overrides with a content digest. Keep a compatible RoboAssets version to resolve it. Use `ra.ggg.dumps(asset, inline=True)` to store the full definition instead.

## From a photograph to a 3D scene

Install the optional models and line detector in the checkout. Use `--device cpu` for a machine without CUDA.

```bash
python -m pip install '.[vision,camera,physics]'
robovision scene room.jpg -o room-scene --device cuda --clip
robovision validate room-scene --steps 100
```

This runs Mask R-CNN, indoor monocular depth, camera estimation, placement and geometric checks. `--clip` enables a secondary CLIP proposal for unmatched regions. The first call downloads the model files. The output directory contains `scene.json`, deduplicated GGG objects, and `validation.json`. The command preserves uncertain layouts for editing. Use `validate` to get a nonzero exit status on review findings.

**With RGB-D data**, supply aligned depth in metres (`.npy`) or integer units (16-bit PNG) with a conversion factor. These sample intrinsics, orientation and camera height must be replaced with the calibration of your camera.

```bash
robovision segment frame.png -o detections
robovision scene frame.png --instances detections/instances.json \
  --depth depth.png --depth-scale 0.001 --intrinsics 600 600 319.5 239.5 \
  --up 0 -0.8 -0.6 --camera-height 1.1 -o measured-scene
```

Review the mask list before fitting. Each entry supplies a `label`, a full-frame `mask` path relative to the list, and an optional `score` (default 1). Override `reference` with a catalog key, or `role` with `object`, `support`, `container` or `wall`. A `--plane-mask` can identify a visible floor or tabletop. Use `--backend components` for separated objects on a plain background. In Python use `rv.capture(image, depth=metres, instances=objects, intrinsics=k, up=up, height=h)` with a list of `rv.Instance` objects.

The fitter back-projects foreground pixels, trims depth outliers, estimates a principal horizontal axis and places upright objects. Yaw is ambiguous by 180 degrees. Nearly symmetric objects have weak heading evidence. A compatible catalog shape is uniformly scaled by its longest dimension. Unknown objects get a colored box with an estimated mass. A support becomes an assumed four-legged table unless it coincides with the reference plane. The fitter can snap objects to that plane or another observed support. It records assumptions, visible extents, missing depth and skipped regions. Hidden geometry, exact object identity, and arbitrary 6D rotations remain unresolved. Unobserved objects are absent.

### Build a kitchen from a photo

Open [Studio → Live camera](http://127.0.0.1:3020/?view=camera) and choose **Start camera**. In the default **Photo** mode, frame the kitchen and choose **Take photo** for a single detailed reconstruction. Choose **Live** before starting for continuous updates. [Camera setup and limits](studio/README.md#live-camera) cover model files, timing and privacy.

Choose a wide view with visible floor and work surfaces. The command runs on the server and writes a new scene directory. Open [Studio → Kitchens](http://127.0.0.1:3020/?view=scenes&q=kitchen) to compare the source photo with the interactive assembly.

```bash
python -m pip install -e '.[vision,camera,mesh,physics]'
robovision scene kitchen.jpg --kitchen --steps 100 -o runs/kitchen-first
```

The default maps recognized classes to stock designs. For visual ranking within a class, [build the local RoboAssets index](docs/catalog.md) and supply it with the matching CLIP checkpoint. This example uses local weights.

```bash
robovision scene kitchen.jpg --kitchen --index runs/catalog-clip.npz \
  --clip-dir build/models/clip --detector-dir build/models/grounding-dino-tiny \
  --sam-dir build/models/SlimSAM-uniform-77 --depth-dir build/models/depth \
  --steps 100 -o runs/kitchen-ranked
```

The hybrid detector combines Mask R-CNN, Grounding DINO and SlimSAM. A second prompt checks for a missing dishwasher or faucet at a lower default threshold of 0.24. Set `--threshold` to apply the same cutoff to the main pass and fixture recovery. An independent furniture pass checks for tables, cabinet faces, counter surfaces and floor conflicts with class-specific cutoffs. Supply `--instances` with reviewed masks to bypass detection. In Python, use `rv.capture(image, kitchen=True, matcher=rv.Matcher(index="runs/catalog-clip.npz"))`.

- The fitter estimates the floor from unmasked lower pixels, aligns cabinets and appliances to common room axes, and seats smaller objects on visible supports. It allows 22 cm of vertical error by default for monocular estimates. Reduce `--snap` for calibrated depth. Use a floor `--plane-mask`, aligned `--depth`, or measured scale constraints when available.
- The object inspector distinguishes catalog models, fitted blocks, box proxies and inferred structure. The fitter tries perpendicular cabinet runs and scores them by screen overlap and contact errors. It fits native hinged cabinets, table legs and prep islands to the measured surfaces. Narrow units, open shelves and basins can use fixed parts. Appliances retain the native joints provided by their designs. A model name identifies the borrowed geometry. Its brand, mass and dimensions may differ from the original.
- The CLI keeps every returned detection in `recording.json` with the photo and masks. **Unplaced detections** shows duplicates, missing depth and uncertain support. Studio excludes inferred walls and depth-supported fronts between base cabinets from placement counts. The ratio of placements to detections cannot measure missed objects.
- Load the result with `rv.Scene.load("runs/kitchen-ranked")`. Keep the native GGG files under `assets/` with `scene.json`. Studio uses `studio-models.json` to look up closed-pose GLB previews. The layout and short physics checks in `validation.json` test contact and drift. Review scale, occlusions and clearances before attempting robot interactions.

#### Keep the kitchen models loaded

For multiple photos, start one worker. It loads the detector, segmenter, depth estimator and optional catalog once. Each input gets its own folder named after the source stem. Use distinct stems and a fresh output parent for a repeat run.

```bash
robovision kitchen galley.jpg island.jpg -o runs/fitted \
  --index runs/catalog-clip.npz --detector-dir build/models/grounding-dino-tiny \
  --sam-dir build/models/SlimSAM-uniform-77 --depth-dir build/models/depth
```

For a long-running process, replace the photo arguments with `-` and write one local photo path per line to stdin. The first JSON line reports model loading and physics initialization. Each subsequent line gives the result or error for one input. The worker continues after a failed photo and exits with a nonzero status at EOF if any input failed. In Python, reuse `robovision.kitchen_worker.KitchenWorker`, call `warm_physics()` once for simulation, then `process(image, output)` with a new destination per call.

**Fitted** runs two Grounding DINO prompts at a 400 px short edge with a 448 px SlimSAM grid. The second pass separates furniture from smaller objects. For uncalibrated monocular images, detected work surfaces provide a 0.90 m height prior. A counter can otherwise become the floor in close-ups. Supplied depth, measured anchors and explicit height take precedence. The index ranks compatible designs by appearance and size. Add `--clip-dir` for CLIP. **Full** (`--full`) uses the hybrid detector, original resolution and fixture recovery. Both modes default to 100 physics steps.

Add `--projection` with RoboGraphics installed to write `projection.png`. [Studio Kitchens](http://127.0.0.1:3020/?view=scenes&q=kitchen) pairs the source with this render and retains earlier versions of the same photo. Select **3D scene** to orbit or inspect collisions. **Projected box IoU** measures the overlap of a projected 3D bounding box and the bounding box of its detector mask. It can be low for cropped or occluded objects and high for an incorrect mesh. Verify dimensions, wall orientation and missing surfaces against independent measurements before using a scene for manipulation.

#### Review kitchen placements with a local vision-language model

Start with a saved kitchen from either CLI above. Install `.[camera,mesh,physics,render,vision]` and point to local Qwen3-VL Instruct weights in safetensors format. The model receives the source photo, an enlarged detection and matching crops from the current and proposed 3D renders. It can select a proposed support or decline. Images stay on the local machine. A working graphics adapter is required for model review and for `--projection`.

```bash
robovision kitchen-review runs/fitted/galley --model-dir build/models/Qwen3-VL-4B-Instruct \
  --device cuda --projection -o runs/review-4b
robovision kitchen-review runs/fitted/galley --geometry-only -o runs/review-geometry
```

Pass multiple saved directories to reuse the model. Each result is a new scene under the output folder, such as `runs/review-4b/galley`. Open it in Studio Kitchens. The original recording stays unchanged. The geometry-only comparison chooses by projected mask overlap and needs just `.[camera,mesh,physics]`.

Review starts from a scene that passes validation. It searches existing counters, tables, islands and compatible cooktops for skipped portable objects and poorly aligned placements. By default it preserves existing asset geometry when moving an object. Add `--refit` to search open shelf levels, try quarter turns and resize eligible catalog designs between 70% and 135% of their native size. This can change collision shapes and mass. Check the new dimensions and `previous_scale` before using the result for manipulation. Custom meshes and articulated assets keep their original geometry. New assets use category-level designs at bounded scales. Each candidate must improve both box and approximate part-mask overlap by at least 0.05, with minima of 0.35 and 0.25 respectively. Each accepted change passes a full-room contact and drift check (100 steps by default). If a choice fails, remaining alternatives can be reviewed. Invalid replies leave the object unchanged.

Inspect `evidence.kitchen_review` in `scene.json` for the source recording ID, model directory name, decisions, rejected physics attempts and model replies. `no_fit` means the geometry search supplied no candidate. The overlap scores reuse the fitting photo and approximate object outlines without accounting for occlusion. Neither those scores nor short stability tests establish correct real-world size, object identity or graspability.

[Eight-photo comparison](docs/kitchen-review.md) covers both Qwen3-VL sizes, geometry-only review and the original fits. Geometry alone produced the highest overlap on this development set. Model review remains optional.

### Predict a nearby view from a photo

Use `surface` to back-project a photograph onto a textured triangle mesh. The mesh leaves holes across abrupt depth changes. It has no collision shapes, hidden backs or independent object motion. A saved photo scene supplies its camera and any recorded depth. With a standalone image the origin assumes a level camera one metre above the ground. A predicted depth map can have a different scale from the fitted room. Install `.[metric,mesh]` for Depth Anything 3 or `.[vision,mesh]` for the default indoor model.

```bash
robovision surface runs/fitted/galley --depth-model da3 --device cuda -o runs/visible
robovision surface kitchen.jpg --depth-model da3 --anchor 320 240 1.62 -o runs/measured
```

Replace the example anchor with a measured distance along the optical axis in metres at a known pixel. Pick a continuous surface covering the surrounding 11 × 11 pixels. The exporter fits one global scale. A saved sensor recording uses sensor depth unless a predictor is explicitly requested. The exported `surface.glb` includes the full photo. Keep it private when the source is sensitive. The companion `surface.json` records camera, depth source, scale and mesh digest.

**Independent camera test.** We used the first RGB frame of each of 12 YCB-Video sequences. With the supplied camera calibration and poses, we rendered the estimated surface into the fifth, ninth and thirteenth available frames of each sequence. The fraction of valid target depth pixels predicted within 5 cm averaged 11.44% with Depth Anything V2 Indoor Small and 16.00% with DA3 Metric Large. With one measured center depth from the input frame, DA3 reached 41.39%. A flat plane at that measured depth reached 21.00%. Using the full first-frame sensor depth reached 73.46%. Missing predictions count as failures. These are static tabletop scenes and the cameras are known. The test does not establish kitchen accuracy or predict how objects move under contact.

See [per-view results](docs/surface-ycb.json). To repeat, install Numba alongside both depth backends and use the local checkpoint directories.

```bash
python examples/evaluate_surface.py build/real/ycbv_test_bop19.zip --device cuda \
  --indoor build/models/depth --da3 build/metric14/DA3METRIC-LARGE -o build/held-out.json
```

### Textured meshes for unknown objects

Install `.[mesh,vision,camera,render]` to run the full workflow below. With aligned sensor depth and supplied masks, reconstruction itself only needs `.[mesh]`. Use a fresh output directory.

```bash
robovision scene workbench.jpg -o bench --backend hybrid --device cuda --clip --mesh
robovision preview bench -o observed.png
robovision preview bench --overview -o overhead.png
robovision preview bench --overview --proxies -o contact-shapes.png
```

In Python use `rv.capture(image, mesh=True, resolution=48)`. `--mesh` replaces unknown rigid box estimates with closed surfaces and masked photo textures. Recognized catalog assets keep their controls and existing geometry. Walls and support tables stay analytic. Without `--mesh` the fast box path remains available.

The fitter projects a local voxel grid into the source image, removes empty rays and space in front of the observed depth, then extracts a smoothed surface from the largest connected volume. `--resolution` sets the longest grid dimension (16–160, default 48). Higher settings can resolve thinner features but increase time and memory. A separate coarse grid supplies contact blocks. Estimated mass uses an assumed effective density of 300 kg/m³.

Only visible pixels supply color. The hidden side uses a median color, and the hidden volume is an estimate bounded by the fitted shape. A photo cannot establish wall thickness, openings on the far side, mass, moving links or friction. Check `scene.json` for the fraction of depth samples near the mesh, projected texture coverage and `assumed_hidden_surface`. Objects with too little evidence or a failed surface fit keep their box with a `mesh_fallback` reason. For more reliable hidden geometry use [registered views](#reconstruct-a-shape-outside-the-catalog).

### How well does the shape survive a camera change?

[The surface benchmark](examples/evaluate_surfaces.py) reconstructs 53 objects in the 12 middle YCB-V frames. All runs receive visible masks, camera intrinsics and the up direction. Each target is labeled `object` to bypass the catalog. The table reports median intersection over union (IoU) between the rendered silhouette and the full annotated object silhouette. Higher is better. The mesh column includes box fallbacks.

| Depth input | Meshes built | Input view, box | Input view, mesh | Second view, box | Second view, mesh |
| --- | ---: | ---: | ---: | ---: | ---: |
| Predicted from RGB | 52/53 | 0.447 | 0.902 | 0.268 | 0.271 |
| Predicted + sparse measurements | 52/53 | 0.447 | 0.896 | 0.358 | 0.573 |
| Aligned sensor depth | 53/53 | 0.742 | 0.928 | 0.692 | **0.819** |

Each recovered object is rendered in isolation at its estimated position. The second view is the eligible frame closest to 30° away, with at least 15° separation and at least half the object visible. Median separation was 29.7°. Annotated poses transfer the viewpoint for scoring only. No second-view pixels enter reconstruction. The sensor-depth mesh beat the box on 47 of 53 second views. With predicted depth alone a good front silhouette often hides a large position error. This check measures projected geometry and placement. It does not test recognition, color accuracy or contact reliability.

At resolution 48 the sensor run used a median 9,440 triangles and 374,380 GLB bytes per object. Median capture time for an entire frame was 168 ms locally, including mesh construction and GLB encoding, excluding segmentation, disk access, scoring and rendering. Actual times vary by hardware. The [sparse calibration](#improve-scale-with-sparse-measurements) run samples the center and four quadrant centers.

Use the [BOP test archive](#real-image-checks) and install `.[mesh,render,vision]`. Each command writes editable scenes and per-object measurements in `surfaces.json`.

```bash
python examples/evaluate_surfaces.py build/real build/sensor
python examples/evaluate_surfaces.py build/real build/predicted --monocular --device cuda
python examples/evaluate_surfaces.py build/real build/anchored --monocular --anchors --device cuda
```

### Improve scale with sparse measurements

**Scale from a ruler.** Place two visible marks a known distance apart on the same object. For example, if marks at pixels (120, 170) and (310, 245) are 20 cm apart, run

```bash
robovision asset bench.jpg -o bench-catalog --scan-all --depth-model da3 \
  --distance 120 170 310 245 0.20 --keep-recording bench-recording
```

Use pixel coordinates starting at the top left. Choose widely separated points away from depth edges. The estimator back-projects both endpoints, including their depth difference, and uses the median ratio across repeated lengths. `scene.json` stores the measurements. RoboAssets receives the scale source and any disagreement warning without the calibration pixels. This fixes one overall scale factor. Focal length errors, local depth errors and unseen surfaces remain. Supply `--intrinsics FX FY CX CY` when you have a camera calibration. Use one type of scale reference per image.

If you have a few axial depth measurements, use `--anchor U V Z` once per pixel. Replace the examples with integer pixel coordinates measured from the upper left and camera-axis depth in metres. Avoid silhouettes and mixed-depth pixels. For a calibrated camera also pass `--intrinsics FX FY CX CY`.

```bash
robovision scene bench.jpg --backend grounded --device cuda -o measured \
  --anchor 120 170 0.85 --anchor 310 245 0.92 --anchor 430 290 0.78
```

The scale is the median ratio of measured depth to the predicted median over each 5×5 patch. `scene.json` records the measurements, scale and a disagreement flag when any ratio differs by more than 15% from the median. This adjusts global scale only. Use anchors with monocular depth and omit `--camera-height`. Python accepts `rv.capture(image, anchors=[(120, 170, 0.85), ...])`.

**For a single work surface**, add `--tabletop` or pass `tabletop=True`. This uses the largest detected table or a supplied `--plane-mask` as Z=0 and omits the table itself. It filters centers outside the convex hull of the observed surface, checks height plausibility, then seats retained items on that plane. The scene records skipped objects and extra vertical shifts. Camera height now means height above the table. This mode assumes direct contact and can misplace stacked or suspended objects. Use the full scene mode for shelving and multi-level layouts.

### Which detector should I use?

Use the default Mask R-CNN for fast COCO-class detection. Use `--backend hybrid` for the highest target recall in these checks. Try `--backend grounded` for a custom task vocabulary or to recover more objects in tabletop clutter. [On 168 COCO photos](examples/benchmark_labels.py), the best-overlapping detection had the correct class and IoU ≥ 0.50 on 136 targets with Mask R-CNN and 128 with Grounding DINO + SlimSAM. At IoU ≥ 0.75 the counts were 111 and 100. Hybrid scored **149/168** at 0.50 and **119/168** at 0.75. The grounded and hybrid runs received the same 14 category names for every photo. The models never saw the target masks.

**Placement and GPU measurements.** We used the middle available BOP frame of each of the 12 YCB-V test sequences, separate frames from the first-frame development set below. These are different views of the same scenes. Targets are at least half visible. One-to-one mask IoU ≥ 0.50 counts a match regardless of class. Other nodes are unmatched objects and containers, including real items outside the target set. They are not all false detections.

| Input and detector | Matched / 53 | Other nodes | Median / p90 center error | Median capture | Peak GPU memory | Clean after repair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB, Mask R-CNN | 24 | 22 | 146 / 248 mm | 145 ms | 1,259 MiB | 1/12 |
| RGB, grounded | 49 | 62 | 149 / 361 mm | 428 ms | 3,957 MiB | 0/12 |
| RGB, hybrid | 50 | 69 | 151 / 333 mm | 468 ms | 4,129 MiB | 0/12 |
| RGB + sparse depth, grounded | 49 | 62 | 82 / 179 mm | 427 ms | 3,957 MiB | 0/12 |
| Same + camera intrinsics | 49 | 62 | 50 / 107 mm | 410 ms | 3,957 MiB | 1/12 |
| RGB tabletop mode, grounded | 41 | 24 | 165 / 580 mm | 415 ms | 3,957 MiB | 2/12 |

The grounded backend met the targets of 80% mask coverage, median error under 100 mm with sparse input and median RGB capture under one second. **Review before simulation.** Overlap and support failures remain common. Mask R-CNN and tabletop mode each failed plane estimation once. These failures count as misses. Center error uses matched objects before repair and compares predicted box centers to annotated model origins. The groups of matched objects can differ. Clean means no geometric findings after up to 3 cm of translation per movable object. It does not certify dynamics.

The [benchmark](examples/benchmark_photo.py) measures warmed capture on one RTX A6000 at 640×480, including segmentation, depth, CLIP fallback and scene construction. It excludes model loading, archive access, repair, scoring and export. Peak memory is PyTorch allocated memory including resident weights. The sparse runs use median valid sensor depth in 5×5 patches at the center and four quadrant centers, skipping empty patches. No masks or object poses are supplied.

After installing `.[vision,camera]` and fetching the [public archives](#real-image-checks), use these commands.

```bash
python examples/benchmark_labels.py build/real build/labels.json --device cuda
python examples/benchmark_photo.py build/real build/rgb --device cuda
python examples/benchmark_photo.py build/real build/sparse --device cuda --assistance sparse
python examples/benchmark_photo.py build/real build/calibrated --device cuda --assistance calibrated
```

Use fresh output paths with `--backend maskrcnn`, `--backend hybrid` or `--tabletop` for the other rows. Each photo run saves the recovered scenes and `benchmark.json`. A nonzero exit after reporting flags any capture failures.

### What works on complete photographs?

[The scene benchmark](examples/evaluate_scene.py) uses the earliest available BOP test frame from each of 12 YCB-V scenes and 52 targets at least half visible. A target matches a node by one-to-one mask overlap of at least 0.50, irrespective of predicted class. Center error compares the recovered box center with the annotated model origin in camera coordinates. These can differ even for a good visible surface fit.

| Input | Matched targets | Median center error | 90th percentile | Scenes without geometric findings |
| --- | ---: | ---: | ---: | ---: |
| RGB only, automatic detection and CLIP fallback | 29/52 | 149 mm | 305 mm | 3/12 |
| Sensor depth, supplied masks, intrinsics and up, box proxies | 52/52 supplied | 14 mm | 39 mm | 3/12 |

For sensor images with a supplied up vector and no height or plane mask, the fitter samples a band of background adjacent to objects. This reduces cases where the distant room floor becomes the support for objects on a table.

**Optional placement repair.** Add `--refine 0.03` to `scene` or call `adjusted = rv.refine(scene, limit=0.03)`. The solver tries translations of at most 3 cm per movable object to seat unsupported objects, rebalance overhangs or separate overlapping boxes. For overhangs it projects the body’s center of mass onto the convex hull of its contact patches and tries small offsets toward the interior. Changing contact patches can still leave a stack unstable. Check the rollout before accepting a repair. It keeps a change only when the set of geometric findings strictly shrinks without introducing a new finding. The original positions and adjustments are recorded. No objects are dropped. On these 12 frames it increased geometrically clean scenes to 4/12 RGB and 8/12 with sensor inputs. Median position error rose to 150 mm and 16 mm respectively. Keep the original scene for measurement tasks.

These are development measurements. The supplied masks remove detection from the second check. Errors cover matched targets only. Fewer detections can hide placement problems. A scene without findings can still be incomplete.

**Crowded surfaces.** With `--refine 0.03 --joint` or `rv.refine(scene, limit=0.03, joint=True)`, the solver also tries moving neighboring boxes together along horizontal separation axes when individual moves stall. It keeps fixed objects in place, applies the original total displacement budget and rechecks all colliders. A simultaneous proposal must remove a finding without creating new ones or increasing remaining penetration. On the middle-frame tabletop runs this reduced the remaining findings from 19 to 17 and raised clean scenes from 2 to 3 of 12. Large overlaps and missing supports still need review.

Reproduce with `python examples/evaluate_scene.py build/real build/scene-check --device cuda` after installing the vision and camera extras and downloading the [BOP test archive](#real-image-checks). The output includes both sets of editable scenes and per-frame errors.

## Extract objects from a cluttered image

```bash
python -m pip install '.[ml]'
robovision segment kitchen.jpg -o objects --threshold 0.65
robovision rank objects/000.png --encoder mobilenet
```

The optional TorchVision Mask R-CNN backend downloads verified COCO weights on first use. Add `--device cuda` for a CUDA installation. It produces a new directory with transparent cutouts, full-frame masks, and `instances.json` containing detector labels, scores and pixel bounds (right and bottom excluded). The detector vocabulary is limited. An empty list means no mask passed the thresholds. Use the **original image and full-frame mask** for depth sizing.

In Python call `instances = rv.Segmenter("maskrcnn")(image)`, then `matcher.rank(image, mask=instances[0].mask)` if a detection is present. For separate objects on a contrasting background, use `--backend components` offline. This groups touching foreground pixels, assigns the generic label `foreground` and gives every component score 1.

### Find objects by name

Install `.[vision]`. Both `segment` and `scene` accept `--backend grounded`. Repeat `--label` to replace the [default household vocabulary](src/robovision/grounded.py). Test prompts on representative photos before using their labels as evidence for physical properties.

```bash
robovision segment bench.jpg --backend grounded --device cuda -o tools \
  --label "power drill" --label "clamp" --label "screwdriver"
robovision scene kitchen.jpg --backend grounded --device cuda --clip -o kitchen
```

[Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) scores text tokens against candidate boxes. [SlimSAM](https://huggingface.co/Zigeng/SlimSAM-uniform-77) shares one image encoding across the retained boxes. We take the strongest token in each phrase, keep at most 64 boxes after suppression, and remove duplicate masks at IoU above 0.65. The default score threshold is 0.30 for this backend. Scores depend on the vocabulary and are uncalibrated. A lower threshold can produce many extra objects, including parts of another object.

**Hybrid detection** runs both models and Mask R-CNN. It keeps Mask R-CNN detections whose names match the active vocabulary and whose score meets both the selected threshold and 0.65. It then adds text-guided masks in decreasing score order when their IoU with every retained mask is at most 0.50. The two predictors have different score scales. Use `--label` to focus on the objects you need and reduce unrelated detections.

The two checkpoints download on first use. Supply local snapshots with `--detector-dir` and `--sam-dir` for offline use. In Python, reuse `rv.Segmenter("grounded", labels=["power drill", "clamp"], device="cuda")` across images. The default Mask R-CNN and offline components backends are unchanged.

### Unknown objects and review

- **Cluttered photos**. Add `--propose` to `segment`. Each instance gets a decision with a reason. A detector score of at least 0.90 and a supported [category mapping](src/robovision/decision.py) produce a candidate `.ggg` with stock dimensions. Unsupported classes and uncertain detections keep their masks without a proposed file. This identifies a category, not the exact product, size or functions.
- **Object cutouts**. `robovision fit image.png --auto -o candidate.ggg` requires similarity ≥ 0.82 and a lead of at least 0.02 over another distinct design. This conservative heuristic can still return incorrect matches or decline valid ones. `rv.assess(matcher.rank(image))` explains the decision. Manually selecting a reference is appropriate when filters leave only one candidate.

The COCO check alternates distinct photographs within each category between calibration and test groups. The detector policy proposed the right template for 26/42 known calibration targets and 29/42 known test targets. No unsupported test target (0/42) received a proposal at mask IoU ≥ 0.50. Missed detections count as no proposal. This target-based check does not measure false positives elsewhere in the scene. Scores are uncalibrated and thresholds are policy choices.

## Use pretrained recognition

```bash
python -m pip install '.[ml]'
robovision rank examples/images/shirt.png --encoder mobilenet
robovision fit examples/images/fan.png --encoder mobilenet --query "cool air" \
  --interaction turn --accept-best -o fan.ggg
```

The first MobileNet call downloads [TorchVision's pretrained weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) to the Torch Hub cache and verifies their SHA-256. Later runs reuse the file. Add `--device cuda` with a CUDA-enabled PyTorch installation. The classifier is replaced by a 576-dimensional feature vector. Retrieval compares those features with the bundled index, weighted 65% neural similarity and 35% shape and contrast similarity. There is no model training step.

**For a new photo**, frame one complete object with margin on every side. Use a transparent PNG or an evenly colored background that contrasts with the object. For clutter, give `--mask mask.png` with a white object on black at the same resolution. A supplied mask overrides alpha, which overrides automatic border-color segmentation. Background shadows, reflections and partial views can change the result.

| Option | Meaning |
| --- | --- |
| `--query "cool air"` | Require all terms in the design's indexed vocabulary |
| `--interaction turn`, `--effect airflow`, `--fidelity L2` | Filter by exact capabilities. These constraints can be combined |
| `--height 0.40` | Uniformly scale to a **world Z** extent of 40 cm. Without it, `fit` keeps the catalog size |
| `--color '#315e83'` or `--color sample` | Override the design's tint or sample the median foreground RGB. Omit to preserve the catalog finish |

A score measures similarity. It is **not a calibrated probability**. An unfamiliar item still has a nearest neighbor. The returned azimuth and elevation identify an indexed camera view and give only a coarse orientation cue. Review alternatives before accepting the top hit. A single uncalibrated RGB photo cannot establish absolute size, hidden joints, mass, friction or internal electronics. A matched object inherits the design's simulation assumptions, including its physical parameters and any controls.

### Recognize real cutouts with CLIP

```bash
python -m pip install '.[vision]'
robovision recognize objects/000.png --device cuda --label "game controller"
```

The optional [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) backend compares masked images to reference names and competing non-catalog labels. Repeat `--label` for more distractors. It downloads a pinned model on first use or accepts a local Hugging Face snapshot via `--model-dir`. `rv.Recognizer().rank(image, mask=mask)` returns cosine similarities. `rv.propose(hits)` declines a non-catalog winner, a score below 0.26, or a lead under 0.02. The thresholds are heuristics selected on calibration crops. CLIP scores do not estimate camera pose or physical behavior.

On the same 84 annotated COCO target crops as the [real-image check](#real-image-checks), CLIP found the expected reference first on 37 and in the top five on 57, compared with MobileNet's 8 and 20. The CLIP split was 22/42 first on calibration, 15/42 on test. These are category matches with supplied masks. CLIP is a fallback for labels outside the detector's supported mapping. Run `python examples/evaluate_clip.py build/real --device cuda` to reproduce.

## Combine views of the same object

```bash
robovision rank examples/images/fan.png --view examples/images/fan-side.png --limit 3
robovision fit examples/images/fan.png --view examples/images/fan-side.png --accept-best -o fan.ggg
```

Repeat `--view` for more angles. Each image gets its own closest camera for every allowed design. RoboVision averages those scores **before** selecting the top designs. The output includes each observation under `views`. The main angles and sampled color refer to the first image. For explicit masks, use `--mask` for the first photo and one `--view-mask` per additional photo in order. Use equally clear views of the same subject. Repeated frames add weight to that viewpoint.

In Python use `matcher.rank_views([front, side])` or `rv.fit(front, views=[side], matcher=matcher)`. Extra views may be pre-masked with `rv.isolate(image, mask)`. For different objects use `rank_batch`.

## Save a reusable 3D scene

```python
import roboassets as ra
import robovision as rv

camera = rv.Camera((600, 600, 319.5, 239.5), (0, -0.8, -0.6), 1.1)
mug = ra.ggg.recipe(reference="mug")
scene = rv.Scene(camera, (
    rv.Node.aligned("cup_a", "mug", mug, (-0.2, 1, 0), yaw=0.5),
    rv.Node.aligned("cup_b", "mug", mug, (0.2, 1, 0)),
))
scene.save("desk")
loaded = rv.Scene.load("desk")
print(loaded.relations())
world = ra.make_world(loaded.places)  # requires the physics extra
```

To place an existing reconstruction, call `node = scan.node("tool", (0.25, 0.1, 0), yaw=0.3)`. The point is the bottom center in metres. Use `rv.Scene(camera, (node,)).save("tool-scene")` to keep its appearance and collision geometry together. `robovision preview tool-scene -o visual.png` renders the textured surface. Add `--proxies` to inspect its block approximation. In a live renderer pass `skins=loaded.skins()` to `roboassets.Visuals(loaded.places, ...)`. Load the skins once and reuse them as poses change.

The optional `visual` field on a rigid node identifies a self-contained `assets/<sha256>.glb`. Equal visuals share a file even across different poses. RoboVision verifies both file digests, checks bounds at render time and uses the GGG alone for simulation. Keep both files when copying a textured object. Older readers can still use the GGG geometry.

The `robovision/scene/1` directory contains `scene.json` plus one `assets/<sha256>.ggg` per distinct payload. Nodes name their asset, label, role, local origin translation in metres, yaw in radians and evidence. `Node.aligned` accepts a bottom-center position and compensates for asymmetric local bounds. The scene stores a Z-up pose with yaw only. Loading checks asset digests, and live relations are recomputed after pose edits. Recipes need a compatible RoboAssets installation. No model weights or source photos are embedded.

Relations describe the initial pose. `on` uses horizontal footprint overlap and vertical proximity. `inside` uses the cavity radius of an open radial vessel or the oriented envelope of a node marked `container`. A wall contact can be `against` or a `mounted_candidate` for a fixed object. Wall contact alone cannot establish how an object is fastened. These are geometric candidates and need physical checks.

### Check placement and stability

```bash
robovision validate desk
python -m pip install '.[physics]'
robovision validate desk --steps 100
```

`rv.validate(scene, steps=100)` checks oriented collider boxes for intersections, penetration below ground, unsupported objects and potential overhangs. It handles items inside open radial vessels separately. Box approximations can over-report contacts on curved and hollow geometry. A geometric check alone does not establish stability.

The optional rollout builds a fresh RoboPhysics world and samples every ten steps, reporting peak free-body movement and rotation, and joint travel. Displacement above the tolerance (default 3 mm) or rotation above 0.09 rad raises an instability finding. Motion between samples can be missed. Fixed-only scenes skip rollout. Scenes with L3 coupled materials report an incomplete simulation. The CLI returns exit status 1 for review findings and leaves the original scene unchanged.

## Predict indoor depth from RGB

### Choose a model and a scale source

`MetricDepth` uses [Depth Anything 3 Metric Large](https://huggingface.co/depth-anything/DA3METRIC-LARGE). It runs a ViT-L/14 encoder and dense depth decoder directly in PyTorch. The weights are downloaded once (1.34 GB) and SHA-256 checked. Pass `--model-dir` to `depth` or `--depth-dir` to `scene`, `asset` or `fuse` for an offline copy containing the pinned `model.safetensors`. The standard `indoor` model remains the smaller default.

```bash
python -m pip install '.[metric,mesh,vision]'
robovision depth room.jpg --depth-model da3 --device cuda -o build/depth.npy
robovision asset room.jpg --depth-model da3 --scan-all --device cuda -o build/observations
```

In Python, `rv.MetricDepth(device="cuda")(image, intrinsics=(fx, fy, cx, cy))` returns an H × W map of estimated axial distances in metres. Camera intrinsics refer to the input resolution. Without them, EXIF, vanishing points or a 60° fallback supply the focal estimate. `--intrinsics FX FY CX CY` helps resolve the distance ambiguity. Add `--anchor U V Z` to an RGB photo when one or more **measured** axial distances in metres are available. Each anchor samples a small neighborhood. Stay away from depth edges. A wrong value can rescale every object.

On an RTX A6000, depth inference alone took a median 84 ms across 22 photos after loading. Against the [upstream implementation](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4) on the same GPU, at 504 pixels on the long side with the same focal lengths, maximum per-pixel relative difference was below 0.06%. This compares implementations. It does not measure error against the real world.

### Smaller indoor model

```bash
python -m pip install '.[vision]'
robovision depth room.jpg -o room.npy --device cuda
```

`rv.IndoorDepth(device="cpu")(image)` returns a floating-point H × W array in estimated metres. This uses the pinned [Depth Anything V2 Metric Indoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) checkpoint. For offline use pass `--model-dir` or `model_dir=` pointing to a local snapshot. Only use indoor perspective images. Surfaces like mirrors, glass, thin parts and unseen backs are difficult to infer.

[One first frame from each of 12 YCB-V scenes](examples/evaluate_monocular.py) gave 19.8% mean absolute relative depth error on valid sensor pixels in (0.1, 5] metres. Rescaling each depth map to the measured median reduced it to 10.8%. That second result requires ground truth and illustrates scale sensitivity. Run `python examples/evaluate_monocular.py build/real --device cuda` with the BOP test archive below.

### Predict cameras from a short sweep

Install `.[metric]`. Use 3 to 32 overlapping, equal-size RGB views of a stationary object. For the example below the first two **camera centers** are 5 cm apart. Replace the value with your measurement. Omit `baseline` for relative camera poses with unknown scale.

```python
from pathlib import Path
import robovision as rv

motion = rv.CameraMotion(device="cuda")  # CPU also works
views, alignment = motion(sorted(Path("sweep").glob("*.jpg")), baseline=0.05)
print(views[0].intrinsics, alignment.scale_source)
print(alignment.poses[1])  # first-camera XYZ to second-camera XYZ
```

[DA3 Base](https://huggingface.co/depth-anything/DA3-BASE) is the default. `model="small"` uses [DA3 Small](https://huggingface.co/depth-anything/DA3-SMALL). Weights are pinned and verified with SHA-256. Pass `model_dir` to read a local snapshot. Only the encoder and camera head run. Both variants estimate each view's focal lengths and assume a centered principal point. The camera translation is in arbitrary units unless a scale reference is supplied. `rv.fuse` requires a scale reference before using poses in arbitrary units. With an aligned mask on each `rv.Frame`, choose one of these options.

- Pass a measured `baseline` to `rv.CameraMotion` as above. This sets the translation scale before fusion.
- For unscaled poses, pass `extent=0.24` to `rv.fuse` if the longest edge of the reconstructed axis-aligned bounding box should be 24 cm. The measurement must be appropriate for the chosen orientation. The scale applies to the camera path, mesh, texture projections, volume and collision model together.
- For an approximate result, pass `scale_predictor=rv.MetricDepth(device="cuda")` to `rv.fuse`. RoboVision compares predicted depth against the nearest reconstructed surface in up to three frames. The median factor and the individual estimates appear in `scan.fusion`. A biased depth prediction changes every length and has a cubic effect on mass estimated from volume.

On 52 [uCO3D](#public-video-data) sweeps of 16 views each, the maximum absolute difference from the [original DA3 implementation](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4) was below 0.000001 per relative transform entry and 0.001 pixels per intrinsic entry. Median warm times for 16 in-memory 640-pixel views on an RTX A6000 were 121 ms for Base and 83 ms for Small. These measurements cover the camera stage. Agreement with the same checkpoint does not establish pose accuracy. Check reprojection before relying on the result.

### Recover the camera and scale

```python
import robovision as rv

depth = rv.IndoorDepth()("room.jpg")
camera, depth_m, evidence = rv.calibrate("room.jpg", depth, monocular=True)
print(camera.intrinsics, camera.up, camera.height_m, evidence)
```

Camera coordinates are right, down and forward. The scene is Z up in metres. The origin lies below the camera on the dominant support plane. Horizontal forward defines +Y. This is a local convention. One view cannot establish an absolute compass heading.

Supply `intrinsics=(fx, fy, cx, cy)` when available. Otherwise RoboVision checks 35 mm equivalent EXIF metadata, then tries orthogonal vanishing points with the optional `camera` extra, then assumes a 60-degree horizontal field of view. Vanishing points require straight lines in perpendicular directions. Always check the recorded source and focal length. The depth fit looks for a dominant plane below the camera. A mask of known floor or tabletop pixels can be passed as `plane_mask`. A large table can become the reference plane instead of the floor. If the fit fails, supply `up` and `height` in metres. A supplied height rescales monocular depth using the support plane, while sensor depth keeps its original scale.

## Estimate size from a calibrated depth camera

If you have aligned RGB and depth, `fit` can estimate the height of an upright design and scale it uniformly. The [sample capture](examples/images/rgbd) is synthetic. The fan is 271.2 mm tall. The following command estimates 271.7 mm from depth quantized to millimetres.

```bash
robovision fit examples/images/rgbd/rgb.png --mask examples/images/rgbd/mask.png \
  --depth examples/images/rgbd/depth.png --depth-scale 0.001 \
  --intrinsics 440 440 191.5 191.5 --up 0 -0.8660254 -0.5 \
  --camera-height 0.3954258 --accept-best -o measured-fan.ggg
```

```python
import robovision as rv

base = "examples/images/rgbd/"
frame = rv.DepthFrame.read(
    base + "depth.png", (440, 440, 191.5, 191.5),
    up=(0, -0.8660254, -0.5), scale=0.001, camera_height=0.3954258,
)
result = rv.fit(base + "rgb.png", mask=base + "mask.png", depth=frame)
print(result.measurement, result.parameters)
```

- Use rectified **axial Z depth** aligned with the first full RGB image after orientation correction. Pass a numeric NumPy array to `rv.DepthFrame(array, intrinsics, ...)` or load a 2D `.npy` or 16-bit grayscale PNG. Scale means metres per unit and defaults to 1. Use 0.001 for millimetres. A distance along the viewing ray must be converted to axial depth first.
- Supply `fx fy cx cy` in pixels, with the top-left pixel center at (0, 0). World up is expressed in camera axes (right, down, forward). The default `0 -1 0` assumes a level camera. The example looks down 30 degrees.
- If the object rests on a horizontal surface, give the vertical distance in metres from the camera center to that surface as `--camera-height`. Otherwise the estimate covers only visible surfaces. An occluded base can shorten the result. Near-overhead views require the support height.
- The estimator projects foreground depth onto world up, includes the projected pixel footprint and trims 0.25% from each end. It rejects clipped subjects, fewer than 32 valid samples or less than half the foreground with valid depth. `fit` declines automatic scaling below five projected vertical pixel widths. Use `frame.measure(rv.isolate(image, mask))` to inspect a measurement, including its `underresolved` flag. Supply `--height` instead of depth when you have a better measurement.

### Synthetic sizing check

[Reproduce the depth experiment](examples/evaluate_depth.py) with `python examples/evaluate_depth.py` after installing the render extra. It renders one scaled instance of each reference at 384 × 384 from 30 degrees above the horizon, with renderer masks and floating-point depth. It compares estimated height directly to model bounds, independently of recognition. Errors below are absolute relative errors among accepted measurements.

| Base used | Accepted | Median | 90th percentile | Worst |
| --- | ---: | ---: | ---: | ---: |
| Lowest visible points | 250 / 261 | 1.74% | 5.76% | 47.38% |
| Known support plane | 251 / 261 | 0.50% | 2.70% | 15.53% |

Thin garments can be below the camera resolution. The loading ramp hides its lowest points from this viewpoint. Real depth noise, registration error and inaccurate camera poses can increase the errors. Only the scale comes from the depth frame. Geometry, proportions and behavior still come from the selected reference.

## Python and simulation

Reuse a matcher across images. Python `fit` uses guarded retrieval unless you give a `reference` or specify `accept_best=True`. Use a list of reference names as `candidates` to constrain it further.

```python
import robovision as rv

matcher = rv.Matcher()  # or rv.Matcher("mobilenet", device="cuda")
photo = "examples/images/fan.png"
for hit in matcher.rank(photo, query="cool air", interaction="turn"):
    print(hit.name, round(hit.score, 3), hit.azimuth, hit.elevation)

result = rv.fit(photo, matcher=matcher, reference="cooling_fan", height=0.40)
result.save("fan.ggg")
print(result.asset.affordances(), len(result.ggg))
```

Inputs can be file paths, Pillow images or uint8 RGB/RGBA arrays. Use `matcher.rank_batch([rv.isolate(image) for image in images])` for batches. To drive the exported fan, install `python -m pip install '.[physics]'` and run the following in a separate process.

```python
import roboassets as ra

fan = ra.Device(ra.import_asset("fan.ggg"))
fan.press("power")
fan.turn(3, steps=200)
assert fan.step(steps=120)["air.flow"] > 0
```

[RoboPhysics](https://github.com/RoboGoGoGo/RoboPhysics) runs the device. [RoboGraphics](https://github.com/RoboGoGoGo/RoboGraphics) is needed only to render the example gallery or to generate new views. Different assets use different simulation interfaces. Use `ra.deformable` for the soft shirt and flan.

## Build a new object from its outline

```python
from robovision import revolve

vase = revolve("examples/images/vase.png", height=0.20, mass=0.42, wall=0.004)
vase.save("vase.ggg")
print(round(vase.asset.radial.capacity * 1000, 2), "litres")
```

Use an upright side view with little perspective distortion. The algorithm measures widths across the mask, scales pixels by the supplied height and rotates the resulting profile around Z. Dimensions are in metres and mass in kilograms.

- With `wall`, the visual shell and segmented collision walls follow the same profile. The supplied thickness applies to both walls and base. In the physics test a bead of radius 14 mm falls through the opening and settles with its center 18 mm above ground on the 4 mm floor.
- Without `wall`, the visual shape is closed and collision uses an enclosing proxy. The solid can overestimate contact near a narrow neck.
- Handles, occlusions, asymmetric shapes and strongly tilted views need a different reconstruction method. The silhouette checks reject obvious gaps and asymmetry. The fitted body has a single color and no inferred markings, hidden components, moving parts or liquid.

</details>

<details>
<summary>Object scans, video, multiview fusion and shape evaluation</summary>

## Scan one object from an ordinary video

Walk around one stationary object, keeping it near the middle of the frame. Leave some space around it. Keep the phone upright, the zoom fixed and the background still. A short, continuous shot is better than several cuts. The scanner accepts a video or 3 to 32 ordered, equal-size photos. It needs no clicks, boxes, depth sensor, camera file or category prompt.

Try a real water bottle from [uCO3D](https://huggingface.co/datasets/facebook/uco3d). Run from a checkout. The example sets the longest side to **25 cm as an example size**. The data do not specify its physical dimensions.

```bash
python -m pip install -e '.[metric,vision,mesh]'
python examples/huggingface_data.py build/hub --category water_bottle
robovision object build/hub/uco3d/containers_and_storage/water_bottle/70-1164-44120/rgb_video.mp4 \
  --device cuda --label "water bottle" --extent 0.25 -o build/bottle
robovision asset build/bottle -o build/bottles
```

Open `build/bottle/model.glb` to inspect the textured mesh. `model.ggg` contains the rigid simulation proxy. `scan.json` records the selected frames, per-view mask agreement, camera poses, size, physical assumptions and checksums. The last command puts both models in a [RoboAssets catalog](#enrich-an-asset-library). Pass multiple scan directories to build one catalog.

```python
import roboassets as ra
import robovision as rv

with ra.ObservationLibrary("build/bottles") as library:
    bottle, = list(library)
    print(bottle.label, bottle.asset.bounds)
    print(bottle.data["evidence"]["scale_source"])

# Load the models once and process more videos.
scanner = rv.ObjectScanner(device="cuda", refine=True)
scan = scanner.video("my-sweep.mp4", samples=16, label="tool", mass=0.34)
scan.save("build/tool")
```

### Name an object from several views

You can leave the name blank during capture. Add `--recognize` to compare the object against RoboAssets reference names and common objects, or `--labels` to restrict the names you want to use.

```bash
robovision object my-sweep.mp4 -o runs/capture --recognize --refine --texture patches --preview --device cuda
robovision asset runs/capture -o build/observations
```

The [CLIP ViT-B/32](#recognize-real-cutouts-with-clip) model compares up to eight evenly spaced masked views. It uses the same retained images as the mesh. It never reads the filename to predict the class. Recognition is optional. It needs `.[vision]` and loads its checkpoint on first use. Pass `--clip-dir` to use a local checkpoint. Either `--clip-dir` or `--labels` enables recognition.

```python
import robovision as rv

scanner = rv.ObjectScanner(device="cuda", labels=["drill", "tape measure", "hammer", "wrench"])
scan = scanner.video("tool.mp4", extent=0.22)
info = scan.fusion["recognition"]
print(info["decision"], info["candidates"])
scan.save("runs/tool", preview=True)
```

For `--labels names.txt`, use one distinct name per line, from 2 to 4,096 names. The best mean cosine must reach 0.26, lead the next name by at least 0.02 and win more than half the individual views. With a custom list, the winner must also lead the best outside alternative by 0.005. Only a listed name can win. Similarities are not probabilities. The margins are heuristics chosen on development data.

**What reaches RoboAssets.** The scanner applies predicted names after geometry and physics estimation. A prediction changes neither the GLB nor the GGG. A supplied `--label` takes priority and can inform density as before. An unresolved prediction leaves the scan unnamed and the catalog uses `object`. Read `fusion.recognition` in `scan.json` or `item.data["evidence"]["recognition"]` in a RoboAssets observation library to see the source, top five candidates, votes and reason. The library flags automatic names with `predicted_label` and unresolved names with `unidentified_object`. A category alone establishes no particular mechanism or material.

In Studio, open **Filters → Object name → Review name**. Expand **Ranked names and votes** on a scan to see what the model saw in each view. Six views favored *cupcake* below, but the mean score was too close to *muffin* to assign a name.

![RoboVision Studio showing an unresolved muffin scan with the five closest names and individual frame votes](docs/studio-recognition.png)

#### Correct a name before importing into RoboAssets

Open a full local scan with a recognition report in Studio. Select **Review catalog name**, choose a suggestion or enter your own name, then **Download review**. Use the resulting file in the following command, replacing `review.json` with its actual path.

```bash
robovision asset runs/capture --review review.json -o build/reviewed
```

In Python use `rv.export_assets("runs/capture", "build/reviewed", reviews=["review.json"])`. For several scans, pass all the scan folders and repeat `--review` for each correction. Scans without a correction follow the usual naming rules. A review contains only the format identifier `robovision/label-review/1`, the SHA-256 digest of the exact `scan.json` bytes and the chosen `label`. The importer checks the report and its two models. It rejects a duplicate or unmatched review before publishing the catalog.

The imported observation stores the chosen name, original label in `evidence.label_review` and original prediction in `evidence.recognition`. The files from the scanner stay untouched. Reviews apply to catalogs. A standalone GGG contains no observation label.

#### How often is the name correct?

| Inputs and eligible names | Correct from first view | Correct top name across views | Correct in top five | Correct / accepted | Accepted with answer removed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 52 uCO3D videos, 444 default names | 27 | 36 | 45 | 16 / 16 | 3 |
| 52 uCO3D videos, 52 custom names | 39 | 44 | 51 | 26 / 26 | 2 |
| 55 YCB-Video tracks, 20 custom names | 33 | 37 | 55 | 21 / 21 | 2 |

These are small development checks. The uCO3D scanner estimates masks and camera paths from RGB with `--refine`. The YCB-Video check uses annotated visible masks, combining the two sizes of spring clamp into one class. It measures naming separately from detection. Exact class matches count. For example, *cupcake* instead of *muffin* is an error. The last column repeats each comparison with the expected prompt removed from both lists. Similar names may remain. This does not measure reliability on arbitrary unseen objects.

The additional outside-name check reduced false matches from seven to two in each custom-list experiment. It also reduced accepted correct predictions from 31 to 26 for the sweeps and 26 to 21 for the tabletop tracks. Use an existing local dataset to reproduce the [evaluation](examples/evaluate_labels.py).

```bash
python examples/evaluate_labels.py uco3d build/hub/uco3d -o build/sweep-names.json --device cuda
python examples/evaluate_labels.py ycb build/real/ycbv_test_bop19.zip -o build/tabletop-names.json --device cuda
```

### Preview a scan without running the models again

```bash
robovision preview build/bottle -o build/bottle/preview.webp
robovision preview build/bottle --overview -o bottle.png
robovision preview build/bottle --proxies -o collision.png
```

The first command renders a textured object scan on the CPU with the `mesh` and `camera` extras. It reloads the GLB and projects its base color using the saved camera. By default this is the first retained view. The last two commands use RoboGraphics and need the `render` extra. They show a shaded overview and its collision approximation. Scans without registered cameras or texture use an overview. Use a new output filename each time.

For a matching input photo, use `robovision object my-sweep.mp4 -o runs/tool --preview` or `scan.save("runs/tool", preview=True)` at capture time. This keeps a masked `source.webp` and an unlit `preview.webp` at 384 × 384. The scanner favors large, unclipped masks with good multi-view agreement. The `preview` record includes both digests, zero-based input and retained view indices, the video frame number when available, crop calibration and silhouette IoU in the crop. The crop includes the model projection and input mask in the same coordinate system. **Inspect the crop before sharing it.** Mask errors can include background pixels. A standalone scan cannot recover the original source photo later.

### Object scan options

- `--extent` measures the longest edge of the aligned bounding box in metres. `--baseline` measures the distance between the first two **sampled** camera centers. With neither option, the scanner estimates size from DA3 Metric Large. Use a measurement when fit, mass or placement matters.
- `--start 30 --stop 210 --samples 16` takes 16 evenly spaced frames in the range 30 through 209. `--long-edge` defaults to 640 pixels. For photographs, pass file names in view order. CPU is the default. Models download on first use. `--pose-dir`, `--sam-dir` and `--depth-dir` accept local checkpoints.
- [DA3 Base](#predict-cameras-from-a-short-sweep) predicts cameras. SlimSAM uses one image encoding per frame and proposes masks from several points and boxes. The scanner projects them into a coarse 3D volume, checks their agreement from each viewpoint and drops inconsistent views. It then carves a higher-resolution surface and bakes the selected images into a texture. A supplied `--label` describes the object and informs density estimates. It has no effect on segmentation or geometry.
- Add `--refine` or use `rv.ObjectScanner(refine=True)` to check the estimated cameras. It tracks RootSIFT features on the CPU, fits camera poses, one focal length and 3D landmarks together, and retries difficult paths in three overlapping windows. It assumes a static scene, square pixels and fixed zoom. It preserves a supplied baseline. It never changes poses passed directly to `scanner.scan`.
- Inspect `fusion.registration` in `scan.json`. The `feature_refinement` entry reports whether the fit was accepted, its reason, feature support and the median reprojection errors in input pixels when available. Weak or inconsistent tracks leave the original cameras in place. The default path skips this work. Refinement also enables foreground recovery for the built-in masker.
- With existing pinhole poses, pass `rv.Frame` objects and `rv.Registration` to `scanner.scan(views, alignment)`. To review the selection first, call `scanner.foreground(views, alignment)`. Supply masks on every view to bypass segmentation. Supply `--up X Y Z` in first-camera coordinates when image vertical is unreliable.
- To reconsider a weak foreground selection, use `rv.ObjectScanner(masker=rv.ObjectMasker(device="cuda", recover=True))`. Below 60% mean agreement or after a failed selection, it ranks the same proposals against visible color edges and compactness. A retry must improve mean agreement by more than three percentage points if the original succeeded. A changed selection sets `fusion.sweep.edge_recovery` in the report. The retry needs no extra neural inference.
- Mask agreement measures internal consistency. A table or stand can be selected consistently. Silhouettes alone can fill holes and concavities, miss thin parts or warp shiny and transparent objects. The result is a rigid approximation. Hidden functions, joints and material properties require additional observations or authoring.

### Objects with a flat underside

When every camera looks down on an object, the silhouettes can leave a pointed extension under it. For a box or appliance resting on a broad, flat base, try the following command.

```bash
robovision object my-sweep.mp4 -o runs/tool --device cuda --refine --flat-base
```

![Side views of the muffin and telephone reconstructed with and without trimming the hidden base](docs/base-plane.webp)

In Python, pass `flat_base=True` to `scanner.video`, `scanner.scan` or `rv.fuse`. The scanner tests horizontal slices before it builds the mesh and collision shapes. Each input view must retain at least 99.5% of its previously matched coarse foreground samples with a one-cell tolerance. A narrow support, a split object, a loss of over a third of the occupied volume or supplied depth keeps the original hull. Studio and `scan.json` report the decision under `fusion.flat_base`, including the reason and any height removed.

**Leave this off for round objects, legs, wheels or a tilted support.** A wrong up direction can cut away real geometry. Even an accurate cut leaves the top, concavities, contact footprint and scale uncertain. The side renders show the same objects at the same scale before and after, aligned to their lowest points. No underside was photographed.

### How well does an object sweep reconstruct the shape?

We ran **all 52 videos** in the [uCO3D preview](https://huggingface.co/datasets/facebook/uco3d) through `rv.ObjectScanner`. Each run sampled 16 evenly spaced input frames. We reloaded each saved GLB, checked that its bounds matched the GGG and rendered its silhouette at four intermediate video frames omitted from the input. The RGB run uses the original MP4 with no lens correction, reference masks or known camera poses. The category supplies the catalog label and density prior.

| Input for reconstruction | Views with IoU ≥ 0.50 | Views with IoU ≥ 0.75 | Median IoU | Objects with median IoU ≥ 0.50 | Nearby cloud points | Nearby surface |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original RGB video | 193/208 | 145/208 | 0.818 | 48/52 | 75.4% | 70.4% |
| Original RGB video + `--refine` | 205/208 | 168/208 | 0.844 | 52/52 | 75.6% | 73.4% |
| Original RGB video + `--refine --flat-base` | 205/208 | 168/208 | 0.847 | 52/52 | 77.3% | 78.9% |
| RGB + dataset cameras, distortion correction and up direction | 198/208 | 191/208 | 0.906 | 50/52 | 85.8% | 79.0% |
| Same cameras + dataset masks | 208/208 | 205/208 | 0.928 | 52/52 | 87.4% | 82.6% |

**Cost and tradeoffs.** All three RGB runs produced 52 loadable assets. Median time on an RTX A6000 including frame sampling and export was 2.87 seconds per clip by default and 3.74 seconds with `--refine`. The fit changed 23 camera paths. Median camera rotation error across clips fell from 1.72° to 1.28°. Median projected texture coverage fell from 77.5% to 75.3%.

| Object | Original median IoU | Refined median IoU |
| --- | ---: | ---: |
| Muffin | 7.9% | 91.1% |
| Fishing lure | 35.4% | 81.2% |
| Handbag | 35.1% | 70.7% |
| Dog collar | 46.3% | 56.8% |

Median silhouette IoU improved on 21 clips, stayed unchanged on 29, and declined on the binoculars and battery by 2.6 and 0.1 percentage points respectively. The collar still has a filled center. A strong silhouette can hide errors in holes, unseen geometry and texture.

**Flat-base experiment.** We applied the same assumption to all 52 clips, including objects that do not have flat bases. It trimmed 33 and skipped 19. The nearby surface fraction improved for 32 objects, fell by 0.2 percentage points for the vase and stayed unchanged for 19. The median silhouette score fell for 13 objects, most for the soap (1.5 points). [Inspect the decisions and scores](docs/flat-base.json).

**What this measures.** The reference cameras are in arbitrary units. For scoring, one similarity transform aligns the retained training cameras to the corresponding reference cameras. The evaluator never fits to test masks or object points. It interpolates reference poses at input timestamps and keeps the first annotation at duplicate timestamps. Test views are annotated frames near the midpoints of four separate gaps. They check interpolation within the filmed sweep. The silhouette test does not measure absolute scale, unseen backs, texture accuracy, physical behavior or performance on unrelated videos. The preview was used during development.

The final columns check shape in both directions. The **nearby cloud points** column shows how much of the reference cloud the mesh covers. The **nearby surface** column shows how much of the reconstructed surface lies close to the cloud. A low second score can reveal extra geometry, but the reference cloud can also have gaps. Each comparison uses 32,768 area-weighted mesh samples and a nearest-neighbor threshold of 5% of the cloud’s bounding-box diagonal, measured between the 2nd and 98th coordinate percentiles. The table gives medians across objects. [Per-clip results](docs/uco3d.json) include every test frame, rotation error, texture coverage and cloud distances.

```bash
python examples/huggingface_data.py build/hub --uco3d 52 --max-gib 6
python examples/evaluate_uco3d.py build/hub/uco3d build/rgb --device cuda
python examples/evaluate_uco3d.py build/hub/uco3d build/refined --mode refined --device cuda
python examples/evaluate_uco3d.py build/hub/uco3d build/flat --mode refined --flat-base --device cuda
python examples/evaluate_uco3d.py build/hub/uco3d build/calibrated --mode calibrated --device cuda
python examples/evaluate_uco3d.py build/hub/uco3d build/masks --mode masks --device cuda
```

Use `--resume` after interruption or `--score-only` to rescore existing scans. Each mode has a separate output directory with a scan for each category and a `scores.json` report. A missing scan counts as four zero overlaps. Use `--category flashlight` in the downloader with a clean directory for a one-video trial. Keep the [source attribution and license](NOTICE) with any shared derivatives.

### Smaller GLBs without rescaling the texture

New exports keep every texel touched by a UV triangle and an extra eight-pixel border. Outside those regions the encoder replaces each unused 8 × 8 block with its mean color. This helps PNG compression while retaining coarse colors for distant views. The UV coordinates, atlas dimensions, mesh and GGG stay unchanged. Use `--keep-tiles` or `scan.save(path, compact=False)` to retain all detail in the masked source tiles for editing. Existing exports stay as written.

| 52 refined video scans | Full source tiles | Compact tiles |
| --- | ---: | ---: |
| Total GLB size with texture patches | 116.9 MB | 58.3 MB |
| Median export time with texture patches | 384 ms | 242 ms |

The timing covers texture selection, baking, GLB and GGG encoding and writing to disk. It excludes camera and mask inference. We alternated the export order, reloaded both versions and compared near and distant RoboGraphics views at 512 × 512. All 104 image pairs matched pixel for pixel. With local texture selection the median GLB reduction was 44.7% and the 208 unlit reference projections also matched exactly. Other renderers can blend different colors at low mip levels. Decoded texture memory stays the same.

Use `python examples/benchmark_texture.py --texture patches` to compare the two GLB sizes on the included carton. The texture report records `compact`, `atlas_pixels` and `simplified_pixels`. A simplified pixel belongs to an unused block, including blocks that were already uniform. This is a storage optimization. Inspect exports separately for sensitive imagery.

### Preserve printed detail with texture patches

Use `--texture patches` on `object`, `fuse` or `reconstruct`. In Python use `scan.save(path, texture="patches")` or `scan.node(name, bottom, texture="patches")`. This changes only the visual export. The quick per-triangle option remains the default (`--texture local`). `--no-texture` skips the atlas.

```bash
robovision object my-sweep.mp4 -o runs/marked-tool --refine --texture patches --device cuda
```

![Held-out photos, locally selected textures and graph-cut patches for the can, handbag, flashlight and ball](docs/texture-patches.webp)

Each camera can take over a connected set of visible triangles in one graph cut. The cost favors front-facing views and agreement in broad color, with a penalty for cutting a smooth surface into many small patches. The exporter samples the original photo inside each patch. It keeps the same exposure and color corrections and the same rules for unseen areas.

On the 52 refined RGB sweeps, the median fraction of measured edges crossing between cameras fell from **22.6% to 7.9%**. The median held-out color error fell from **28.80 to 26.96**. It improved on 164 of 208 frames and on 44 of 52 objects by per-object median. All 52 GGG files stayed byte-identical. Projected area and all 208 silhouette scores stayed the same. A wrong shape or camera can still displace a stripe, as on the basketball. The sharpener’s median error rose by 1.37. [Inspect every comparison](docs/texture-patches.json).

The `texture` block in `scan.json` reports the selection mode, measured edges, seam counts and reassigned faces. A measured edge has a directly observed triangle on both sides. The patch optimizer runs on the CPU after visibility testing. It keeps local selection above 250,000 faces or four million face and view combinations and records `patch_memory_limit`. Across the 52 scans with CUDA visibility on an RTX A6000, the paired median cost of patches with full source tiles was 49 ms extra per bake. The median number of exported vertices fell by 15.8% because fewer UV boundaries needed split vertices. On the included carton the CUDA bake with full tiles took 51 ms with local selection and 102 ms with patches. Reproduce the latter with `python examples/benchmark_texture.py --device cuda --texture patches --keep-tiles`.

### Check the exported texture on held-out video frames

With an existing evaluation directory, add `--score-only --appearance` to check the GLBs without rerunning the models. You can also use `--appearance` during reconstruction.

```bash
python examples/evaluate_uco3d.py build/hub/uco3d build/refined --mode refined --score-only --appearance
python examples/evaluate_uco3d.py build/hub/uco3d build/patches --mode refined --texture patches --appearance --device cuda
```

The evaluator reloads the exported GLB and projects its unlit base color at each held-out camera. It resolves depth per pixel and interpolates texture coordinates in perspective. It then compares the result with the rectified RGB frame inside the intersection of the projected object and the reference foreground. `overlap_pixels` reports that area. A frame with zero overlap gets no color score and is excluded from `median_rgb_mae`. Check the silhouette score alongside color error because a small overlap can be misleading.

| 52 videos, four test frames each | Frames with overlap | Median RGB error ↓ |
| --- | ---: | ---: |
| Original RGB video | 208/208 | 30.94 |
| Refined RGB video | 208/208 | 28.80 |
| Dataset cameras and distortion correction | 208/208 | 26.05 |
| Dataset cameras and masks | 208/208 | 25.55 |

**Reading the error.** Each value is the median across frames of the mean absolute difference over all overlapping pixels and RGB channels, on a 0–255 scale. A lower value can still hide broken lettering or missing detail. Pose, shape, lighting, reflections and texture all affect it. [All 832 comparisons](docs/uco3d.json) include frame numbers and pixel counts.

The evaluator saves small photo, texture and silhouette previews in `OUTPUT/.robovision/<category>/` alongside the scores. Those previews include reference images. Keep them separate from the GLB and GGG when distributing an asset and follow the [source license](NOTICE).

## Start with a video

Use [persistent world memory](docs/world.md) to combine saved poses, depth maps and tracked objects into a colored point cloud, predict depth at another camera and update the map with new observations. [Action forecasts](docs/world.md#predict-the-effect-of-a-command-and-check-it-against-a-camera) cover grasping, early release, pushes and drawer pulls, with comparisons against 432 simulated Panda trajectories and six drawer trials.

For stationary objects seen by a moving RGB-D camera, `video --tracking auto` uses registered 3D surfaces by default. It compares up to 512 foreground samples per detection in a common camera frame. When depth is missing or too sparse, it uses optical flow and appearance. Choose `--tracking flow` to disable the surface comparison. Python callers can pass `registration=` to `rv.associate`. Use `record` for moving objects.

**Recover identities after leaving the frame.** Choose `video --tracking revisit` for stationary objects in an RGB or RGB-D recording. With ordinary RGB and native registration, this option estimates depth on each selected image and fits it to sparse 3D points triangulated after camera adjustment. Each keypoint uses the valid pair with the widest ray angle. A measured `--baseline` still fixes the camera spacing. Depth predictions need the indoor model or `--depth-model da3`. Inspect `depth_guidance` in scene evidence for sample counts and residuals. A frame with insufficient triangulation stops reconstruction. A continuously overlapping camera path with real translation is required. Sensor depth and `--registration colmap` provide their own registered depth maps.

```bash
robovision video workspace.mp4 --tracking revisit --depth-model da3 --record --device cuda -o runs/workspace
robovision scenario runs/workspace --steps 100 -o build/workspace
```

For a tabletop use `--tabletop` on the video command to make that surface the ground. In Python pass `revisit=True` and `registration=alignment` to `rv.associate`. When the normal gap limit expires, this second pass compares up to four views per track. It requires the same majority label, matching color and overlapping 3D surfaces from two distinct pairs of views. Close alternatives stay separate. The earlier track keeps its ID. Inspect `tracks.json` for `revisits` and `recovered_views`. A return with little visible surface in common can still become a separate track. Leave this off for moving objects.

In a [controlled gap test](docs/ycbv-revisits.json) on 12 YCB-Video RGB-D clips, we hid all detections for three middle keyframes in each clip and set the local gap limit to two. With a fixed identity mapping for each clip, registered surface tracking retained 250 of 424 matched detections. Rechecking returns retained 364. Identity switches fell from 51 to 20. Neither method mixed two annotated objects in one track among matched detections. This tests detection gaps with continuous camera tracking. It does not establish room-scale accuracy. Reproduce it with `python examples/real_tracks.py build/real/ycbv_test_bop19.zip build/takes --gap-test 3`.

On the [same 138 keyframes](docs/ycbv-tracking.json) from the 12 YCB-V sequences, 577 of 608 eligible object appearances had a mask match. With one fixed mapping from tracks to annotated instances throughout each clip, flow retained 545 of those matches and surface tracking retained 571. ID changes between successive matched appearances dropped from 17 to 2. The scorer did not find a track shared by two matched targets with either method. This test measures continuity on detectable objects and cannot rule out identity errors on unannotated items.

```bash
# Reuse the recordings from the real-image check. No new neural inference.
python examples/real_tracks.py build/real/ycbv_test_bop19.zip build/takes
```

Move the camera sideways or around a stationary group of objects. Keep adjacent views overlapping and the focal length fixed. Include textured surroundings. For a first run from a checkout, use

```bash
python -m pip install '.[camera,mesh,vision]'
robovision video kitchen.mp4 -o kitchen
```

The default hybrid detector uses Grounding DINO, SlimSAM and Mask R-CNN. The models download on first use. CPU works. Use `--device cuda` for GPU inference and voxel integration. For batched detection choose `--backend maskrcnn --batch-size 2`. Hybrid detection processes one image at a time. `--cache masks` stores compressed detections keyed by frame content and model configuration. Rerunning with different fusion settings can reuse those masks. Keep this local cache outside the output directory.

**Multi-view RGB video.** To generate observed objects and a scene from the same sweep, install the optional solver and use one RGB clip. No masks, camera poses or depth maps are required.

```bash
python -m pip install '.[photogrammetry,vision,metric,mesh,physics]'
robovision asset bench.mp4 -o bench-assets --keep-recording bench-take \
  --registration colmap --depth-model da3 --limit 12 --tabletop
robovision scenario bench-take -o bench-scene --steps 100
```

This option uses the [shared camera solver](#register-an-overlapping-photo-set) to guide DA3 in every selected frame, then tracks objects in 3D and fuses their masks, depths and colors. `asset`, `scenario` and `video` accept `--registration colmap` directly. Use `--device cuda` for neural inference and fusion. Feature matching runs on CPU, compares all selected pairs and takes longer with many frames. Keep the tabletop in view or omit `--tabletop` for general scenes.

For better metric scale supply `--distance U1 V1 U2 V2 METRES` or `--anchor U V Z` in the first frame. A measured first-pair `--baseline` is another option. In video `--camera-height` places the coordinate origin. It does not rescale the scan. Recordings mark inferred depth as `monocular` even with a measured scale. Inspect the source masks, scale evidence and validation issues before using a scene for manipulation.

**Scale and placement.** The default `--registration native` path uses first-frame indoor depth to estimate RGB video scale from triangulated features. Estimated camera intrinsics, scale and orientation can all be wrong. Inspect `cameras.json` before using the measurements. For better accuracy supply `--intrinsics FX FY CX CY` and `--up X Y Z` in first-camera axes. Use `--baseline METRES` if you know the spacing of the first two selected camera centers. With native registration, a measured baseline and no up direction, the camera is assumed level.

For aligned sensor depth use six-digit filenames matching the original zero-based video frame numbers, such as `000000.png` or `000004.npy`. The scale is metres per pixel value. For example, if your depth maps use millimetres and the camera matches the calibration below, run

```bash
python -m pip install '.[camera,mesh,vision,physics,render]'
robovision video desk.mp4 -o desk-scan --sensor-dir depth --depth-scale 0.001 \
  --intrinsics 600 600 319.5 239.5 --up 0 -0.8 -0.6 --tabletop \
  --device cuda --steps 100 --preview physics
robovision validate desk-scan --steps 100
```

The render extra needs Rust and a supported graphics driver. With `--tabletop` the detected table defines the ground plane. A scan whose base lies within 25 mm of a lower object's top, with its center above that object, can also be seated on that object. Review `support_candidate` before using a stack. When available, measured table depth sets camera height. Otherwise the median recovered object base sets zero unless `--camera-height` is supplied. With measured height, scans over 6 cm from an eligible support or more than 25 mm below the table are rejected. Multi-view table outlines help reject background objects. Nested masks and spatially overlapping reappearances can indicate duplicate tracks. For intermittent part detections, the filter requires at least three shared views with 70% mask containment, a median containment of at least 70% and more than 65% shared volume in the smaller collision proxy. With measured depth, a small detection repeatedly lying on the surrounding surface can be a label or printed marking. The filter compares sensor depth against a fitted plane in at least three views. `unresolved_relief_on_…` means the readings could not establish a separate solid. Very thin real objects can also fail this check. Rejected masks remain in the recording for review. Inspect `rejected_tracks` for every exclusion. Seating offsets are recorded separately from contact corrections. The latter are limited to 3 cm per object by default. Set `--refine 0` to disable contact corrections.

### Register an overlapping photo set

The optional `photogrammetry` extra uses [PyCOLMAP](https://colmap.github.io/pycolmap/) on CPU to match features, triangulate landmarks and optimize one camera path. It scales a dense depth prediction for each frame to agree with the landmarks. A local correction follows image position and predicted depth, fading out where landmarks are scarce. An optional measurement scales all depths and camera translations together. The original RGB pixels and any object masks stay aligned.

```bash
python -m pip install '.[photogrammetry,metric,mesh]'
```

```python
from pathlib import Path
import robovision as rv

frames = [rv.Frame.capture(file) for file in sorted(Path("walk").glob("*.jpg"))]
aligned, poses, evidence = rv.register_rgb(
    frames, predictor=rv.MetricDepth(), refine_focal=True,
)
print(aligned[0].intrinsics, poses.scale_source, poses.diagnostics)
```

Use three or more overlapping views from a single fixed lens. With camera calibration pass `intrinsics=(fx, fy, cx, cy)` to each `Frame.capture` and omit `refine_focal`. Otherwise the solver assumes square pixels and a centered principal point. For known scale pass `baseline=0.05` for 5 cm between the first two camera centers, `distances=[(u1, v1, u2, v2, metres)]` for a known length or `anchors=[(u, v, z)]` for an axial range. Pixel measurements use the first image.

Each returned frame carries predicted depth in metres. If you supplied a mask per frame, `rv.fuse(aligned, alignment=poses, up=up)` can build one textured object. Supply the upward direction in first-camera coordinates. Review reprojection errors and scale evidence. Low reprojection error alone cannot establish metric scale. A stationary camera, pure rotation, motion blur, repeated patterns or a moving subject can prevent registration. The solver requires all selected views to be connected and uses temporary files for the images and feature database.

### What gets saved

| Path | Contents |
| --- | --- |
| `scene.json` and `assets/` | Object names, labels, poses in metres, relationships, rejected tracks and content-addressed GLB and GGG files |
| `cameras.json` | Original frame numbers, camera transforms, scale source, inlier diagnostics and loop matches |
| `tracks.json` and `masks/` | Detection scores, recovery events and full-resolution masks, including rejected tracks |
| `validation.json` | Support and intersection checks plus displacement and rotation when `--steps` is positive |
| `preview.mp4` | Selected views with tracked outlines, or a side-by-side rendering and simulated drop with `--preview physics` |

The default preview shows accepted objects in color and rejected tracks in gray. Use `--preview none` if MP4 encoding is unavailable. A saved scene can have unresolved issues. Inspect `validation.json` or run `robovision validate` to get a failing exit status on review findings. The optional drop preview is a separate experiment from the stability check at the recovered poses.

Keep at least three observations per object by default. `--min-views` increases or decreases this threshold. `--max-gap` controls re-identification after missed detections. `--min-motion 0.045` selects frames after the median feature motion reaches 4.5% of image width. `--stride` skips decoded images. Selection stops at 48 views by default, configurable up to 128 with `--limit`. Check `limit_reached` in `scene.json`. Long recordings may need a larger stride or separate overlapping clips. Repeated textures, cuts, fast motion and independently moving objects can break registration.

### Real video results

For comparison, the original 0.8 run used a single support level. The [video evaluation](examples/evaluate_video.py) uses all 12 YCB-V test sequences in the [BOP archive](#real-image-checks). It converts the ordered samples to MJPEG and uses aligned sensor depth, intrinsics, first-frame up, automatic hybrid segmentation and tabletop placement. Each sequence uses up to 12 views, with a minimum of five detections per accepted track. Ground-truth masks are used only for scoring. These are development results on an annotated tabletop dataset.

| Check | 0.8 | 0.9 | 0.10 |
| --- | ---: | ---: | ---: |
| Scenes exported | 12 / 12 | 12 / 12 | 12 / 12 |
| Selected views | 139 | 139 | 139 |
| Annotated objects matched | 51 / 55 | 51 / 55 | 51 / 55 |
| Exported objects | 69 | 62 | 62 |
| Unique matches per export | 73.9% | 82.3% | 82.3% |
| Scenes passing contact checks and 100 gravity steps | 6 / 12 | 11 / 12 | **12 / 12** |

Sequence 58 had a 22.6 mm overlap in 0.9. With sensor depth, 0.10 retries unresolved tabletop intersections by fitting the horizontal orientation of each object in the affected group. It rebuilds the meshes and collision proxies in those frames. The alternative must keep every object, pass the geometric checks and stay within the original translation budget. The scene records the affected tracks in `evidence.oriented_refit`. Applying this technique to every object caused three other sequences to fail in a comparison run.

A match requires median visible-mask IoU of at least 0.50 against the same target across a track's observed views. We count each target once per scene. Of the 62 exports in 0.10, 11 did not add a unique match. These can include real background objects. The test measures neither label accuracy nor unseen geometry. Check each scene before simulation. These figures use the standard contact assumptions, without optional material inference.

The contact test clips pairs of collision blocks to their common horizontal footprint and checks whether the projected center lies in the convex hull of all supporting patches. This accounts for a box resting across several distinct blocks. The separate gravity check runs for 0.5 s. The older [0.8 replay](docs/ycbv-49.mp4) shows the box penetrating its support. In the [0.9 replay](docs/stack.mp4) the stack stays upright.

```bash
python examples/evaluate_video.py build/real build/video-results --device cuda --steps 100
python examples/replay_video.py build/video-results/000049/scene build/video-results/000049/source.avi
```

### Use the tracking API

For multiple objects, sample a moving camera sequence and detect objects on each selected view. `associate` uses optical flow, overlap and color to assign each detection to at most one track. It can recover an identity after up to four missed views. Similar objects can still swap identities.

```python
import robovision as rv
from robovision.video import decode

views = rv.sample_video(decode("clip.mp4"), limit=32)
detector = rv.Segmenter("maskrcnn", device="cuda")
objects = rv.detections(views, detector, batch_size=2, cache="masks", namespace="maskrcnn-v1")
for track in rv.associate(views, objects):
    print(track.name, track.label, len(track.observations), track.recovered)
```

Track keys and recovered indices refer to the selected views. `views[i].index` gives the original frame number. Change the cache namespace whenever the detector or label vocabulary changes. Mask R-CNN batches inference on the selected device. Other detectors process each view separately.

### Follow a supplied first mask

Use a slow camera move around **one stationary rigid object**. Supply a white-on-black mask aligned to the first frame. A mask from `robovision segment` works after you check its outline. Keep the object in view and include textured surroundings. Install `.[camera,mesh,vision]` for this example.

```bash
robovision keyframes clip.mp4 --mask first-mask.png -o selected --limit 8
robovision fuse selected/views.json --estimate-scale --device cuda -o object-scan
```

Inspect the selected masks before fusion. `keyframes` propagates one mask with dense optical flow, checks forward and backward agreement, then samples views with enough foreground motion. `--min-motion 0.06` means a median shift of 6% of the image width since the last selection. The default processes every frame until ten views are selected or the video ends. `--stride` skips decoded frames and can miss fast motion. For a stream of RGB arrays use `rv.keyframes(images, first_mask)`. This tracker can drift and stops on large mask changes or unreliable motion. It cannot reacquire a hidden object or track independently moving parts.

For calibrated cameras pass `--intrinsics FX FY CX CY` and `--up X Y Z` to `keyframes`. For reliable metric scale enter the measured spacing of the first two **selected** camera centers as `baseline_m` in `views.json` and omit `--estimate-scale`. If that spacing is unavailable, `--estimate-scale` estimates it from first-frame indoor depth at triangulated features. Check `scale_source` and the relative deviation of those estimates in `scan.json`. A low deviation cannot rule out a shared scale error. Estimated scale applies to both dimensions and inferred mass.

The [tracking check](examples/evaluate_tracking.py) starts with the largest visible target in each of 12 ordered YCB-V sequences and requests six views with a 5.5% motion threshold. Nine sequences produced all six views. Three stopped on inconsistent motion. Median mask IoU across the 45 tracked views from completed sequences was 0.915, excluding the supplied first masks. This measures tracking on sampled image sequences, separately from camera registration and 3D reconstruction.

## Fuse photographs of one object

Install `.[camera,mesh]`. Supply overlapping images and a mask of the same object for each image. Use the white foreground of a grayscale mask or an alpha channel. This example `views.json` uses millimetre depth PNGs, a camera tilted toward the table, and the same intrinsics for both images.

```json
{
  "intrinsics": [600, 600, 319.5, 239.5],
  "up": [0, -0.8, -0.6],
  "depth_scale": 0.001,
  "resolution": 64,
  "views": [
    {"image":"left.jpg", "mask":"left.png", "depth":"left-depth.png"},
    {"image":"right.jpg", "mask":"right.png", "depth":"right-depth.png"}
  ]
}
```

```bash
robovision fuse views.json -o object-scan
```

For RGB alone, omit the depth paths and supply `"baseline_m": 0.12` at the top level, replacing 0.12 with the first camera displacement. Paths are relative to the manifest. Each view can override `intrinsics` or `depth_scale`. Supply the up direction in first-camera axes. `"foreground": true` restricts feature matching to masked pixels. Set `mass_kg` or `density_kg_m3` if known. The default matte model assumes 300 kg/m³.

The output contains `model.glb` with an embedded texture atlas, `model.ggg` with contact blocks, and `scan.json` with poses, scale source, surface coverage and the asset-to-first-camera transform. The shape combines silhouette votes and truncated signed depth near observed surfaces. Measured occluders can hide parts of an object. Areas behind visible surfaces can remain filled. Check the back and base before using the model for manipulation.

Add `--device cuda` with a CUDA build of PyTorch for GPU voxel integration. CUDA also batches texture visibility for pinhole views of equal size. Registration, surface extraction and atlas packing use the CPU. In Python use `scan = rv.fuse(frames, alignment=alignment, up=up)` to reuse registered poses across masks, or `rv.fuse(frames, baseline=0.12)` to estimate poses during fusion. Use `scan.node("part", (0, 0, 0))` to create a scene node with both geometry representations.

### Experimental learned shape completion

Use `--complete` or `completion=True` to infer which parts of the silhouette volume may belong to the object. The bundled model needs PyTorch. It scores a normalized 32³ grid, then removes unlikely material inside the visual hull while retaining voxels supported by nearby depth during that step. The subsequent surface extractor keeps the largest connected component. The prior cannot add material outside the initial volume, recover an unseen label or verify that a hole is functional.

The [training script](examples/train_completion.py) generates boxes, curved solids, cylinders, rings, arches and other shapes, then projects them from several angles. The 189 KiB checkpoint was trained for 1,800 updates with 12 synthetic examples per update. On 256 additional samples from the same generator, mean voxel IoU was 0.492 for the input volume and 0.753 after completion. This measures a synthetic task. Reproduce the training run with `python examples/train_completion.py build/prior.npz --device cuda`. Training requires a CUDA device with bfloat16 support or `--device cpu`.

For an experimental alternative, use `--detailed` with `video` or `fuse`, or `completion="detailed"` in Python. It adds a second channel for voxels near measured surfaces. Training includes cup handles, open containers, narrow webs and through-holes. Run `python examples/train_completion.py build/detailed.npz --detailed --steps 3200` to train on 38,400 procedural examples. Mean occupancy IoU on 256 additional generated shapes went from 0.516 to 0.748. The test distribution differs from the original model.

On real YCB-V images the alternative reached median silhouette IoU of 0.867 with sensor depth and 0.608 with RGB alone. The RGB result was similar to the original prior and the RGB-D result was lower, so `--complete` still selects the original. Add `--detailed` to the fusion benchmark to reproduce the alternative.

### Real multi-view results

The [fusion benchmark](examples/evaluate_fusion.py) uses the same 53 YCB-V targets and held-out cameras as the single-view check above. The median viewing angle relative to the first input is 29.7°. Each row shows median silhouette IoU in the held-out view. An overlap of 1 would mean identical projected silhouettes.

| Inputs | One view from v0.6 | Multi-view geometry | With learned completion |
| --- | ---: | ---: | ---: |
| RGB with measured first-pair baseline for multi-view scale | 0.271 | **0.608** | 0.608 |
| RGB-D | 0.819 | 0.873 | **0.880** |

Use `--complete` selectively. It improved 24 of 53 RGB-D fits and 28 of 53 RGB fits. The median moved less than one percentage point in either setting, so the prior stays off by default. In the absence of near-surface depth evidence it retains at least two thirds of the initial occupied voxels before connected-component filtering. Inspect `fusion.completion` in `scan.json` for the applied mode.

These are development measurements. We used the results to improve camera fitting and training. Each trial uses 8–10 visible masks of the same instance, calibrated intrinsics and an up direction. Annotated camera positions select input viewpoints and give the RGB run one baseline length. Registration itself estimates relative poses from the images and available depth. All evaluation frames are excluded from the inputs for that sequence. The score includes placement error and compares each object rendered alone to its full annotated silhouette. It does not measure autonomous detection or motion tracking.

On the 0.8 RTX A6000 run, median per-object fusion with completion took 38 ms for RGB-D after registration. Camera registration took a median of 467 ms across RGB-D trials. This excludes disk access, rendering and texture export. Register once and reuse the poses across objects. Install `.[camera,mesh,render,ml]` and use the [BOP test archive](#real-image-checks) to reproduce the comparison.

```bash
python examples/evaluate_fusion.py build/real build/fusion-results --device cuda
```

## Register photographs automatically

Install `.[camera]`. Take overlapping pictures of a stationary scene with some translation between exposures. Use rectified images. Supply each camera’s `(fx, fy, cx, cy)` in pixels when known. Without these, `Frame.capture` estimates intrinsics. Each pose maps a point in the **first camera** into the current camera, with X right, Y down and Z forward.

```python
import robovision as rv

frames = [rv.Frame.capture(path, intrinsics=(600, 600, 319.5, 239.5))
          for path in ["left.jpg", "center.jpg", "right.jpg"]]
alignment = rv.register(frames, baseline=0.12)
print(alignment.report())
```

Here `0.12` is the measured distance in metres between the first two camera centers. With aligned axial depth, pass `depth=depth_m` into `Frame.capture` and omit the baseline. Supply `mask=mask_path` and use `foreground=True` to restrict matching to one rigid object against a changing background. Full-frame matching assumes a static scene.

Registration matches local features. The first RGB pair estimates an essential matrix and triangulates landmarks. RGB-only adjustment uses a Cauchy loss with a 0.65 pixel scale to downweight mismatched landmarks. Depth observations supply metric landmarks directly. Subsequent views use robust perspective-n-point fitting with recent frames and the first frame as references. On a revisit, the solver checks up to two older views for at least 20 geometrically consistent landmark matches. The `loop_views` entries identify accepted constraints by zero-based view index. Sparse bundle adjustment jointly refines camera poses and shared landmarks using a robust reprojection loss, optional depth residuals and a fixed scale. The final camera system is still dense, so use keyframes for long recordings. Inspect the initial per-view inlier counts, reprojection errors and the adjustment summary in the first registration entry. A small pixel error can coexist with an incorrect pose on repeated patterns. Pure rotation, motion blur, weak texture and large jumps can prevent alignment.

## Reconstruct a shape outside the catalog

![Orthographic front and side images, collision proxy and textured reconstruction of a marked bridge](docs/bridge.png)

```bash
python -m pip install '.[mesh]'
robovision reconstruct examples/images/bridge/object.json -o scan
```

The included example uses three generated orthographic inputs, including a top view. The last two images above are [RoboGraphics renders of the reloaded files](examples/bridge.py). Here is a smaller manifest for two registered views of the same volume.

```json
{
  "size_m": [0.16, 0.16, 0.16],
  "mass_kg": 0.45,
  "resolution": 64,
  "views": [
    {"image": "front.png", "projection": "front"},
    {"image": "side.png", "mask": "side-mask.png", "projection": "right"}
  ]
}
```

Each full frame must span the corresponding face of the volume from (0, 0, 0) to `size_m`. Front looks along +Y, right along −X, top down −Z. Up in the first two images is +Z, and in the top image +Y. A single orthographic view yields an extrusion through the specified volume. For perspective photographs provide the **3 × 4 projection matrix** `K[R|t]` in place of each string. It maps common Z-up coordinates in metres to homogeneous pixel coordinates with axial depth as the third component. Optional `depth` points to an aligned NumPy array of axial metres. Paths are relative to the manifest.

The implementation intersects silhouettes, removes space in front of valid depth observations, keeps the largest connected component, smooths it and extracts a closed triangle surface. Use `max_misses` to permit a limited number of inconsistent masks or depths per voxel. `depth_tolerance_m` adds a margin to protect thin surfaces. The longest grid axis has 16–160 cells. Hidden concavities, incomplete coverage and pose errors can change the shape.

- `model.glb` contains the visual surface with glTF Y up.
- `model.ggg` embeds a lower-cost box approximation for RoboAssets, centered at the bottom with Z up. One box uses L0 contact. Multiple boxes use compound L1 contact. Small holes can close in the proxy.
- `scan.json` records the local origin in the capture volume, physical extent, occupied volume, view count, triangle and box counts.

**Real example.** After downloading the BOP files below, run `python examples/scan_mug.py build/real build/mug`. Twenty real YCB-V masked views with supplied poses gave absolute X/Y/Z extent errors of 0.95/11.38/10.49 mm for this mug. This is one development example. Its mass is an input assumption. Adding `--depth` reduced the Y error but cut away part of the thin handle. The script uses known calibration and masks. It does not estimate camera motion.

### Color, markings and material finish

The GLB embeds a UV texture atlas from masked foreground pixels. Each triangle picks a facing camera using approximate visibility and optional depth checks. The label, stripes, vents and screw heads in the example are source pixels. They do not create mechanical parts. Pinhole views share an exposure reference based on overlapping, unclipped surface samples. For each view with at least 96 shared color samples, RoboVision estimates a bounded RGB correction on half the faces. It applies the correction only when the median color disagreement on the other half drops by more than 25%. The texture report includes `exposure_gains` and `color_gains`. For three or more pinhole views, the GGG base color uses the median of up to nine masked view medians to reduce the influence of an unusually tinted or close first view. The selector favors neighboring triangles using the same camera to reduce seams. It extends color by up to three adjacent triangles across small gaps, avoiding sharp edges. Larger unseen regions retain the first image's median foreground color. The `texture` report records per-view gains, visibility device and extended coverage separately from direct observations. `scan.json` reports the area fraction assigned a source image. Input lighting, mask errors and seams can remain visible. Check the masks before sharing. Use `--no-texture` to omit the atlas.

The `finish` option selects a roughness and metallic preset (`matte`, `polymer`, `ceramic`, `steel`, `rubber`, `wood`, `glass`, `fabric` or `paperboard`). These values are assumptions. A color photograph alone cannot measure reflectance or friction. GGG keeps the color and finish on the proxy. To attach the higher-detail skin in a simulation, install the render and mesh extras and use both files together.

```python
from dataclasses import replace
import roboassets as ra

asset = ra.import_asset("scan/model.ggg")
visual = ra.import_mesh("scan/model.glb", name="scan", mass=asset.parts[0].mass)
placed = ra.Place("bridge", asset)
scene = ra.Visuals([placed], skins={"bridge": replace(visual, asset=asset)}).scene
```

On the included seven-view carton with 33,160 faces, CPU and CUDA selected the same camera for every face. Median visibility time was 26.2 ms on CPU and 7.1 ms with CUDA. Full atlas assembly including color checks took 73.7 ms and 53.5 ms respectively, up from 64.7 ms and 46.1 ms in the 0.9 run. These are five warm runs on one machine with an RTX A6000. They exclude scene reconstruction and GLB encoding. Reproduce with `python examples/benchmark_texture.py --device cuda`.

### Estimate an object material

Install `.[camera,mesh,vision]` and add `--materials` to `fuse`, `video` or `scene --mesh`. The estimator runs CLIP on up to six masked views at once. Use `--clip-dir` for local weights. On a single photograph it applies to recovered meshes, leaving existing catalog materials unchanged. Use `rv.MaterialEstimator` to reuse the model in Python.

```bash
robovision fuse examples/images/carton/views.json --materials -o material-scan
```

The [material estimator](src/robovision/materials.py) compares eight broad material prompts. It falls back to matte if the top mean cosine is below 0.18, the lead is below 0.005 or fewer than half the views agree. On the rendered carton, cardboard ranked first but the lead was just 0.0028, so the estimator kept matte. Metal maps to a steel preset. Glass stays opaque and textiles stay rigid.

For `fuse`, supply `label` in the manifest to distinguish common hollow containers and appliances from solid objects. Video and single-view mesh recognition use detected labels. These simulation presets account for approximate empty volume. Contents are unknown. An explicit `finish`, `mass_kg`, `density_kg_m3` or `friction` overrides the corresponding inference.

Inspect `fusion.appearance` for scores and `physics` for the local center of mass of the uniform-density contact blocks and the visual mesh centroid. GGG stores mass, density and friction readings. The uncertainty values are sensitivity assumptions, including 75% for inferred bulk density and 0.2 for dry friction. They are not calibrated confidence intervals. Restitution is an advisory estimate in the scan report. The current GGG adapter does not pass it to the solver.

### Simulation assumptions and proposed controls

Provide `mass_kg` for weighed objects. Otherwise the scan can multiply occupied volume by `density_kg_m3` or a material prior. The [simulation priors](src/robovision/proposals.py) include solid and effective density presets. Specify `friction` to override the generic contact estimate. A visual hull can fill cavities, and using solid density for a hollow appliance can greatly overestimate mass. The GGG collider and `scan.json` retain the input source for each assumption. Values are classified as estimates until independently verified.

`segment --propose` includes the template's joints, handle points, sites (including buttons), actions, travel units and moving collider parameters in `instances.json`. Inspect any loaded asset with `rv.describe_controls(asset)`. All coordinates are in the object's initial local frame. Template controls represent capabilities of the proposed simulation model. The detector only supplies a category.

</details>

<details>
<summary>Interactive objects, mechanisms and controls</summary>

## Interactive objects

**Make an existing scan interactive.** [Discover independent controls](#discover-independent-controls-in-one-recording) from calibrated RGB-D. Recover drawers, hinged doors, buttons and rotary dials. Repeated demonstrations can reveal [how a press or turn changes an indicator](#learn-a-visible-response). Use [a dial video with four corners](#recover-dials-without-depth) or a [single moving panel clip](#discover-a-moving-panel-from-video) with a motion-plane calibration when only RGB is available. Both routes produce a working asset for Studio. Watch the [drawer contact test](docs/discovered-tray.webp).

**Try a working device locally.** Run `make run` and open [Controls](http://127.0.0.1:3020/?view=controls) to press buttons and turn a dial in the browser. With the `render` and `physics` extras, run `python examples/learn_panel.py build/panel`. The [example](examples/learn_panel.py) streams a rendered recording, exports an interactive GGG and verifies a robot probe pressing the switch. It needs no model or dataset download.

![Observed and reconstructed panels responding to a new overlapping sequence of button presses and knob turns](docs/learned-panel.webp)

*Both views use RoboGraphics. The left panel follows its authored logic. On the right, RoboVision uses rules fitted from the earlier RGB-D recording. The light percentages compare measured and predicted visible brightness on a common scale. The lower traces show commanded joint fractions.*

## Make a rigid scan interactive

A scan tells you where surfaces are. Film the control moving to measure its path. Use a reviewed model for effects that cannot be read from a surface, such as a microwave stopping when its door opens.

### Recover dials without depth

For marked knobs, use a **fixed RGB camera**, a rigid scan with credible dimensions and a fully visible panel. Start at rest. Turn one knob at a time through a substantial arc with intermediate positions and include returns. A moving pointer and a visible circular edge are required. No marker color or dial bounding box is needed.

```json
{
  "video": "panel.mp4",
  "face": "-y",
  "face_pixels": [[120, 90], [560, 85], [553, 350], [118, 358]]
}
```

Save this example as `panel.json` beside the clip and replace the pixel pairs with the housing corners. For a −Y front, go clockwise from the top left. A camera calibration with `intrinsics` and `world_from_camera` in scan coordinates can replace `face_pixels`. The metric scale comes from the scan.

```bash
robovision discover build/scan --capture panel.json --rgb-dials --validate --preview -o runs/dials
robovision asset build/scan --parts runs/dials/parts.json -o build/rotary-library
```

In Python use `rv.discover_dials(node, images, face="-y", face_pixels=corners)` with RGB uint8 images. The estimator rectifies the panel, finds changing patches and fits the marker path to a circle. It checks the radius against the visible rim, tracks clockwise or counterclockwise rotation and rejects indistinguishable motions. Missing angles remain null. Repeated turns can support an [indicator rule](#learn-a-visible-response).

**What this establishes.** The visible trajectory constrains the angle, axis and radius. A physical cap is a simulation assumption. A rotating graphic on a display can look similar. The cap sits at the scan front. Its default thickness is 60% of median fitted radius capped at 20% of housing depth. Pass `--cap-depth-m 0.008` for a known 8 mm thickness. The `rgb_prior` report records the choice. Use a shallow face angle to reduce parallax. Small or obscured pointers and video compression can hide motion. This mode makes no inference about push travel or hidden circuitry.

**How well did it work?** The [rendered evaluation](docs/rgb-dials.json) used a dimmer, fan, hob valve, mixer and bench supply. For each, the detector received color frames, camera calibration and the rigid envelope. The [scorer](examples/evaluate_parts.py) used reference labels and joint coordinates after prediction. It counted only rotary controls. A separate button moved in each active clip.

| Rendered inputs | Dials passing | Angle RMS error per dial | Reference mask IoU |
| --- | ---: | ---: | ---: |
| Original RGB | 5 / 5 | 0.87° to 1.89° | 0.578 to 0.867 |
| RGB with noise and JPEG quality 60, two seeds | 10 / 10 | 1.21° to 3.76° | 0.578 to 0.917 |

Each accepted trace had all 60 samples and reached both simulated stops. The evaluator required IoU of at least 0.5, a matching direction, at least 90% coverage and RMS error no greater than 10% of demonstrated travel. Ten additional clips with drawers, keys, doors or still objects produced no dials. These trials repeat the same five designs. The fan test illustrates the risk of inferring collider size from angle quality. Its clean angular error was 1.89° even though the cap overlapped the reference by only 0.578 IoU. Real appliance footage remains unverified.

```bash
# Run both development and transfer. Omit the last two options for clean RGB.
python examples/evaluate_parts.py --rgb-dials --suite rotary --split transfer --validate --jpeg 60 --rgb-noise 2
# Use --seed 867 for the second noise draw. Use --suite panels for distractors.
```

### Discover independent controls in one recording

Start with the object at rest. Move its controls through separate cycles with intermediate positions. A stationary RGB-D camera can distinguish parts that have different displacement histories, including controls that touch in the starting image. Cover the full face of the object and keep some of the surrounding housing still. Use the `camera` extra for a video file and `physics` for the optional stop checks.

```bash
# A fixed-camera RGB-D recording with the rigid object in its starting layout
robovision discover build/take --select cabinet --tray --validate --preview -o build/controls
robovision asset build/take --parts build/controls/parts.json -o build/library
robovision scenario build/take --parts build/controls/parts.json -o build/interactive-room

# A standalone scan with a calibrated capture in the same object-local coordinates
robovision discover build/scan --capture capture.json --face=-y -o build/face
```

Use `--capture` with a JSON document containing `depth` (an ordered list of paths to aligned axial depth arrays in metres, one `.npy` per frame), `intrinsics` (3×3) and `world_from_camera` (4×4 camera-to-scan transform). Optional `video` supplies matching RGB frames. For an existing action recording without `--capture`, the camera pose is transformed from world coordinates into the selected object's local frame. With either source, the largest fully visible face is used by default. Use `--face=-y`, `--face=+z` or another signed local axis to select a different one.

* `discovery.json` records the status, fitted controls, rejected motion candidates and stop transitions. Frame numbers in the events index the analyzed sequence. A recording also supplies the original frame indices and timestamps. If nothing qualifies, this report is the only output.
* `--preview` adds an animated, self-contained `preview.glb` with the same link pivots and strokes. It uses recorded timestamps or a playback rate of `--fps 30` for untimed frames. A link with missing samples stays at rest in the animation. The report lists these links under `preview.static_joints`. Binary indicators light up and proportional signals use a bar. Use the GGG and response data for simulation.
* `--appearance` includes an animated preview and embeds a rectified RGB texture from the first frame. This opt-in preview **contains source pixels**. Inspect it before sharing. The texture follows exposed planar faces of the housing and moving parts, so printed details on a key move with that key. Occluded areas, backs and round dials use simpler materials. Lighting from the capture is baked into the texture. In Python, pass `appearance=True` to `discover_parts`. The plain GGG and numeric plan contain no embedded images.
* `parts.json` uses `robovision/parts/2`. Each control has a local footprint made of disjoint rectangles in the two remaining axes, in XYZ order. `positions` gives a trajectory from rest. Missing samples are `null` and break event continuity. Controls can be reviewed and edited before exporting. `model.ggg` contains the assembled simulation model without the image sequence.
* For hinged panels the detector fits changing surface planes to a shared edge pivot. It estimates the grip from raised geometry near the far edge when visible. Inspect `hinge.axis`, `hinge.pivot_m`, `hinge.surface_m` and optional `hinge.grip_bounds_m`. Positions and travel are in radians for hinges and metres for slides and pushes. Use `--hollow` only if you want to assume an empty compartment behind a hinged door. The fit needs intermediate views, an axis parallel to a face edge and a clear view of the closed front.
* A dial needs a raised circular cap with an observable rotating index. An RGB camera can see a printed index. Depth alone can detect a raised one. The detector checks the cap rim and tracks a constant-radius arc through intermediate positions. Use a sweep between 0.45 radians and one revolution. `dial.center_m` is the center of the cap surface. `dial.index_m` is the starting offset from that center in the two face axes. The rectangular footprint encloses the circle. The GGG uses a round visual cap and nine inscribed collision boxes with a turn site. A featureless knob can rotate without observable motion.
* For a flat panel containing only buttons and dials on a single-box scan, RoboVision measures the stationary front (`panel_m`) and each resting button surface (`surface_m`) when there is enough consistent depth. Both are absolute coordinates on the face normal axis. The exposed button height and the inward stroke are separate measurements. The thickness behind the cap and its socket clearance remain estimates.
* The scan supplies an initial box, orientation and average density. Surface motion supplies travel and the visible footprint. Hidden thickness, grip geometry, masses and losses are estimates. Add `mass_kg` per control to override the density estimate. `--tray` assumes a hollow tray with a pull behind each qualifying long slide. Simple push controls have a physical stroke and socket. A press alone does not establish a return spring, electrical function or downstream effect.
* `--tolerance-m` defaults to 0.001. Set it for your depth noise. A direct translation fit requires a stroke of at least four tolerances. For smaller movements, the `pooled_depth` estimator searches for coherent changes across neighboring pixels and frames, then measures the motion again on the original depth samples. It needs at least seven frames, a patch of 24 or more cells and intermediate positions. A missing detection can mean inadequate resolution. Two disconnected regions moving together throughout the clip supply no evidence of independent operation and are withheld.

```python
import robovision as rv

node = rv.Node.from_scan("build/scan")
# frames yields (RGB uint8 array or None, axial depth in metres) pairs.
result = rv.discover_parts(node, frames, intrinsics=K, world_from_camera=pose)
print(result.report["events"])
result.save("build/proposal", validate=True, preview=True, fps=25)
```

The [rendered control evaluation](examples/evaluate_parts.py) passes only a rigid box, calibrated frames and a selected face to the detector. Reference labels and joint coordinates are used for scoring afterwards. A match requires at least 50% footprint intersection over union, the correct mechanism type and direction, at least 90% temporal coverage, and RMS position error at most 10% of the demonstrated travel. The `transfer` split changes geometry, active controls, stroke lengths and viewpoint.

With the `render` and `physics` extras, reproduce a test using synthetic depth noise and 2% random pixel loss. The script sets the fitting tolerance to three standard deviations with a 0.25 mm minimum.

```bash
python examples/evaluate_parts.py --noise 0.001 --validate --output build/dev
python examples/evaluate_parts.py --split transfer --noise 0.001 --validate --output build/transfer
```

These local trials used two or three drawers, keyboard keys, microwave buttons, a hinged storage door and two stationary scenes. Counts are joint matches passing all criteria, including angle or position error. The denominator counts actuated joints, excluding the stationary scenes.

| Depth standard deviation | Random seed | Development | Transfer |
|---|---|---:|---:|
| Clean | Default | 8/8 | 10/10 |
| 0.25 mm | 1967 | 8/8 | 10/10 |
| 1 mm | Default | 8/8 | 10/10 |
| 1 mm | 2026 | 8/8 | 9/10 |
| 1.5 mm | 701 | 5/8 | 4/10 |

At 1 mm with the default seeds, all 18 proposed joints reached both stops in an unloaded RoboPhysics check. At 1.5 mm the small keys were unreliable. The default seeds are 452 and 509. Use `--seed` to override them. This small controlled test uses known camera poses, dimensions and fixed lighting. Real recordings add occlusions, sensor bias and registration errors.

To test rotary controls, add `--suite rotary` to each evaluation command and use fresh output paths. This suite presses a button, then turns a knob on each of five independently modeled appliances. Development uses a dimmer, a fan and a gas hob. Transfer uses a mixer and a bench supply from a different angle. Both splits include a stationary example. The ten actuated controls passed with 1 mm depth noise at the default seeds and at seed 705. All ten reached both stops at the default seeds. A knob's measured motion does not identify the appliance or establish which function it controls.

### Reproduce the control panel experiment

```bash
python examples/learn_panel.py build/panel
python examples/learn_panel.py build/noisy-panel --noise 0.001
python examples/panel_preview.py build/panel/discovery build/videos
```

A reference panel has two buttons, a knob and four lights. The estimator receives the RGB-D frames, calibration and a blank box with the assembly dimensions. Logged touch points check the results after motion discovery. The first 136 frames select the output rules. The next 136 check them. A separate 144-frame test includes overlapping presses and partial turns. A final RoboPhysics test applies forces only to a simulated Cartesian probe.

| Check | Clean | 1 mm depth noise and 2% pixel loss |
|---|---:|---:|
| Controls and responses recovered | 3 and 4 | 3 and 4 |
| Binary mismatches on new actions | 0/432 | 0/432 |
| Mean absolute error in normalized dial light brightness | 0.027 | 0.027 |
| Dial travel error | 0.027 rad | 0.029 rad |
| Probe stroke on the 7 mm button | 7.000 mm | 7.028 mm |
| Simulated switch current during contact and after release | 0.100 A, 0 A | 0.100 A, 0 A |

![Half-speed simulated contact test showing the press, spring return and current through the switched load](docs/panel-contact.webp)

*The orange tip moves under robot control. No direct joint effort is supplied to the switch. The replay shows 1.2 seconds of simulated contact at half speed.*

These are controlled synthetic results. Display brightness is nonlinear. On the new sequence, comparing the learned visible level directly to the mechanical dial fraction gives a larger mean absolute difference of 0.081. The model predicts what is visible. It cannot infer the electrical transfer function from the images.

The default experiment saves the discovery bundle including an animated GLB textured from the synthetic front view, the trial log and the evaluation. Add `--save-capture` to retain the frames and verify matching RoboAssets and scenario exports. That option uses about 202 MiB here. Reprocess the retained recording with `robovision discover build/panel/take --trials build/panel/trials.json --resolution 216 --signal --validate -o build/recheck`.

### Learn a visible response

Record the controls in different orders. Start at rest, include idle intervals and show at least two complete activations of each relevant control early and another later. Keep the indicator and some fixed housing visible. `discover` looks for color changes away from moving geometry and compensates for global color shifts. It tries four simple rules.

| Rule | Predicted change |
|---|---|
| `level` | The output follows a control with separate on and off thresholds. |
| `toggle` | Each new activation reverses the previous state. |
| `set_reset` | One control activates the output and a second resets it. |
| `proportional` | The visible level follows one normalized joint position with an optional display exponent fitted on earlier frames. |

The first 60% of the timeline selects a rule and a delay of zero to three frames. The rest can reject that rule. The score gives equal weight to active and inactive frames. Missing inputs, tied explanations, changing unrelated colors or poor later predictions can prevent a match. A successful fit adds a visible `read` site to the GGG. The model starts with the observed initial color. `discovery.json` records the rule, levels, split and error. `parts.json` retains the measurements for checking the fit again on import.

A prediction from video alone is labeled `observation`. To compare against deliberate interventions, pass `--trials trials.json` or `trials=` in Python. Provide a `check_start` frame number and a chronological `trials` array. Each entry has `start` (inclusive), `stop` (exclusive) and `target_m`. Use a point in the two face coordinates such as `[0.02, 0.04]` for one actuation and `null` for an idle trial. Cover every stroke. Include an idle trial on each side of the split. Each action must start and end at rest with other observed controls still. The detector checks these conditions before labeling the evidence `logged_trials`. An unexplained change during an idle interval vetoes the output. These checks cannot rule out a hidden controller or identify an internal circuit, temperature, force or motor speed.

#### Export a spring-loaded electrical switch

For a verified momentary button, opt in to the standard RoboAssets switch circuit. This requires action logs and exactly one push driving a `level` response with matching on and off thresholds (65% and 25% of the stroke). The joint is named `control` in the saved model. A toggle, dial or ambiguous recording will fail this request.

```bash
robovision discover build/take --select console --trials trials.json --signal --validate -o build/switch
```

The return spring and circuit are simulation presets. The video supplies evidence for the motion and visible response. It provides no electrical rating or spring constant. `--validate` presses the control, releases the force and checks both the return stroke and switched current. These physical properties travel in the standalone `model.ggg` through the native `signal` behavior.

```python
from pathlib import Path
import roboassets as ra

fixture = ra.ggg.loads(Path("build/switch/model.ggg").read_bytes())
world = ra.make_world([ra.Place("panel", fixture)])
force = world.key("panel.control", "effort")
current = world.key("panel.load", "current")
print(world.step({force: 18}, steps=100)[current])
print(world.step({force: 0}, steps=100)[current])
```

#### Drive a learned response

Load the discovery directory to replay its checked rules with new joint inputs. Use `Device(result.node)` for a direct Python discovery or `Device(node)` for a fixture in an exported scene. The GGG on its own stores the geometry and initial indicator colors. Keep the bundle or the scene evidence for the learned responses.

```python
import roboassets as ra
import robovision as rv

device = rv.Device.load("build/controls", source_fps=25)
print(device.inputs, device.evidence)
world = ra.make_world([device.place])
joint = device.inputs[0]
effort = world.key(f"{device.node.name}.{joint}", "effort")
state = device.advance(world, {effort: 1.0}, steps=30)
print(device.levels, device.colors)
```

Use an effort appropriate to the fixture, in N for slides or N·m for rotary joints. `advance` samples every simulation tick. Pass the original capture frequency to convert observed frame delays to simulation time. Without a frequency, one simulation tick counts as one observed frame. For multiple devices in one world, call `device.observe(world, state)` for each device after every `world.step`. Use `device.sample(positions)` for direct motion replay, with local positions in metres or radians. `reset()` clears state between runs.

If the bundle includes an opt-in surface texture, `Device.load` verifies the GLB checksum and uses that texture for the live display. You can also texture a fixture without any responses. Call `skin = rv.PartSkin.load("build/controls")`, attach it with `display = skin.attach(visuals, node)` and call `display.update(positions)` after updating the joint poses. The node must have the same GGG checksum.

For rendering, create `visuals = ra.Visuals([device.place])` and `display = device.attach(visuals)` once. After stepping the world, call `visuals.update(world, state)` and `display.update()` before rendering `visuals.scene`. Proportional indicators use 17 colors in the live view to keep GPU geometry fixed. `device.snapshot()` returns a RoboAssets model with the current RGB values.

### Discover a moving panel from video

![A red probe hooks the recovered pull, opens the teal drawer with a loose block inside, then pushes the front closed](docs/discovered-tray.webp)

The red sphere is a simulated contact probe. In this run, only the Cartesian carriage receives commands. Its 5 mm radius tip enters the gap behind the pull and opens the tray, then withdraws and pushes the tray closed. The [test](examples/parts_contact.py) checks that the drawer receives **zero commanded force** during the maneuver. The inset looks up at the pull.

The [example](examples/functional_parts.py) starts from a local copy of [ArtModeling cabinet 17](https://artmodeling-iclr.github.io/artmodeling-iclr/). Run it with the `camera`, `mesh` and `physics` extras. Add `render` for the optional replay.

```bash
python examples/functional_parts.py build/drawer/cabinet17.mp4 build/discovered --infer-panel
python examples/parts_contact.py build/discovered/library --probe
python examples/parts_contact.py build/discovered/library --probe --preview build/discovered/test.webp
```

| Stage | What happened in this example |
| --- | --- |
| Supplied | A fixed camera, approximate motion-plane calibration, manually identified cabinet faces, a box envelope, a 6 kg whole-object mass and the assumption that the sliding front belongs to a tray |
| Tracked | Nine features moving together against 856 stationary tracks. No handle rectangle was supplied. |
| Estimated | An upper sliding panel, 25.6 cm of travel and 4.1 mm RMS path residual. Only three positions were distinct at the chosen 18 mm tolerance. |
| Constructed | Ten moving collision boxes, including a hollow tray and a pull at the tracked patch. The lower part of the cabinet stays fixed. |
| Simulated | 1,510 steps, 25.6 cm peak opening, return to the closed stop and 2.7 mm maximum displacement of the loose 40 g block relative to the tray |

**Replay the real RGB recording as an interactive discovery.** Reuse the `scan` and `stroke.json` written by the example. This second route produces the same `parts/2` format as the multiple-control workflow and preserves the decoder timestamps. Use `--appearance` in place of `--preview` to include pixels from the closed front. Those pixels can include occluders.

```bash
robovision discover build/discovered/scan --capture build/discovered/stroke.json \
  --tray --validate --preview -o runs/upper-drawer
robovision asset build/discovered/scan --parts runs/upper-drawer/parts.json -o build/upper-library
python examples/parts_contact.py build/upper-library --probe
make run
```

Open [Controls](http://127.0.0.1:3020/?view=controls). In the 120 decoded frames, the slide passed from below 15% of observed travel to above 85% between frames 59 and 70. Constraining the slide to the housing normal gave 256.0 mm of travel and 4.0 mm RMS path residual. The fitted rectangle overlapped the rectified optical flow mask at **0.638 IoU**. That score measures agreement with the motion estimate. There is no manually labeled ground truth in this test. Rebuilding from the plan gave identical GGG bytes. The probe test reached full extension with zero commanded slide force and 0.63 mm maximum block drift. The simulated housing ends at the inferred drawer front. This changes the starting distance of the probe compared with the earlier box cuts.

For a tray with a contrasting pull, the RGB pipeline estimates its finish near the tracked grip and stores `grip_rgb` separately. `--appearance` keeps only supported pixels of the dominant moving finish on the drawer front and fades uncertain edges to the panel color. In this example, `opening.texture_fraction` was 0.45. This avoids copying the handle onto the front twice. Unseen surfaces use solid finishes. Occluders with similar colors can still appear in the texture.

In Python, `rv.panel_from_stroke(node, stroke, face_pixels=corners, tolerance_m=0.018, tray=True)` takes an existing `rv.Stroke` in the scan frame. For an opening door, leave out `tray` and pass `hollow=True` only when an empty cavity is appropriate. This path requires one opening from rest. It uses a scan-aligned slide or hinge, an optional tracked `grip_m` for trays and a rectangular front. It cannot infer indicator logic from one opening.

The observed travel may be shorter than the mechanical limit. Panel thickness, rail clearance, tray depth, horizontal pull shape and mass distribution are simulation assumptions. The assumed pull can differ from the real handle. A scripted sphere reaching behind it demonstrates contact in the generated asset. It gives no guarantee that a particular robot hand will fit.

**Run on your own scan.** Start closed and record one opening with a textured control and a stationary background. Use an existing `scan.json` directory or select a rigid track in a recording with `--select`. Supply a video manifest in scan-local coordinates. Omit `roi_xywh` for automatic control discovery.

* With calibrated RGB-D, supply `video`, a `depth` array of paths to aligned axial depth maps in metres, a 3×3 `intrinsics` matrix and a 4×4 `world_from_camera` pose in the scan frame. The pipeline projects the opening face and filters motion with the first depth frame.
* With RGB, use a [motion-plane calibration](examples/drawer.json) for the tracked point and add `face_pixels` for the **whole visible housing face** in the closed frame. For a front facing −Y, list the top left, top right, bottom right and bottom left pixel pairs. For other orientations, take the two remaining axes in XYZ order as horizontal and vertical. Start at minimum horizontal and maximum vertical, then move toward increasing horizontal. Use pixels after cropping. The movement plane and the housing face can be different planes.

```bash
robovision parts build/scan --stroke opening.json --infer-panel --tray -o build/panel.json
robovision asset build/scan --parts build/panel.json -o build/interactive
```

Omit `--tray` for a simple sliding or hinged panel. Use `--mass-kg` for a known moving mass. Otherwise a free scan contributes its average density multiplied by the inferred moving volume. Inspect `mass_source` and `motion` in the command output before exporting. The `inference.mask_iou` field compares the motion mask with its fitted rectangle on the rectified face. It does not measure accuracy against ground truth.

This mode fits one approximately axis-aligned rectangular front per opening clip. It can reject a cropped face, an inconsistent pivot or control, a sparse motion mask or a blocked sweep. Moving hands, shadows and weak texture can still bias a fit. Check the proposed `bounds_m` and `voids_m` in the saved plan. For irregular parts or a different mechanism, use a reviewed cut or a reference below.

### Compare with manually specified cuts

![Simulated teal drawer carrying a free orange block as the slide opens and closes](docs/parts-contact.webp)

The [drawer example](examples/functional_parts.py) uses the first frame of [ArtModeling cabinet 17](https://artmodeling-iclr.github.io/artmodeling-iclr/) and two manually marked faces to construct a rectangular proxy. It follows seven handle features in the video and fits **25.6 cm of slide travel** with **4.2 mm RMS** residual. Only three poses are distinct at the 18 mm tolerance. Scale, the part boundary, pull shape, cavity, gaps and 650 g moving mass are assumptions. The lower drawer stays fixed. The preview colors the moving boxes teal for visibility.

The [load check](examples/parts_contact.py) reads the asset back from the catalog, puts a free 40 g block in the tray and drives only the slide with force feedback. In 940 simulation steps the drawer opened 25.64 cm and closed within 0.01 mm of rest. The block stayed within 1 mm of its initial position relative to the tray. This checks contact under a gentle motion profile. It gives no estimate of real drawer friction, payload capacity or robot grasp reliability.

To reproduce with an existing local copy of `cabinet17.mp4`, install the `camera`, `mesh` and `physics` extras. The optional preview also uses `render`.

```bash
python examples/functional_parts.py build/drawer/cabinet17.mp4 build/working
python examples/parts_contact.py build/working/library
python examples/parts_contact.py build/working/library --preview build/working/check.webp
```

### Cut moving links from your own scan

Use a rigid box or a scan built from box proxies. Measure all coordinates in the original object's local Z-up frame, in metres. A saved scan has its origin at the center of the bottom bounds. In a recording, subtract the object's translation and undo its yaw to turn world points into local points.

1. Film one opening with a fixed camera. For `--stroke` use the [calibrated video format](examples/drawer.json) with the plane landmarks in the object's frame. Alternatively supply aligned axial `depth` arrays, `intrinsics` and `world_from_camera` expressed in that same frame. The optional `roi_xywh` selects a textured point. Omit it to search for a moving patch. A chord alone cannot locate the part on the scan. The `template` field from a standalone mechanism example is ignored here.
2. Choose a moving region using its lower and upper XYZ corners. Specify the mass of that link. Repeat `--void-m` to remove empty boxes before splitting, for example to hollow a tray. Leave clearance where slides run past the housing.
3. Review the resulting `parts.json`. Use the same plan to export an asset and generate task goals in a recorded scene.

```bash
# Example coordinates for a 40 cm wide fixture with its front facing -Y
robovision parts build/take --select case --stroke opening.json --link upper \
  --bounds-m -0.20 -0.075 0.20 0.20 0.045 0.40 --mass-kg 0.60 \
  -o build/parts.json
robovision asset build/take --parts build/parts.json --select case -o build/case.ggg
robovision scenario build/take --parts build/parts.json --steps 100 -o build/room
```

For a standalone scan, replace `build/take` with the scan folder and omit `--select`. The default name is `object`. A scenario needs a spatially anchored recording. You can also use `rv.functionalize(scene, plan)` from Python.

The `robovision/parts/1` plan maps `objects` by name. Each entry pins the source GGG with `asset_sha256`. Add more independent moving regions under `joints` using unique names. Each manually specified link requires `bounds_m`, `mass_kg` and `trace_m`, an ordered list of at least five XYZ samples from rest. A measured trace can be supplied directly without video. The default `tolerance_m` for a handwritten trace is 0.001. The video tracker defaults to 0.003. Each region becomes one link with its own handle, joint and colliders. Mass is distributed by box volume. The remaining base is anchored. The fitter samples 64 positions per stroke against other links at rest and rejects intersections. Scenario export samples the path to each new joint goal (80% of travel) against the ground and neighboring objects at rest. A `blocked_joint` issue names the obstacle and first blocked sample. The joint stays in the asset and its goal is omitted. Box approximations can overestimate collisions around curved parts. Thin obstacles between samples, controller interlocks and simultaneous motions still require separate checks.

### Attach a reviewed appliance

If the object matches a known design, explicitly select a jointed [RoboAssets](https://github.com/RoboGoGoGo/RoboAssets) reference. Check the facing direction and change `--quarter-turns` to 0, 1, 2 or 3 around local Z. The fit aligns the bottom center, scales uniformly by the median dimension ratio and rejects scale outside 0.8–1.2 or more than 15% mismatch on any dimension. These gates cannot verify identity.

```bash
robovision parts build/scan --reference microwave --quarter-turns 0 -o build/controls.json
robovision asset build/scan --parts build/controls.json -o build/appliance.ggg
```

```python
from pathlib import Path
import roboassets as ra

device = ra.Device(ra.ggg.loads(Path("build/appliance.ggg").read_bytes()))
device.press("1")
assert device.press("GO")["load.current"] > 0
assert device.step({"door": 4}, steps=100)["load.current"] == 0
```

`ra.Device` runs its own instrumented world for supported controllers. Use `Scenario.world()` for the scene physics. A scene goal checks joint position and does not run a keypad program. To check a reference against measured motion, add `--stroke opening.json --link door`. The aligned start, joint type, direction and path must agree. A functional controller requires a full stroke. Untested joints appear under `unobserved_joints`.

Both paths leave the input intact. The new asset uses moving box visuals or the reference geometry. The original single rigid GLB cannot follow independent joints. Catalog and scene entries retain its digest when present and store control sites, motion checks and assumptions under `evidence.functional`. A bare GGG carries the simulation model alone. Use a single source and omit `--graph` to avoid reusing annotations for the previous geometry.

## Turn a control video into a working asset

Film **one opening stroke** from a fixed camera. Start closed, keep a textured handle in view and stop before closing. Use a measured distance for a quick storage fit or supply a calibration and compatible template for more control. Install the `camera` extra for tracking and `physics` for the optional stop test.

### Fit storage from a video and one distance

Measure the straight-line distance in metres between the control's first and last positions. For a hinge this is the chord between the endpoints. Choose a view roughly perpendicular to the plane of motion. A single video cannot establish absolute scale.

```bash
python -m pip install '.[camera,physics]'
robovision mechanism opening.mp4 --chord-m 0.25 --record --validate -o build/opening
robovision graph build/opening -o build/opening-graph
robovision asset build/opening -o build/fixture.ggg
robovision scenario build/opening --graph build/opening-graph -o build/fixture-scene
```

The first pass finds a cluster of features that move together against a stationary background. The second follows that patch and fits a line or circular arc. RoboVision selects a single drawer or hinged storage template, fits the drawer depth from the preset's travel ratio or door width from the fitted radius, samples colors and exports an interactive GGG. `motion.json` records the detected rectangle, evidence counts, projection and assumed dimensions. The resulting pose uses the template's coordinates. The camera's world pose, cabinet layout, hidden geometry, mass and friction remain assumptions. This mode is intended for storage fixtures with one dominant opening. A moving hand, strong perspective or short arc can mislead it.

For a side-by-side stereo file, `--crop-xywh 0 0 1280 720` selects the top-left 1280 × 720 view. With the drawer clip below and **0.25 m supplied as an assumption**, this path produced a working single drawer and found opening frames 59–70. The real cabinet has two drawers. Use the calibrated path to preserve the drawer count and select the upper joint.

### Fit a calibrated fixture

Try [ArtModeling's cabinet 17](https://artmodeling-iclr.github.io/artmodeling-iclr/) with the [example calibration](examples/drawer.json). The source video stays local. Only the left camera view enters tracking.

```bash
mkdir -p build/drawer
cp examples/drawer.json build/drawer/
curl -fL https://artmodeling-iclr.github.io/artmodeling-iclr/assets/experiments/cabinet17.mp4 -o build/drawer/cabinet17.mp4
robovision mechanism build/drawer/drawer.json -o build/drawer/result --validate
```

With the assumed 36 × 38 × 46 cm cabinet and approximate affine projection, the handle moves **25.6 cm** along a slide. The path has 4.2 mm RMS fit error at an 18 mm tolerance. There are only three distinct poses at this tolerance. The error measures agreement with the fitted path. The video does not establish absolute accuracy or the drawer's mechanical limit.

* `moving.png` marks the connected region moving with the handle in frame zero. It can miss textureless panels or include nearby moving pixels.
* `motion.json` records pixels, filtered metric points, joint coordinates, fit errors, template alignment, control sites, sampled colors and simulation results. `alignment.origin_m` places the exported asset in the calibration frame.
* `mechanism.ggg` carries the hollow tray, physical pull, fitted travel and grasp, pull and push sites. The command reloads the file before driving both stops under direct joint effort with `--validate`. This check runs unloaded.

### Pick a block and close the drawer

Run this after the `mechanism` example. No GPU is needed for the contact test.

```bash
python examples/drawer_task.py build/drawer/result
```

The [example](examples/drawer_task.py) loads the saved GGG and commands five prismatic robot joints. It applies zero fixture drive effort and never attaches the payload. A successful run opens at least 98% of the fitted travel, lifts the block center 2 cm above the cabinet, places it within 25 mm of the target and closes to within 1 mm. The command exits with a failure status if any check fails.

| Block mass | Initial lateral offset | Placement error | Result |
| ---: | ---: | ---: | --- |
| 20 g | −60 mm | 4.6 mm | Passed |
| 35 g | 0 mm | 6.0 mm | Passed |
| 70 g | +60 mm | 6.5 mm | Passed |
| 120 g | 0 mm | 5.1 mm | Passed |

These are four deterministic simulations on the same fitted drawer, with a 40 mm cube and high-friction pads. The controller uses scripted waypoints, known fixture geometry and simulated block position. Only the fingertip spheres participate in robot contact. The video shows the 35 g run, which took 3,120 physics steps at 3 ms per step. The drawer opened 256 mm. The block center reached 543 mm above the floor.

To render the same poses, install the `render` extra and use a new frames directory. FFmpeg is only needed to encode a movie.

```bash
python examples/drawer_task.py build/drawer/result --frames build/drawer/frames
ffmpeg -framerate 100/3 -i build/drawer/frames/%04d.png -c:v libx264 -pix_fmt yuv420p drawer.mp4
```

### Configure another recording

Coordinates are relative to the optional `crop_xywh`. Omit `roi_xywh` for automatic discovery or supply a control rectangle in pixels. In the example above the automatic pass found nine coherent features, estimated 256.05 mm of travel and drove both simulated stops. The hand-selected rectangle gave 256.43 mm with the same approximate calibration. The difference measures agreement between fits. Paths resolve relative to the manifest. Use one calibration method.

- **RGB**. Pair `plane.pixels` with `plane.xyz_m` on the control's plane of motion. Three noncollinear pairs give an affine approximation. Four or more give a homography. Use the asset's axis directions in the calibration frame.
- **RGB-D**. Replace `plane` with `depth`, a list of aligned 2D NumPy `.npy` depth files in metres, one per frame. Supply a 3 × 3 `intrinsics` matrix and a rigid 4 × 4 `world_from_camera` pose. Depth is along camera Z. The tracker samples a 5 × 5 patch at the tracked control.

The tracker checks forward and backward corner motion and tests background stability where enough features exist. Slides require three distinct poses and hinges require five. A short arc can look straight. Inspect the path and choose `tolerance_m` for the recording noise. The motion mask and observed median RGB guide appearance. Storage geometry, hidden surfaces, roughness and friction come from the template.

`template.storage` accepts RoboAssets case dimensions in metres. Omit `drawers` for a single drawer or hinged door selected by motion. For multiple drawers set `joint` explicitly, counting from `drawer_0` at the bottom. For an existing catalog control use e.g. `"template": {"reference": "cooling_fan", "joint": "control"}`. The full switch stroke must agree within 1% and needs submillimetre calibration. RoboVision preserves the existing switch behavior. Incompatible directions, lever paths and travel fail export.

### Calibrate effort separately

Video supplies motion. To identify passive drag add `calibration` with a nonempty measurement `reference`, an effort `max_rmse` and `rows`. Each row has a unique `trial` string, `split` of `fit` or `check`, signed nonzero `velocity` and gravity-compensated `effort`. Use m/s and N for slides or rad/s and N·m for hinges. Supply at least two distinct steady speed magnitudes plus a held-out trial.

Include `acceleration` in every row for a dynamic fit. Vary acceleration and speed independently over at least three fit trials. The solver fits nonnegative inertia, viscous drag and dry resistance and scales link masses in template proportions. Held-out error above the supplied limit blocks export. Without trials the file keeps template dynamics. See [tests with synthetic effort data](tests/test_mechanism.py).

## Recover a slide or hinge from observed motion

```bash
python -m pip install '.[mesh,physics]'
robovision articulate examples/images/fixture/stroke.json -o fixture
python examples/fixture.py build/hinge-demo
```

The first command takes two scan manifests, `fixed` and `moving`, plus `trace_m`, a sequence of XYZ positions in metres. Both scans show the starting pose in the same Z-up volume. Supply at least five ordered samples of one point on the moving part, from closed toward open. See the [included stroke](examples/images/fixture/stroke.json). The second command regenerates the example, reloads `mechanism.ggg` and drives the hinge to 1.35 radians and back to zero in RoboPhysics.

For **registered RGB-D frames** that already have marker masks, use `points = rv.marker_path(views)`. Each `rv.View.capture(rgb, projection, mask=marker_mask, depth=depth_m)` must identify the same small physical feature. Pass `rv.fit_joint(points)` to `rv.articulate(fixed_scan, moving_scan, motion)` as the motion argument. A changing silhouette centroid is unreliable as a feature track.

The fitter first tries a straight path. It then fits a circle in a best-fit plane if the line residual exceeds `tolerance_m` (default 0.001). It rejects short, reversing or inconsistent strokes. Small arcs can resemble slides. The generated fixture uses the scan envelopes for contact and the box approximations for visuals. `motion.json` includes the fit residual, axis, handle point, pivot for a hinge, and observed range. A short slide of at most 12 mm proposes a press action. Longer slides and hinges propose grasp and pull. Review these suggestions, clearances, damping, resistance and travel before using them. The measured range can be smaller than the actual limit.

This works on a single joint with known part masks and a supplied track. It does not track arbitrary video, determine internal wiring or infer powered behavior. For working electronics use a validated template.

</details>

<details>
<summary>Public data, benchmark results and local reproduction</summary>

## Public video data

### Start with Hugging Face

[The Hugging Face sampler](examples/huggingface_data.py) uses the Python standard library. From a checkout, list the available objects, try two with robot data, or fetch the complete preview set.

```bash
python examples/huggingface_data.py build/hub --list
python examples/huggingface_data.py build/hub --category chair flashlight --droid
python examples/huggingface_data.py build/hub --uco3d 52 --droid --max-gib 6
```

| Dataset | What the command retrieves | Intended use |
| --- | --- | --- |
| [Meta uCO3D](https://huggingface.co/datasets/facebook/uco3d) | Up to 52 object videos from the examples archive, each with masks and a segmented point cloud, plus shared camera metadata | Compare reconstructed surfaces and silhouettes across views. Scale is arbitrary. |
| [LeRobot DROID 100](https://huggingface.co/datasets/lerobot/droid_100) | All 100 episodes in the subset with synchronized state, action, task metadata, two external cameras and a wrist camera | Test video and command alignment before training |

The complete command verified 165 files totaling 4.66 GB. These are small subsets of the full collections. For larger runs see the [uCO3D download guide](https://github.com/facebookresearch/uco3d) and [DROID raw shards](https://huggingface.co/datasets/lerobot-raw/droid_raw). Review the source terms before using or sharing data.

The sampler pins both revisions, reads ZIP members over HTTP ranges and checks their CRCs. It checks DROID files against Hugging Face Git or LFS hashes. Reruns verify local SHA-256 receipts and reuse valid files. The default 2 GiB budget covers new transfers, including the ZIP directory and member headers, excluding the Hub listing. Pass `--max-gib` to change it. A larger `--uco3d` count with the same `--seed` extends the selection.

### Sample the original releases

[Objectron](https://github.com/google-research-datasets/Objectron) provides individual object sweeps, camera poses and 3D boxes. [ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes) provides indoor scans with synchronized RGB-D and object annotations. [DROID](https://droid-dataset.github.io/droid/the-droid-dataset) adds robot commands and multiple camera views. Choose the data for the measurement you want to make.

[The sampler](examples/public_data.py) indexes public releases without credentials. With no counts it downloads only the small indexes. Run from a checkout.

```bash
python examples/public_data.py build/public
python -m pip install crc32c
python examples/public_data.py build/public --objects 1 --rooms 1 --demonstrations 2 --max-gib 2
```

| Source | Indexed release | What a count selects |
| --- | --- | --- |
| Objectron | 11,671 training and 2,912 test videos | Clips **per category**, each with an annotation file. Use `--category cup shoe` to restrict the nine categories. |
| ARKitScenes 3D object detection | 4,498 training and 549 validation scans | One ZIP per room capture |
| DROID RLDS 1.0.0 | 2,048 training shards | The first episode in each selected shard, fetched by HTTP byte range and verified by two CRC32C checks |

Objectron and ARKitScenes default to test and validation respectively. Use `--train` for development. DROID here samples the training release. A shard sample can be biased. `--seed 42` controls a stable hash ordering. Increasing a count with the same seed extends each sample. Use `--plan-only` to check the number of files before fetching them. The budget covers new payloads per invocation, excluding metadata. A rerun verifies SHA-256 receipts and reuses completed files.

An acquisition check with `--objects 12 --rooms 2 --demonstrations 10 --max-gib 6` verified 228 files (2.49 GB), including 108 video clips with 29,038 frames reported by the decoder. These are download counts. No model scores are implied.

Keep source data and derived textures under the applicable terms. See the [Objectron C-UDA](https://github.com/google-research-datasets/Objectron/blob/master/LICENSE), [ARKitScenes terms](https://github.com/apple-aiml-research/ARKitScenes/blob/main/LICENSE) and [DROID release license](https://storage.googleapis.com/gresearch/robotics/droid/1.0.0/CC-BY-4.0). The sampler keeps the downloads local and separate from published asset libraries.

## Real-image checks

### Can it name and outline the object?

The [COCO evaluation](https://cocodataset.org/#detection-eval) uses **all 5,000 validation images from 2017**, including images with no relevant objects. We measured 22 [shared categories](src/robovision/grounded.py), from bottles and tools to electronics and appliances. A correct result needs the right class and a mask covering the object with at least 0.50 IoU. Precision is the fraction of predictions that were correct. Recall is the fraction of 8,860 target instances found.

| Detector | Correct | False positives | Precision | Recall | Mask AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mask R-CNN | 3,901 | 3,294 | 54.2% | 44.0% | 26.8 |
| Grounding DINO + SlimSAM | 4,607 | 6,667 | 40.9% | 52.0% | 26.0 |
| Hybrid | 5,247 | 8,516 | 38.1% | 59.2% | 30.7 |
| Consensus | 3,085 | 1,139 | 73.0% | 34.8% | 24.0 |
| Consensus at 0.50 | 2,339 | 523 | 81.7% | 26.4% | — |

For a shorter review queue, use `--backend consensus`. It requires the same label from both detectors and pairs masks one to one at IoU ≥ 0.50. The returned mask comes from SlimSAM. Its ranking score multiplies mask agreement by the geometric mean of the detector scores. `--threshold` sets a final cutoff on that score. It is not a calibrated probability. Shared labels are required. To find objects outside Mask R-CNN's vocabulary, use `grounded` or `hybrid`.

```bash
robovision segment bench.jpg --backend consensus --threshold .5 -o build/review-masks
python -m pip install '.[vision]' pycocotools
python examples/coco_detection.py build/real build/coco-masks --device cuda
```

[Per-class results and cutoffs](docs/coco-detection.json) · [Evaluation code](examples/coco_detection.py). Mask AP uses the COCO API over IoU 0.50–0.95 with our application thresholds and the 22-category vocabulary. Those thresholds discard low scores before evaluation. This is a development comparison, including a consensus rule added after seeing the detector results. Default hybrid uses a broader household prompt. To repeat these numbers use the script with the COCO archives linked below. The script caches per-image predictions. Choose an empty folder after changing models or categories.

### Measure detection separately from reconstruction

The following development checks count **all** first-frame objects with at least 50% visibility. They use one-to-one mask matches at intersection over union (IoU) ≥ 0.50, regardless of the predicted label. The hybrid detector uses its standard vocabulary. The [HOPE](https://huggingface.co/datasets/bop-benchmark/hope) images show toy groceries. [YCB-Video](https://huggingface.co/datasets/bop-benchmark/ycbv) includes household objects and tools on tables.

| Dataset | Photos | Eligible objects | Default matched / masks proposed | With `--threshold 0.20` matched / masks proposed |
| --- | ---: | ---: | ---: | ---: |
| HOPE validation, resized to 960 × 540 | 10 | 174 | 109 / 137 | 156 / 210 |
| YCB-V BOP19 test, 640 × 480 | 12 | 52 | 51 / 108 | 51 / 163 |

Extra masks can include partially visible objects and unannotated background items. Lower thresholds can also introduce duplicates. The default is 0.30 for Grounding DINO with a 0.65 floor for Mask R-CNN. The lower threshold was tried after inspecting these images.

The default 3D scene path initially rejected five RGB images and four depth images in HOPE because no dominant plane was visible. With `--allow-unanchored --as-captured --steps 0` all ten images exported. At the lower detection threshold, 155 of 174 targets matched a depth-based asset and 135 were within 20% of the reference diameter. RGB alone produced 156 matches with only 16 within 20% using the small indoor depth model. These are individual asset checks. Multiple supports, occlusion and misleading scale remain important limitations.

To reproduce, put the original BOP zip files (`hope_val_realsense.zip` and `hope_models.zip` or the YCB-V pair below) in `build/real`. Use the `vision,camera,mesh,physics,render` extras for the complete check. Use separate output folders for each run.

```bash
python examples/real_perception.py build/real/ycbv_test_bop19.zip build/masks --device cuda
python examples/real_detection.py build/real/ycbv_test_bop19.zip build/masks
python examples/real_capture.py build/real/ycbv_test_bop19.zip build/takes --perception build/masks --device cuda
python examples/real_score.py build/real build/takes build/results
```

The [capture script](examples/real_capture.py) receives images and optional calibration. It exports each model and retains failures. The [scorer](examples/real_score.py) reloads the GGG and any attached GLB through RoboAssets. It checks their bytes, matches the first-frame masks and scores sampled surfaces against the reference models. Video uses ordered MJPEG frames, reserving indices 2, 7, 12 and so on for evaluation. For each eligible object the scorer picks the reserved view closest to 30° away, requiring at least 15° of change and half visibility. It renders the exported asset alone from that camera and compares it to the full reference silhouette. HOPE uses one input photo per scene. `scores.json` contains per-object results and aggregate counts including failures.

### What the 3D exports get right

These runs fit every object from the image with `--scan-all`. They use the default threshold on YCB-V and 0.20 on HOPE. All four rows share the same detections per dataset. Reconstructed masks matched 51 of 52 YCB-V targets and 156 of 174 HOPE targets (155 with sensor depth). These counts include a match even when the class name was wrong. All rows keep original placements without scene refinement or simulation.

| Input | YCB-V within 20% diameter | YCB-V center error | YCB-V unseen IoU ≥ 0.50 | HOPE within 20% diameter | HOPE center error |
| --- | ---: | ---: | ---: | ---: | ---: |
| DA3 from RGB | 38 / 52 | 333 mm | 1 / 52 | 101 / 174 | 214 mm |
| DA3 with camera intrinsics | 26 / 52 | 69 mm | 12 / 52 | 119 / 174 | 61 mm |
| DA3 with intrinsics and one center-pixel range | 29 / 52 | 31 mm | 39 / 52 | 127 / 174 | 22 mm |
| Registered depth and intrinsics | 45 / 52 | 17 mm | 45 / 52 | 133 / 174 | 10 mm |

Center error is the median distance from the exported mesh bounding-box center to the reference model origin among matches. Diameter is the longest 3D span. Absolute counts include missed targets. Correct apparent size can hide a large position error. A single range is useful when registered depth is unavailable. These results cover cluttered tabletop and toy grocery photos. They do not certify precise fits, physical materials or interaction behavior.

```bash
# Reuse the default YCB-V masks above. Set --threshold 0.20 in real_perception.py for HOPE.
python examples/real_capture.py build/real/ycbv_test_bop19.zip build/models-check \
  --perception build/masks --device cuda --depth-model da3 --scan-all \
  --allow-unanchored --as-captured --steps 0 --mode rgb rgb-k rgb-k-anchor depth
python examples/real_score.py build/real build/models-check build/geometry
```

### Rebuild the visual comparison

The [gallery generator](examples/real_gallery.py) reads both sets of exports above. It re-renders each observation through RoboAssets and checks that the unseen silhouette score agrees before writing a centered preview, a full-frame projection comparison and a self-contained HTML report.

```bash
python examples/real_gallery.py build/real/ycbv_test_bop19.zip build/review-images \
  --run build/models-check build/geometry rgb "RGB photo" \
  --run build/models-check build/geometry rgb-k-anchor "RGB + one range" \
  --run build/models-check build/geometry depth "RGB-D photo" \
  --run build/takes build/results video-depth "RGB-D video"
```

The original photo comparison and the baseline capture script use `--tracking flow`. To evaluate the current depth tracker, add `--tracking auto` and use a new output directory. The video receives aligned sensor depth, camera intrinsics and initial up. It selects up to 12 moving-camera views, requires at least five observations per track, and seats objects on estimated supports. In this run, 9 of 12 layouts passed the geometric checks and a 100-step physics probe. Reference object poses and masks are used only in evaluation. Scores can change with keyframe choice and segmentation. The 52-object denominator uses visible targets in the **first** frame, including those whose tracks later fragmented.

### What changes with video?

[Download the offline video comparisons for all 52 targets](https://raw.githubusercontent.com/RoboGoGoGo/RoboVision/main/docs/video-review.zip) · [Per-target scores and physics findings](docs/ycbv-video.json)

![Four real objects reconstructed from RGB video, with one axial depth, with camera calibration, and with RGB-D](docs/video-objects.webp)

Each row below uses the same 12 YCB-V sequences, held-out views and mask matching rules as the photo comparison. All video modes use `--tracking auto` with up to 12 selected frames per scene and at least five observations per track. All 48 reconstructed scenes were checked for intersections, support and stability over 100 RoboPhysics steps (0.5 s).

| Video input | Matched / 52 | Diameter within 20% | Unseen IoU ≥ 0.50 | Center error | Diameter error | Surface F1 at 10 mm | Stable scenes / 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB, estimated intrinsics and scale | 44 | 30 | 9 | 95 mm | 13.1% | 0.074 | 9 |
| RGB + one center-pixel axial depth | 44 | 36 | 34 | 24 mm | 5.4% | 0.500 | 9 |
| RGB + calibrated intrinsics + one axial depth | 45 | 37 | 35 | 23 mm | 6.0% | 0.566 | 10 |
| RGB-D, calibrated intrinsics and initial up | 48 | 41 | 40 | 15 mm | 5.6% | 0.760 | 12 |

All counts include missed targets. Errors and F1 are medians over matched objects. F1 compares the two 3D surfaces in their original camera coordinates. The RGB methods use COLMAP with DA3 predictions. The depth camera method uses aligned sensor depth with native registration. The measurement in rows two and three comes from a single depth pixel chosen in advance, without a reference pose or object identity. Registration and segmentation can vary between runs.

The RGB-D video exports included 63 objects. Some were visible only later, unannotated or incorrect. Healthy dynamics do not establish complete coverage. For example, the marker can have the right length and still miss its position, and a partial drill can balance on a flat surface. We used these scenes to develop the filters and reran affected reconstructions from the saved detections, depths and camera poses. These are development results. Test a new environment separately.

```bash
python -m pip install '.[photogrammetry,metric,vision,mesh,render,physics]'
python examples/real_capture.py build/real/ycbv_test_bop19.zip build/video-takes \
  --mode video-colmap video-anchor video-k-anchor video-depth \
  --depth-model da3 --tracking auto --steps 100 --device cuda
python examples/real_score.py build/real build/video-takes build/video-results
python examples/real_gallery.py build/real/ycbv_test_bop19.zip build/video-gallery \
  --run build/video-takes build/video-results video-colmap "RGB video" \
  --run build/video-takes build/video-results video-anchor "RGB + one range" \
  --run build/video-takes build/video-results video-k-anchor "Calibrated + range" \
  --run build/video-takes build/video-results video-depth "RGB-D video" \
  --methods "The first three runs use COLMAP and DA3. The last uses calibrated sensor depth and an initial up direction."
```

### Earlier sampled checks

The [benchmark script](examples/evaluate_real.py) reads public archives locally without extracting or distributing photos. Results use sampled targets, not official leaderboard metrics.

| Task | Inputs | Observation |
| --- | --- | --- |
| Instance segmentation | 168 distinct COCO validation photos, 14 categories | 136 targets with the right class and mask intersection over union ≥ 0.50 for the highest-overlap detection |
| MobileNet retrieval | Annotated masks for 84 of those objects in seven supported categories | 8 top-1 and 20 top-5 matches across 261 designs |
| Height estimation | 300 YCB-V observations, annotated visible masks and object vertical axes | 281 estimates, median absolute relative error 3.95%, 90th percentile 31.00%, worst 82.23% |

The seven supported categories are laptop, keyboard, cell phone, microwave, refrigerator, fork and scissors. For each category we take 12 non-crowd targets of at least 4,096 pixels in annotation ID order, skipping duplicate photos. Seven more categories act as unknowns. Masks are rasterized from polygons with Pillow. The RGB-D check samples every tenth available frame per scene with at least 90% object visibility, comparing visible Z extent to model bounds. It uses `robust=True` (`fit --robust`) to discard axial and vertical outliers outside 1.5 interquartile ranges with a minimum 8 mm allowance. This option was developed on these observations. Partial views and inaccurate masks can still badly bias scale.

Download [COCO validation photos](https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip), [annotations](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip) and [BOP YCB-V](https://huggingface.co/datasets/bop-benchmark/ycbv/tree/main) (`ycbv_test_bop19.zip` and `ycbv_models.zip`) into `build/real`. Run `python examples/evaluate_real.py build/real --device cuda` or choose `--dataset coco` or `--dataset ycb`. The directory receives per-target JSON results. Dataset terms apply separately.

## How well does retrieval work?

We used [RoboGraphics](https://github.com/RoboGoGoGo/RoboGraphics) to render 2,088 orthographic index views. We evaluated each design from **two different perspective cameras with changed lighting**, giving 522 queries. No semantic filters were supplied. Top 5 means the correct design appeared among the first five distinct names.

| Encoder | Input | Top 1 | Top 5 |
| --- | --- | ---: | ---: |
| Shape + contrast | Alpha | 187 / 522 (35.8%) | 270 / 522 (51.7%) |
| Shape + contrast | White background | 188 / 522 (36.0%) | 270 / 522 (51.7%) |
| MobileNet + shape | Alpha | 454 / 522 (87.0%) | 506 / 522 (96.9%) |
| MobileNet + shape | White background | 454 / 522 (87.0%) | 506 / 522 (96.9%) |

**Two views per object.** Pairing the same 522 alpha images into 261 queries gave MobileNet 256/261 top 1 (98.1%) and 260/261 top 5 (99.6%). The shape matcher reached 125/261 (47.9%) and 187/261 (71.6%) respectively.

This measures **synthetic viewpoint transfer for known designs**. The two background runs reuse the same image content. These synthetic results substantially overestimate performance on real photographs. For example, the shape matcher ranks a power bank first for the foreshortened shirt in the gallery. MobileNet retrieves the shirt.

## Reproduce locally

```bash
python -m pip install -e '.[test,physics,vision,camera,render,mesh]'
python -m pytest -q
ROBOVISION_DEVICE=cpu python -m pytest -q
python examples/render_views.py build/views
python examples/build_index.py build/views src/robovision/data/references.npz
python examples/evaluate.py build/views
python examples/evaluate.py build/views --encoder mobilenet
python examples/evaluate.py build/views --encoder mobilenet --background white
python examples/evaluate.py build/views --encoder mobilenet --paired
python examples/gallery.py build/gallery
```

Building RoboGraphics from source requires Rust and rendering requires a compatible graphics adapter and driver. The optional neural test runs only when `ROBOVISION_DEVICE` is set. Use `cuda` for accelerated inference, including `--device cuda` on the indexing, evaluation and gallery scripts. The index builder reads only the eight index angles. It also exports semantic metadata from a temporary RoboAssets catalog. The packaged numeric archive contains descriptors and metadata. Model weights and the full render set stay outside the package.

</details>

## Licensing and provenance

Software is licensed under [Apache 2.0](LICENSE). Original documentation and illustrations use [CC BY 4.0](LICENSE-CONTENT). The reference images and visual index derive from RoboAssets. See [NOTICE](NOTICE) for attribution and [LICENSING.md](LICENSING.md) for third-party terms. The vase silhouette is generated by the gallery script.

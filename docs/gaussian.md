# Explore photos and video with Gaussian splats

## Fit a scene from video

Film a stationary scene while moving slowly sideways and forward. Keep neighboring
views overlapping. Avoid digital zoom, fast pans and moving subjects. Try a
short pass around one desk or one side of a room first. One clip can include
up to 1800 frames at up to 4096 × 2160 pixels in MP4, MOV, WebM or AVI.

Use a CUDA GPU, PyTorch and a matching CUDA toolkit for the
[gsplat renderer](https://docs.gsplat.studio/main/installation.html). The first
run can compile CUDA kernels and populate the Torch Hub DINOv2 cache. The
video model uses the [MapAnything room setup](room.md), independently of SHARP.
From the RoboVision root on Linux, install the optional environment and model
with the following commands.

```sh
python3.12 -m venv build/gaussian/video
source build/gaussian/video/bin/activate
python -m pip install -e '.[room,gaussian-video]'
hf download facebook/map-anything-apache --revision 00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a --local-dir build/room-model
python -m robovision gaussian-video desk.mp4 -o build/gaussian/desk.ply
```

The command selects up to 16 sharp, distinct frames across the recording,
resizes them to at most 768 pixels on the long edge and estimates per-view
depth, intrinsics and poses. It back-projects observations into a shared
coordinate system and refines camera poses and up to 300,000 Gaussians for
1,200 steps. Use `--views` (3–32), `--budget` (1,000–1,500,000), `--steps`
(at least one per requested view, up to 10,000) and `--model-dir` to override.
The JSON report gives the selected frame indices and mean absolute RGB errors
on the fitted views on a 0–1 scale. These measure appearance on training frames.
Check additional views for artifacts and avoid assuming metric scale.

The PLY stores one static scene. Each `comment robovision_view` line contains
a zero-based frame number, fx, fy, cx, cy in pixels (integer pixel centers),
camera position and camera-to-world quaternion in XYZW order. The first
camera defines the OpenCV world frame. Geometry and appearance can reveal
private details of the recording.

## Combine splats, mesh and collision geometry

Use the video environment above with the mesh, camera and physics extras.
The first segmentation run can download Mask R-CNN weights into the Torch cache.

```sh
python -m pip install -e '.[room,gaussian-video,mesh,camera,physics]'
python -m robovision gaussian-video desk.mp4 -o desk.zip --resolution 160
```

A ZIP output reuses the fitted camera poses, intrinsics, frame IDs and depth
maps. One set of instance tracks votes on both splat centers and triangle
centers. Each camera votes only within 1.5 fusion cells or 1.2% of the
projected depth, whichever is larger. The winner needs a majority of
foreground votes and at least half the visible votes from cameras where
its track was detected. Ties stay in the background. Points visible in
multiple views need two confirmations. Tracks must have independent
detections in at least two views and enough geometry in both layers.
Labels and object boundaries can be wrong. Moving an object can expose
holes and leave remnants of its texture in the background.

- `scene.ply` stores the Gaussian scene and camera path in OpenCV coordinates.
- `room.glb` stores a textured triangle mesh in the first camera's glTF frame.
  Convert OpenCV coordinates by negating Y and Z. The texture includes source
  photographs. Keep this archive private when the recording is sensitive.
- `scene.json` contains checksums, estimated or anchored scale, a fitted
  support when available and one oriented box per tracked object.
- `faces.u8` and `splats.u8` map GLB triangles and PLY vertices, respectively,
  to those object IDs. Each entry is one unsigned byte. Zero means background.

Depth and physical sizes are estimates. Supply `--anchor U V Z` for a known
axial depth Z in metres at an integer pixel in the first selected, resized
view. The scale factor applies to every layer including the camera translations
and Gaussian radii. Depth may still vary locally. Use `--resolution` (32–320)
to set the number of fusion cells across the longest dimension.

Load all measured triangles as named, static RoboPhysics collision surfaces
for robot queries. For example, cast a ray forward from the first camera.

```python
from robovision.hybrid import collision_scene

scene = collision_scene("desk.zip")
distances, owners = scene.raycast([[0, 0, 0]], [[0, 0, -1]])
if owners[0] >= 0:
    print(scene.shapes[owners[0]].name, distances[0])
```

## Predict nearby views from one photo

This optional experiment predicts a static scene from one perspective photo
using [Apple SHARP](https://github.com/apple/ml-sharp). Small viewpoint
changes work best. Moving behind an object can expose holes, stretched colors
or surfaces inferred from the image. For interactive objects, use
[room assembly](assembly.md).

### SHARP research environment

Review the [code license](https://github.com/apple/ml-sharp/blob/aed6527499ef91cba3b54c18d49a870f25947190/LICENSE)
and [model terms](https://github.com/apple/ml-sharp/blob/aed6527499ef91cba3b54c18d49a870f25947190/LICENSE_MODEL).
Apple limits the checkpoint to noncommercial research and excludes product
development. The model and third-party code are not bundled with RoboVision.

From the RoboVision root, prepare a separate Python environment with an
appropriate PyTorch build for your machine. The following Linux example uses
Python 3.12. The official model download is about 2.81 GB.

```sh
python3.12 -m venv build/gaussian/.venv
source build/gaussian/.venv/bin/activate
python -m pip install -e '.[gaussian]'
curl -fL https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt -o build/gaussian/sharp_2572gikvuh.pt
echo '94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d  build/gaussian/sharp_2572gikvuh.pt' | sha256sum -c -
python -m robovision gaussian room.jpg -o build/gaussian/room.ply
```

Only use a trusted local checkpoint. Override its location with
`--checkpoint PATH`. The default device uses CUDA if available, otherwise CPU.
Use `--device cpu`, `--device cuda` or `--device mps` to select one explicitly.

The command accepts one JPEG, PNG or WebP up to 32 megapixels, applies
EXIF orientation and uses the 35 mm equivalent focal length when available.
It assumes 30 mm otherwise. Pass `--focal-px` for known calibration. Output is
a binary SHARP PLY with the source camera intrinsics, Gaussian centers,
rotations, scales, colors and opacities. Coordinates follow OpenCV with X
right, Y down and Z forward. Absolute scale is estimated. Each run needs a
new output filename. Treat saved scenes as sensitive, like the source photo.

## View and predict in Studio

Run `make run` in the RoboVision root and open
[More tools → Gaussian splats](http://127.0.0.1:3020/?view=splats).
The viewer works independently of the catalog and the Python environment.

- Choose a phone recording (MP4, MOV, WebM or AVI up to 128 MiB). Leave
  **Include mesh and tracked objects** checked for a combined scene. This
  requires the extra packages in the ZIP setup above. Clear it for a
  standalone PLY. Select **Build 3D scene**. Browser support for playing
  the original clip depends on the video codec.
- Switch between **Splats**, **Mesh**, **Overlay** and **Colliders** to
  compare appearance, surfaces and fitted boxes from the same viewpoint.
  Drag a tracked object in the camera plane or select it from the list and
  use **Lift** to raise it 15 cm at the scene's scale. **Restore** resets
  every object.
- When Studio finds a support surface, **Drop** runs one second of RoboPhysics
  for the selected object. It assumes a 1 kg box. Other object boxes and the
  support stay fixed. **Estimate hidden support** fills gaps left by moved
  objects using nearby colors. This visual estimate affects neither collisions
  nor exports.
- **Save scene** downloads the original ZIP with tracks and both visual
  layers. Reopen it in Studio to inspect the scan. The ZIP limit is 220 MiB,
  including a GLB up to 128 MiB and a PLY up to 84 MiB. **GLB** downloads
  the textured mesh separately. Downloads omit changes to object positions.
- Use **Camera path** to step through estimated viewpoints. Drag to orbit,
  right-drag to pan or scroll to zoom. The arrows over the scene shift the
  camera sideways. **Reset view** returns to the selected camera.
- For a single photo, choose a JPEG, PNG or WebP up to 16 MiB and select
  **Generate 3D view**. Use **Original** to compare with the source.
- **Save PLY** keeps the Gaussians and camera path. Leaving the tool
  clears the active scene. The original media stays separate.
- Open a RoboVision or SHARP PLY directly in a WebGL 2 browser. Studio
  accepts these binary sRGB files up to 84 MiB and 1.5 million Gaussians.

Studio streams uploads to a private temporary folder on the local machine
and removes it after the request. Each server process handles one scene at
a time. Allow up to 15 minutes for video or five minutes for a photo.

The default video interpreter is `build/gaussian/video/bin/python` and the
model directory is `build/room-model`. Override with `ROBOVISION_VIDEO_PYTHON`
and `ROBOVISION_VIDEO_MODEL` before starting Studio. Use absolute paths.
For **Drop**, activate the environment with RoboPhysics before starting Studio
or set `ROBOVISION_PYTHON` to its Python executable. The physics worker
defaults to `python3`.
For photos, override `ROBOVISION_GAUSSIAN_PYTHON` and
`ROBOVISION_SHARP_CHECKPOINT` instead.

The [combined office scene](http://127.0.0.1:3020/?view=splats&example=hybrid)
opens `build/gaussian/hybrid/survey.zip` when prepared locally, falling back to
`build/gaussian/hybrid/aligned.zip` for earlier scans.
The [office shortcut](http://127.0.0.1:3020/?view=splats&example=office)
opens `build/gaussian/video/office.ply` when prepared locally.
The optional [attic shortcut](http://127.0.0.1:3020/?view=splats&example=attic)
opens a locally prepared `build/gaussian/attic.ply` if present. That file and
the matching local attic reference image are not distributed with the viewer.

The viewer projects the 3D covariance of each Gaussian into the camera
plane and composites the resulting ellipses in depth order. This is a
visual reference for checking appearance from nearby camera positions.
A standalone splat file contains no object identities, grasps or collision geometry.

## Automatic video survey and held-out check

For a ZIP, the video pipeline selects up to one extra sharp frame (32 total
maximum) and sets aside the middle selection before MapAnything, Gaussian
fitting, segmentation or landmark tracking. With only three distinct frames,
all three are used and there is no held-out result. A PLY-only fit still uses
all selected frames.

The ZIP includes resized JPEGs of the fitted views and a checksummed
`review.json`. For a held-out frame, `held.jpg` and `predicted.jpg` compare
the observation to a Gaussian render from an interpolated camera. Translation
and intrinsics use linear interpolation by frame index and orientation uses
spherical interpolation. The report compares full-frame mean absolute RGB
error on [0, 1] with copying the nearest fitted frame. Scores precede JPEG
compression. Camera speed changes, rolling shutter and occlusions affect the
result. This is a within-clip check. Treat these archives as private recordings.

The survey follows corners by optical flow initialized from estimated depth
and camera motion. It checks the reverse flow and fits 3D landmarks against
the refined cameras by minimizing reprojection error. Up to 64 tracks with
at least three observations are retained, preferring screened, longer tracks.
Each observation key indexes `frames`, which contains the source frame IDs.
Coordinates use the first camera's right, down and forward axes. The review
flags parallax below 2°, residuals above 5 pixels and estimated axis standard
errors above 5 cm. Standard errors assume fixed cameras, scale and at least
one pixel of marking noise. A good track can still have the wrong scale.

For a known length, use `--distance U1 V1 U2 V2 METRES` on the first selected
resized image. Use integer pixel coordinates and a clear, long segment away
from depth discontinuities. This uses the two predicted depths to scale the
entire scene, including camera positions, Gaussian sizes and collision boxes.
Do not also pass `--anchor`. Check another dimension independently.

## Edit a video survey in Studio

1. Open [Gaussian splats](http://127.0.0.1:3020/?view=splats) in local
   Studio. Open a new combined ZIP or choose a video, leave **Include mesh,
   objects and survey** enabled and choose **Build 3D scene**. Older ZIPs
   without survey evidence still open in the 3D viewer.
2. Pick a dot or a landmark. The numbered buttons switch both views to a
   fitted camera. Green backgrounds indicate frames with observations.
   The white ring selects a mark, the red line shows its reprojection error
   and the square in 3D shows the fitted position, even behind geometry.
3. Use **Move mark** or **New point** and click a repeatable feature, such as
   a corner. In other frames choose **Place mark** and click the same feature.
   Aim for at least three views across a wide baseline. The local Python
   worker receives cameras and marks. It refits that point with cameras held
   fixed. The mesh, Gaussian fit and object masks stay unchanged. **Undo**
   covers the last 25 landmark edits. **Measure to** uses screened points only.
4. Inspect **Held-out view** for missing or doubled edges. Use **Scale** to
   mark a known length. With the original upload still open, rebuilding runs
   the fit again and clears edits. Save first. From a ZIP, apply the displayed
   argument to the original CLI invocation with a fresh output filename.
5. Select or drag tracked objects, then **Save edits**. Reopen the downloaded
   ZIP to resume. The archive keeps original geometry and observations for
   unedited points, updated point fits, and one column-major rigid transform
   per object in `scene.json` under `placements`. These act on the original
   glTF world coordinates. Studio and `collision_scene` apply them to labeled
   geometry. Survey marks and the support stay in the capture frame. Separate
   GLB and PLY downloads contain the original geometry. **Original ZIP**
   returns the file opened in this session.

For the browser check, prepare the office survey at the path above, run
Studio and use `node --experimental-strip-types tests/video-survey.mjs`
from `studio/` with Playwright Chromium available.

## Pilot results

Each run used `--views 10 --steps 500 --budget 120000 --resolution 128`
and one withheld frame. Lower RGB mean absolute error is better. The counts
refer to retained tracks after ranking and capping, and to estimated groups.

| Clip | Held frame | Render | Nearest frame | Passed / retained | Groups | Support found |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Office walkthrough | 44 | 0.0366 | 0.0496 | 64 / 64 | 5 | Yes |
| YCB-Video scene 49 tabletop | 30 | 0.1077 | 0.1181 | 64 / 64 | 4 | Yes |
| ARKitScenes 47895353 kitchen, sparse | 9 | 0.2772 | 0.2751 | 0 / 0 | 2 | No |
| Same kitchen, shorter continuous pass | 19 | 0.0494 | 0.1502 | 12 / 23 | 4 | Yes |

The sparse kitchen input used RGB entries 10 through 27 from the paired
room sample. The second used 40 consecutive low-resolution wide frames
with timestamps in [98679, 98683) from the validation recording. Both were
encoded as 256 × 192 MJPEG. Coverage changed along with sampling frequency.
One withheld frame per clip gives limited evidence about appearance.
Object labels, contact behavior and transfer to robot tasks remain unverified.

### Independent dimension check

For the [60-frame tabletop input](../README.md#rebuild-one-box-from-video),
repeat the pilot with `--distance 283 307 350 162 0.176`. The supplied
length is the earlier box reference. The following marks span the short
edge above the barcode. Frame indices in the observations refer to the
selected camera list.

```python
import json
from zipfile import ZipFile
import numpy as np
from robovision.survey.video import triangulate

with ZipFile("tabletop-scaled.zip") as archive:
    survey = json.loads(archive.read("review.json"))
assert survey["frames"] == [2, 7, 15, 21, 27, 34, 41, 49, 51, 56]
a = triangulate(survey["views"], {
    "0": [224, 303], "2": [175, 250], "4": [91, 242], "6": [58, 220], "9": [64, 196]})
b = triangulate(survey["views"], {
    "0": [341, 315], "2": [262, 292], "4": [151, 280], "6": [71, 266], "9": [38, 241]})
print(a["issues"], b["issues"], 1000 * np.linalg.norm(np.subtract(a["xyz"], b["xyz"])))
```

The diagnostic width was 163.2 mm before scaling and 77.5 mm afterwards.
The earlier depth fit gave about 86 mm. Both marked corners missed by up
to 12.2 pixels after scaling, so Studio excluded this pair from measurements.
These estimates have no independent ruler measurement. Check another
physical dimension before relying on collision clearances.

## Refine an edited scan

In **Landmarks**, adjust marks on static features seen in three or more
views. Choose **Refine geometry** to run the CUDA video environment on
the local Studio host. The current editor stays open. Choose **Download refined ZIP** and load the
ZIP to inspect the new mesh, support, colliders and Gaussian layer.
Alternatively save edits first and run the same pipeline from the CLI.

```sh
python -m robovision gaussian-video desk-edited.zip -o desk-refined.zip
```

The ZIP supplies the training frames, original scale reference and camera
path. Frame selection is fixed, so `--views` does not resample the capture.
The source JPEGs are reused byte for byte. Rebuilding runs MapAnything on
these compressed views and repeats instance association. Object IDs can
change. The new scan uses capture poses and omits manual object placements.
Keep the edited ZIP to recover those placements.

The solver recalculates screening from the actual observations. At least
six passing tracks must share a camera after the first. Sparse bundle
adjustment jointly fits points and camera poses with a robust pixel loss,
pose priors and fixed intrinsics. The first camera and views with fewer
than six marks stay fixed during adjustment. The solver tries smaller
updates if a screened track fails or the root mean square pixel error
increases. A failed fit leaves the input intact. Add views or correct
inconsistent marks before trying again.

Consistent landmarks guide local depth updates, weighted by pixel distance
and depth similarity. Updates are bounded to ±0.1 in log depth. The Gaussian
optimizer holds the adjusted cameras fixed. Fusion and collision fitting use
the corrected depths. A supplied scale reference is reapplied to all layers.
The screen tests assume fixed cameras and cannot prove metric accuracy.

The refinement report records the fitted track count, before and after pixel
RMS, camera changes before final scaling, and the number of usable depth
samples. The held-out frame stays out of all fitting. Compare the old and
new compressed predictions against the same withheld JPEG. Lower JPEG error
is better. This comparison differs from the pre-compression render score
in **Held-out view**. A smaller pixel residual can accompany a worse render.
Set `REFINE_VIDEO=1` for the optional end-to-end GPU browser check.

### Three rebuild checks

Using the pilot settings above on the saved surveys (including the scaled
tabletop), the automatic marks gave the following results. RMS uses only
screened input tracks. Both image errors use the same withheld JPEG.

| Scan | RMS before → after (px) | Held-out JPEG error before → after | Depth samples |
| --- | ---: | ---: | ---: |
| Office | 2.137 → 1.806 | 0.0372 → 0.0374 | 264 |
| Tabletop | 1.749 → 0.768 | 0.1065 → 0.1091 | 320 |
| Kitchen, continuous | 1.053 → 0.836 | 0.0496 → 0.0481 | 40 |

Only the kitchen improved on the withheld image. Compression, fresh depth
inference and freezing camera poses during Gaussian training all affect this
comparison. Keep both archives and check the task-relevant geometry.

The separate tabletop width check also remained flagged after rebuilding.
The diagnostic width shifted from 77.5 to 75.1 mm against the roughly 86 mm
depth estimate. The largest reprojection miss rose to 13.3 px on those
corners. They were excluded from measurements. See the [two-arm pick
checks](scan-pick.md) for an example of rejecting a bad support estimate.

## Local support surfaces

Combined video fits and **Refine geometry** automatically estimate a common
up direction and associate each tracked object with nearby horizontal
triangles. To upgrade an existing survey ZIP on CPU, install the mesh extra
and run the following from RoboVision.

```sh
python -m robovision scan-support desk-edited.zip -o desk-supported.zip
```

This command only updates `scene.json`. It verifies the other entries against
their checksums and preserves the mesh, Gaussian data, labels, evidence and
manual placement transforms. It requires an unused output path. The fit
uses capture coordinates even if you have moved objects. When a support cannot be fitted, the command can still save a view
suggestion. It needs evidence for at least one support or suggestion.

For mostly level handheld captures, the horizontal image axes across a pan
constrain the up direction. If the sweep has little angular diversity, the
solver checks the prior support against the camera directions. It refines
the estimate with background triangle normals. A second fit samples planes
from the fused background. It can correct small tilt errors when a wide
plane gains at least 25% more inliers and the correction adds supported
objects without losing any previously supported object. Significant camera
roll, noisy poses and partial surfaces can mislead this estimate.

Each object gets an oriented box from the trimmed footprint of its labeled
triangle centers. The solver finds a nearby height peak on the background
mesh and grows a connected patch at that height. Merging overlapping
patches requires at least 24 shared triangles. The box retains its fitted
top while the base extends or trims to contact. Initial fits normally allow
up to two fusion cells or 60 mm, whichever is smaller, with a tighter
limit for short objects. A dense peak with at least 100 inliers and 80%
agreement can bridge a missing bottom strip up to three cells and 15 mm.
Merging can also use that extra tolerance. Samples surrounding the footprint
can justify a limited extension across occluded space. This is inferred
contact geometry. Separate GLB, PLY and static mesh queries retain the
original triangles.

In **Colliders**, select an object to highlight its assigned surface. The
sidebar reports the change to its base, any inferred footprint extension and
candidate landing directions at capture. **Drop** uses all fitted supports
and stays disabled for an unmatched object. The hidden support fill is
available for single-surface scans only.

In `scene.json`, `supports` lists the finite boxes, and `support` retains
the best sampled one for older readers. Each object's `contact.support`
is a zero-based index or null. A positive `gap_m` means the estimated base
was above the surface. `transfer_angles` contains directions in degrees
from local +X toward +Z for an 18 cm move. Every 15° the solver checks
bounds, background observations in all four landing quadrants and clutter
above the destination. A candidate still needs a robot-specific replay.

Open the locally prepared [kitchen](http://127.0.0.1:3020/?view=splats&example=kitchen)
or [tabletop](http://127.0.0.1:3020/?view=splats&example=tabletop) to inspect
these checks. These shortcuts look for `kitchen.zip` and `tabletop.zip` in
`build/gaussian/hybrid/`. The recordings and generated scans stay local.
See [captured pick results](scan-pick.md#captured-pick-results).

## Choose the next camera view

Select a tracked object in Studio. In **Next capture**, open the suggested
reference frame, then select **Preview angle**. Cyan squares mark up to
12 examples of missing measurements in the proposed view. Click the caption
to return to the frame. After moving any object, use **Restore** to return
to the captured layout before previewing. Save any edits you want to keep
first. For an older video survey, run `robovision scan-support` as above.

Use the angle as a guide for a new handheld pass. Keep the subject in
frame, overlap the original viewpoint and move around the object at a
similar distance. The downward angle is relative to the estimated horizontal
plane. Record the connecting views in one clip and build a new combined scan.
The preview renders existing geometry. It adds no measurements and does
not verify camera access, path clearance or grasp feasibility.

### How the recommendation works

For each track, the scanner tests 25 points on each of the four sides and
the top of its fitted box. If the support is uncertain, it also samples
72 positions just outside the footprint. If the support is known but no
clear transfer was found, those samples surround the 18 cm landing ring.
A sample is missing when no corresponding triangle center lies within
1.25 fusion cells or 12% of the smallest box half-extent, whichever is
larger. Empty space around a rounded object or beside a shelf can count
as missing. The count measures gaps in this approximation.

The reference favors visible object samples near the image center.
Candidates keep its distance and intrinsics, turn up to 90° in either
direction and look down by 15°, 35° or 55°. The score rewards front-facing
samples seen from a new direction, with extra weight on the work surface.
A coarse depth buffer and the target box screen occlusions. Studio omits
the preview if no suitable angle is found. Each object's `next_view` in
`scene.json` contains sample counts and, when available, the zero-based
reference index, glTF camera position, angles, focus and example markers.

### Recorded-view check

Run this CPU evaluation with the mesh and ML dependencies and the
[local YCB-Video test archive](scan-pick.md#captured-pick-results).
Use `--device cuda` for GPU detection.

```sh
python examples/evaluate_scan_views.py build/real/ycbv_test_bop19.zip
```

Across scenes 48–59, the first four of 12 sampled RGB-D views supplied
the mesh and tracks. The scorer ranked eight later camera poses per
object before checking their depth. It excluded samples already confirmed
by any of the first four depth maps. A hit required a valid projected
depth within the sampling tolerance. The local run reused cached detector
outputs for the first four frames.

| Choice of additional view | New depth hits across 40 ranked targets |
| --- | ---: |
| Next frame in sequence | 52 |
| Mean over all eight choices | 130.25 |
| Highest predicted score | 177 |
| Best after inspecting all eight depth maps | 243 |

One of 41 targets had no positive score. The selected view beat the next
frame on 28 targets, tied on nine and lost on three. Seven selected views
added no hits. Of 4,628 initially missing samples on ranked targets,
only 177 received a new depth match in the selected views. This exploratory
comparison informed the scoring rule. It tests ranking at recorded poses.
A [separate replay](scan-pick.md#add-a-view-and-retry) adds one recorded
view per scene, rebuilds the mesh and retests both arms. The proposed
orbit positions remain unverified.

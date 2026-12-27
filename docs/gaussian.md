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
centers. The vote rejects occluded samples by depth. Only groups present
in at least two detections with enough geometry in both layers are kept.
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
opens `build/gaussian/hybrid/aligned.zip` when prepared locally.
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

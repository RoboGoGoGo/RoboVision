# Measure a stationary scene from multiple views

Use a survey to register photos, check a model's dimensions or place a camera for a
[room assembly](assembly.md). The CPU solver fits a shared lens, camera poses, planes
and sparse 3D landmarks. Supply matching marks and a measured length. For dense
surfaces from unmarked photos, use [room](room.md).

## Try a tabletop survey

From the repository root, use the base Python environment.

```sh
python -m pip install -e .
robovision survey examples/survey.json -o runs/table-survey
```

[The example](../examples/survey.json) contains rounded synthetic measurements
from three 960 × 640 views. It uses a 600 × 400 mm rectangle and a box with a
240 mm front edge, 170 mm depth and 150 mm height. Only the rectangle and a
900 px starting focal length are supplied to the fit.

1. Photograph a static scene from several positions, keeping the same zoom,
   crop, resolution and orientation. Move sideways between views. Keep a
   measured rectangle on the horizontal support visible throughout.
2. Set `image_size` to width and height. Use `focal_guess` in pixels if known.
   The default is 0.72 times the longer side.
3. In `reference.obs`, give each frame a numeric ID. Mark the **same** four
   corners A, B, C, D counterclockwise in each photo using pixels from the
   top left. Set `size_m` to the lengths AB and BC in metres. A is the
   origin, AB points along X, AD along Y, Z points up.
4. Under `points`, give each landmark a unique name and a map of frame IDs
   to pixels under `obs`. Use physical corners, screws or printed features
   visible from at least two positions. Skip occluded marks.
5. Refit to a new directory after correcting questionable marks. Verify
   scale against a separate length withheld from the fit.

For rooms, replace `reference` with explicit camera guesses, grids, room corners,
surfaces and relations following the [Blender Anything schema](https://github.com/TiElixir/blender-anything/blob/04adc9f1490c1af231711d3dea0bd6f707900f00/skills/blender-anything/references/scene-config.md).
Initialize at least four landmarks together with a camera guess or a grid
origin. Distances and grid pitch are eligible scale references. Height priors
alone do not unlock export. For larger configurations, setting
`OPENBLAS_NUM_THREADS=1` can reduce overhead.

## Inspect the result

- `marks.json` saves the input. Its SHA-256 digest is in `survey.json`.
- `survey.json` retains raw `solution` estimates including per-axis standard
  errors, room boundaries when requested, and a `review` with omitted marks,
  residuals, rejected frames and blockers. Rejected estimates remain inspectable.
- With adequate support, `landmarks_m` contains screened locations and
  `calibration` gives ordered poses, intrinsics and radial distortion.
  `survey.gltf` opens in Blender as perspective cameras and editable empty
  nodes for landmarks and grid joints. These are visual references only.
  No collision shapes, mass, hidden surfaces or articulated objects are inferred.

```python
import json
import numpy as np
from pathlib import Path
from robovision.survey import registration

report = json.loads(Path("runs/table-survey/survey.json").read_text())
if report["review"]["blockers"]:
    raise ValueError(report["review"]["blockers"])
points = report["landmarks_m"]
print(np.linalg.norm(np.subtract(points["Left edge"], points["Right edge"])))
poses = registration(report)  # Maps first-camera XYZ to each accepted camera
```

With the render extra, `robovision.survey.render_cameras(report)` returns
RoboGraphics cameras keyed by frame ID. Render at the input resolution.
The registration, glTF and renderer use ideal pinhole pixels. Undistort source
images before comparison. The raw model multiplies normalized image coordinates
by `1 + k1 * (x² + y²)` before applying focal length and the image center.

## Review limits

A camera needs five marks (four for the rectangle) and median error at most
4 px. Reference corners must project in front of the camera within 6 px.
A screened landmark needs two reliable views, at least 2° parallax, all solved
marks in front and within 6 px, and maximum axis standard error at most 5 cm.
These are screening heuristics. Shared calibration errors, swapped landmarks
and incorrect scale can survive. Check physical contacts independently.

On the [two synthetic upstream fixtures](https://github.com/TiElixir/blender-anything/tree/04adc9f1490c1af231711d3dea0bd6f707900f00/examples)
the solver registered all 24 cameras per scene. Using the upstream horizontal
rigid alignment without scale adjustment, median 3D error over screened
landmarks was 7.4 mm indoors (147/161 retained) and 17.0 mm in the courtyard
(46/61). The indoor fit rejected a 10.63 m error. The largest retained errors
were still 73 and 79 mm. One out-of-frame courtyard observation was omitted.
The fixtures use synthetic marks. These checks do not establish real camera
accuracy or automatic landmark detection.

## Mark photos in Studio

Install the base Python package above. With Node 22.13+ and npm, start Studio
from the RoboVision root with `ROBOVISION_PYTHON="$(command -v python)" make run`.
Open [More tools → Survey](http://127.0.0.1:3020/?view=survey).
Choose **Solve survey** for the premarked synthetic example. Select two
landmarks to read the distance. Select a screened landmark to inspect its
XYZ coordinates and largest per-axis standard error.

**Open photos** accepts 2–12 same-size views. Set the lengths, click the four
corners and add up to 32 landmarks. Zoom in and use the arrow keys on a
selected mark to adjust it. After solving, choose the largest reported
landmark miss to revisit that view. Changes invalidate the result. Refit
before downloading the report and glTF.

The local worker receives measurements only. **Save marks** downloads a
JSON file including the filenames. To resume, open the same photos in order
and choose **Restore marks**. Verify the photos yourself if names were reused.
The tab does not persist your edits. A completed marks file also works with
the CLI.

## Real frame check

Run `robovision survey examples/survey-sugar.json -o runs/survey-sugar`.
The [manual annotations](../examples/survey-sugar.json) use frames 0, 9, 22,
27, 36 and 50 of the [YCB-Video scene 49 sugar-box clip](../README.md#rebuild-one-box-from-video).
The top face defines the reference plane. Its 88 × 176 mm dimensions are inputs
rounded from the earlier RGB fit. I supplied the approximate focal length and
marked three lower corners without supplying the thickness. All six views
registered. The fitted corners sat 36.6–38.8 mm below the reference plane.
The earlier depth fit estimated 35.9 mm. Both estimates use the same scene.
This checks agreement on one object. Neither provides physical ground truth.

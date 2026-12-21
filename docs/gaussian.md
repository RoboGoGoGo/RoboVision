# Explore one photo with Gaussian splats

This optional experiment predicts a static scene from one perspective photo
using [Apple SHARP](https://github.com/apple/ml-sharp). Small viewpoint
changes work best. Moving behind an object can expose holes, stretched colors
or surfaces inferred from the image. For interactive objects, use
[room assembly](assembly.md).

## Research environment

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

- Drop a SHARP PLY into Studio to view it locally in a WebGL 2 browser.
  This path reads the file in the browser. Use the binary sRGB format from
  the pinned SHARP exporter, up to 84 MiB and 1.5 million Gaussians.
- To predict a new scene, choose a JPEG, PNG or WebP up to 16 MiB and
  select **Generate 3D view**. Studio sends the photo to its local Python
  process and removes temporary files after the request. One prediction
  can run at a time per server process. The timeout is five minutes.
- Drag to orbit, right-drag to pan or scroll to zoom. Use the arrow buttons
  to try small lateral camera shifts. Compare with **Original** and use
  **Reset view** to return to the source camera.
- **Save PLY** keeps the full result. Leaving the tool clears the active
  scene. The photo itself is separate from the saved PLY.

Studio looks for the interpreter and checkpoint in the locations above.
To use a different installation, set `ROBOVISION_GAUSSIAN_PYTHON` and
`ROBOVISION_SHARP_CHECKPOINT` to absolute paths before starting Studio.
The optional [attic shortcut](http://127.0.0.1:3020/?view=splats&example=attic)
opens a locally prepared `build/gaussian/attic.ply` if present. That file and
the matching local attic reference image are not distributed with the viewer.

The viewer projects the 3D covariance of each Gaussian into the camera
plane and composites the resulting ellipses in depth order. This is a
visual reference for checking appearance from nearby camera positions.
A splat file contains no object identities, grasps or collision geometry.

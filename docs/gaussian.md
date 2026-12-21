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

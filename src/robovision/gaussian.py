"""Local single-view Gaussian inference with the optional Apple SHARP research model."""

from math import hypot, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps

DEFAULT_CHECKPOINT = Path("build/gaussian/sharp_2572gikvuh.pt")


def load_photo(source, focal_px=None):
    """Return upright RGB and an estimated focal length for a perspective camera."""
    with Image.open(source, formats=("JPEG", "PNG", "WEBP")) as image:
        width, height = image.size
        if (
            min(image.size) < 32
            or width * height > 32_000_000
            or getattr(image, "is_animated", False)
        ):
            raise ValueError("Use a single photo of 32 megapixels or less")
        if max(image.size) > 4 * min(image.size):
            raise ValueError("Use a perspective photo rather than a panorama")
        if focal_px is None:
            exif = image.getexif()
            mm = exif.get(41989) or exif.get_ifd(34665).get(41989) or 30
            focal_px = hypot(width, height) * float(mm) / hypot(36, 24)
        if not isfinite(focal_px) or focal_px <= 0:
            raise ValueError("Expected a positive focal length in pixels")
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    return rgb, focal_px


def reconstruct(source, output, *, checkpoint=DEFAULT_CHECKPOINT, device="auto", focal_px=None):
    """Predict OpenCV-frame 3D Gaussians and write a SHARP-compatible binary PLY."""
    output, checkpoint = Path(output), Path(checkpoint)
    if output.suffix.lower() != ".ply" or output.exists():
        raise ValueError("Choose a new .ply output file")
    image, focal = load_photo(source, focal_px)
    if not checkpoint.is_file():
        raise ValueError("Missing SHARP research checkpoint. See docs/gaussian.md")
    try:
        import torch
        from sharp.cli.predict import predict_image
        from sharp.models import PredictorParams, create_predictor
        from sharp.utils.gaussians import save_ply
    except ImportError as exc:
        raise ImportError("Install the optional SHARP environment in docs/gaussian.md") from exc

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        model = create_predictor(PredictorParams())
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state, assign=True)
        model.eval().to(device)
        gaussians = predict_image(model, image, focal, torch.device(device))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        temporary = Path(folder) / "scene.ply"
        save_ply(gaussians, focal, image.shape[:2], temporary)
        output.hardlink_to(temporary)
    return {
        "output": str(output),
        "gaussians": gaussians.mean_vectors.shape[1],
        "width": image.shape[1],
        "height": image.shape[0],
        "focal_px": focal,
        "device": device,
    }

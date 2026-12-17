"""Metric sizing from an aligned, rectified pinhole depth image."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .image import Subject


@dataclass(frozen=True)
class Measurement:
    height_m: float
    valid_pixels: int
    foreground_pixels: int
    reference: str
    vertical_pixel_m: float
    underresolved: bool


@dataclass(frozen=True)
class DepthFrame:
    """Axial depth, pixel intrinsics, and world up in right/down/forward coordinates."""

    depth: np.ndarray
    intrinsics: tuple[float, float, float, float]
    up: tuple[float, float, float] = (0, -1, 0)
    scale: float = 1.0
    camera_height: float | None = None
    robust: bool = False

    @classmethod
    def read(cls, path, intrinsics, **options):
        """Load a numeric .npy or an integer depth PNG. Set scale in metres/unit."""
        path = Path(path)
        if path.suffix.lower() == ".npy":
            data = np.load(path, allow_pickle=False)
            if isinstance(data, np.lib.npyio.NpzFile):
                data.close()
                raise ValueError("Expected a single depth array")
        elif path.suffix.lower() == ".png":
            with Image.open(path) as im:
                if im.format != "PNG" or im.mode not in ("I;16", "I;16B", "I"):
                    raise ValueError("Use 16-bit grayscale PNG for depth")
                data = np.array(im)
        else:
            raise ValueError("Depth must be a .npy or 16-bit .png")
        return cls(data, intrinsics, **options)

    def measure(self, subject: Subject) -> Measurement:
        """Estimate vertical span with one quarter percent trimmed at each end."""
        depth = np.asarray(self.depth)
        if (
            depth.ndim != 2
            or depth.dtype.kind not in "iuf"
            or depth.shape[::-1] != subject.frame_size
        ):
            raise ValueError("Use numeric axial depth aligned to the full RGB image dimensions")
        k = np.asarray(self.intrinsics, dtype=float)
        if k.shape != (4,) or not np.isfinite(k).all() or min(k[:2]) <= 0:
            raise ValueError("Provide finite fx fy cx cy with positive focal lengths")
        fx, fy, cx, cy = k
        up = np.asarray(self.up, dtype=float)
        length = np.linalg.norm(up)
        if up.shape != (3,) or not 0 < length < np.inf:
            raise ValueError("Provide a nonzero finite camera-space up vector")
        ux, uy, uz = up / length
        if not 0 < self.scale < np.inf:
            raise ValueError("Depth scale must be positive metres per unit")
        x, y = subject.origin
        h, w = subject.mask.shape
        if min(x, y) <= 0 or y + h >= depth.shape[0] or x + w >= depth.shape[1]:
            raise ValueError("Subject touches the frame edge. Include the full object with margin")
        v, u = np.nonzero(subject.mask)
        v += y
        u += x
        z = depth[v, u].astype(float) * self.scale
        keep = np.isfinite(z) & (z > 0)
        count = int(keep.sum())
        if count < 32 or count * 2 < len(z):
            raise ValueError("Insufficient valid foreground depth")
        # Project the reconstructed points directly onto world up.
        z = z[keep]
        vertical = z * (ux * (u[keep] - cx) / fx + uy * (v[keep] - cy) / fy + uz)
        radius = 0.5 * z * (abs(ux) / fx + abs(uy) / fy)
        if self.robust:
            # Misregistered edges often capture the wall behind the object.
            # Condition on both axial depth and the projected vertical span.
            inliers = np.ones(count, dtype=bool)
            for values in (z, vertical):
                lo, hi = np.percentile(values, [25, 75])
                pad = max(0.008, 1.5 * (hi - lo))
                inliers &= (values >= lo - pad) & (values <= hi + pad)
            count = int(inliers.sum())
            if count < 32 or count * 2 < len(u):
                raise ValueError("Insufficient consistent depth")
            vertical = vertical[inliers]
            radius = radius[inliers]
        bottom = np.percentile(vertical - radius, 0.25)
        top = np.percentile(vertical + radius, 99.75)
        reference = "visible"
        if self.camera_height is not None:
            if not 0 < self.camera_height < np.inf:
                raise ValueError("Camera height above the supporting plane must be positive")
            if bottom + self.camera_height < -max(0.01, 3 * float(np.median(radius))):
                raise ValueError(
                    "Foreground below the support plane. Check depth units and camera height"
                )
            bottom = -self.camera_height
            reference = "support"
        elif abs(uz) > 0.98:
            raise ValueError("Near-overhead depth requires camera height above the support")
        height = float(top - bottom)
        if not 0 < height < np.inf:
            raise ValueError("No positive height. Check camera calibration and support plane")
        pixel = float(2 * np.median(radius))
        return Measurement(height, count, len(u), reference, pixel, height < 5 * pixel)

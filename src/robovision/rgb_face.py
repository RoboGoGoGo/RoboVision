"""A bounded, rectified RGB movie of a calibrated scan face."""

from dataclasses import dataclass

import numpy as np

from .face_capture import Face, _select, check_projection
from .panel_discovery import _projection
from .registration import _cv


@dataclass(frozen=True)
class ColorCapture:
    face: Face
    colors: np.ndarray
    heights: None = None

    @classmethod
    def sample(
        cls,
        asset,
        images,
        *,
        intrinsics=None,
        world_from_camera=None,
        face=None,
        face_pixels=None,
        resolution=256,
    ):
        """Rectify to a nearly isotropic grid. Retain no original RGB frames."""
        cv = _cv()
        if type(resolution) is not int or not 32 <= resolution <= 512:
            raise ValueError("Use a face resolution of 32 to 512")
        if face_pixels is not None:
            if (
                intrinsics is not None
                or world_from_camera is not None
                or face not in ("-x", "+x", "-y", "+y", "-z", "+z")
            ):
                raise ValueError("With face_pixels specify only a face, such as -y")
        else:
            if intrinsics is None or world_from_camera is None:
                raise ValueError("Supply face_pixels or intrinsics and world_from_camera")
            k, pose = check_projection(intrinsics, world_from_camera)
        colors = []
        for image in images:
            rgb = np.asarray(image)
            if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
                raise ValueError("Use uint8 RGB images")
            if not colors:
                shape = rgb.shape
                if face_pixels is None:
                    front = _select(asset.bounds, k, pose, shape[:2], face, resolution)
                    quad = _projection(
                        {"depth": True, "intrinsics": k, "world_from_camera": pose},
                        asset.bounds,
                        front.normal,
                        front.sign,
                    )
                else:
                    front = Face(asset.bounds, face, ())
                    quad = face_pixels
                quad = np.float32(quad)
                if (
                    quad.shape != (4, 2)
                    or not np.isfinite(quad).all()
                    or (quad < -0.5).any()
                    or (quad > np.array(shape[1::-1]) - 0.5).any()
                    or not cv.isContourConvex(quad)
                    or cv.contourArea(quad) < 256
                ):
                    raise ValueError("Use four ordered, visible corners of one convex face")
                span = front.span[front.side]
                grid = np.rint(span * resolution / max(span)).astype(int)
                if grid.min() < 12:
                    raise ValueError("The selected face is too narrow for this grid")
                width, height = grid.tolist()
                front = Face(asset.bounds, front.name, (height, width))
                target = np.float32([[0, 0], [width, 0], [width, height], [0, height]]) - 0.5
                matrix = cv.getPerspectiveTransform(quad, target)
            if shape != rgb.shape or (len(colors) + 1) * width * height > 24_000_000:
                raise ValueError(
                    "Use a shorter RGB capture with a constant image size or reduce resolution"
                )
            colors.append(cv.warpPerspective(rgb, matrix, (width, height), flags=cv.INTER_LINEAR))
        if len(colors) < 5:
            raise ValueError("Use at least five RGB observations")
        return cls(front, np.stack(colors))

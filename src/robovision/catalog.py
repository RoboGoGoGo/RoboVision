"""Compact visual features for the local RoboAssets design catalog."""

import numpy as np
import roboassets as ra
from PIL import Image, ImageOps

SCHEMA = "robovision/catalog/1"


def catalog_model(name):
    """Preserve the annotated reference fidelity when available."""
    return ra.reference(name) if name in ra.REFERENCES else ra.load(name)


def _palette(square):
    """Soft circular hue bins plus neutral brightness, ignoring transparent pixels."""
    h, s, v = np.asarray(square.convert("HSV"), dtype=np.float32).reshape(-1, 3).T / 255
    weight = np.asarray(square.getchannel("A")).ravel().astype(np.float32)
    chroma = np.clip((s - 0.12) * 2, 0, 1) * np.minimum(1, v * 3)
    hue = h * 12
    lo = hue.astype(int)
    frac = hue - lo
    colored = weight * chroma
    bins = np.bincount(lo % 12, colored * (1 - frac), minlength=12)
    bins += np.bincount((lo + 1) % 12, colored * frac, minlength=12)
    gray = np.bincount((v * 3.99).astype(int), weight * (1 - chroma), minlength=4)
    return np.sqrt(np.r_[bins, gray] / max(1, weight.sum()))


def features(subject):
    """Shape, low-frequency luminance detail and foreground color at one viewpoint."""
    rgba = Image.fromarray(np.dstack((subject.rgb, subject.mask.astype(np.uint8) * 255)))
    square = ImageOps.pad(rgba, (64, 64), method=Image.Resampling.LANCZOS)
    mask = np.asarray(square.getchannel("A").resize((16, 16), Image.Resampling.BOX))
    small = square.resize((8, 8), Image.Resampling.BOX)
    weights = np.asarray(small.getchannel("A"), dtype=np.float32) / 255
    luma = np.asarray(small.convert("L"), dtype=np.float32)
    contrast = (luma - np.average(luma, weights=weights)) * weights
    return mask, contrast, _palette(square)


def embedding(masks, contrast, colors):
    """Weighted cosine retrieval in a single matrix multiplication."""

    def unit(x, floor):
        x = x.reshape(len(x), -1).astype(np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), floor)

    return np.hstack(
        (
            unit(masks, 1) * np.sqrt(0.76),
            unit(contrast, 50) * np.sqrt(0.05),
            unit(colors, 1e-8) * np.sqrt(0.19),
        )
    ).astype(np.float32)

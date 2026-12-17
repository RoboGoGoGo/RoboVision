"""Extract one foreground and preserve its aspect ratio."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage


def _read(source):
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source)
    if isinstance(source, np.ndarray):
        if source.dtype not in (np.uint8, np.bool_):
            raise ValueError("Use uint8 images or boolean masks")
        return Image.fromarray(source)
    with Image.open(source) as im:
        return ImageOps.exif_transpose(im)


def _foreground(rgb):
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    background = np.median(border, axis=0)
    noise = np.linalg.norm(border - background, axis=1)
    threshold = max(15.0, np.percentile(noise, 95) + 7)
    if threshold > 60:
        raise ValueError("Background is uneven. Supply a foreground mask or transparent PNG")
    raw = np.linalg.norm(rgb - background, axis=2) > threshold
    labels, n = ndimage.label(raw, np.ones((3, 3)))
    if not n:
        return raw
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return sizes[labels] >= max(6, sizes.max() * 0.006)


@dataclass(frozen=True)
class Subject:
    rgb: np.ndarray
    mask: np.ndarray
    method: str
    origin: tuple[int, int] = (0, 0)
    frame_size: tuple[int, int] | None = None

    @property
    def color(self):
        pixels = self.rgb[self.mask]
        return "#%02x%02x%02x" % tuple(np.median(pixels, axis=0).astype(int))

    def square(self):
        image = Image.fromarray(np.dstack((self.rgb, self.mask.astype(np.uint8) * 255)))
        return ImageOps.pad(image, (224, 224), method=Image.Resampling.LANCZOS)


def isolate(image, mask=None):
    """Return a tightly cropped subject. A supplied white-on-black mask wins over alpha."""
    im = _read(image).convert("RGBA")
    rgb = np.asarray(im)[:, :, :3]
    alpha = np.asarray(im)[:, :, 3]
    if mask is not None:
        explicit = _read(mask)
        if explicit.size != im.size:
            raise ValueError("Mask dimensions must match the image")
        data = np.asarray(explicit.convert("L"))
        fg = data > 0 if data.max() <= 1 else data >= 128
        method = "mask"
    elif alpha.min() < 128:
        fg = alpha >= 128
        method = "alpha"
    else:
        fg = _foreground(rgb)
        method = "border"
    box = Image.fromarray(fg).getbbox()
    if not box or fg.sum() < 32 or fg.all():
        raise ValueError("No distinct foreground. Supply a larger, isolated object")
    x, y, r, b = box
    if min(r - x, b - y) < 3:
        raise ValueError("Object is too thin to resolve")
    return Subject(rgb[y:b, x:r].copy(), fg[y:b, x:r].copy(), method, (x, y), im.size)


def descriptors(squares):
    """Small coverage and foreground contrast maps, independent of background color."""
    masks = []
    contrasts = []
    for im in squares:
        mask = np.asarray(im.getchannel("A").resize((32, 32), Image.Resampling.BOX))
        rgb = np.asarray(im.resize((32, 32), Image.Resampling.BOX).convert("L"), dtype=np.float32)
        masks.append(mask)
        contrasts.append(
            np.clip((rgb - np.average(rgb, weights=mask)) * mask / 255, -127, 127).astype(np.int8)
        )
    return np.stack(masks), np.stack(contrasts)

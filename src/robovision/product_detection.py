"""Select one complete product from a cluttered photo or the start of a video."""

from contextlib import closing

import numpy as np
from PIL import Image
from scipy import ndimage

from .grounded import DETECTOR, DETECTOR_REV, MASKER, MASKER_REV
from .image import _read
from .recognition import model_args
from .reconstruction import View
from .recording import _digest, encode
from .segment import Instance, Segmenter
from .video import decode

VIDEO = {".avi", ".mp4", ".mov", ".mkv", ".webm", ".m4v"}


def _image(path):
    if path.suffix.lower() not in VIDEO:
        return _read(path)
    with closing(decode(path)) as frames:
        rgb = next(frames, None)
    if rgb is None:
        raise ValueError("Empty video")
    return Image.fromarray(rgb)


def image_digest(image):
    """Bind a product selection to the decoded pixels and their dimensions."""
    return _digest(encode(image.size) + image.convert("RGBA").tobytes())


def _point(image, point, sam_dir, device):
    """Offer whole-object and part hypotheses from one positive point prompt."""
    import torch
    from transformers import SamModel, SamProcessor

    name, options = model_args(sam_dir, MASKER, MASKER_REV)
    processor = SamProcessor.from_pretrained(name, use_fast=False, **options)
    model = SamModel.from_pretrained(name, **options).eval().to(device)
    rgba = np.asarray(image.convert("RGBA"))
    foreground = rgba[:, :, 3] >= 128
    rgb = np.where(foreground[:, :, None], rgba[:, :, :3], 255)
    with torch.inference_mode():
        batch = processor(images=rgb, input_points=[[list(point)]], return_tensors="pt")
        features = model.get_image_embeddings(batch.pixel_values.to(device))
        result = model(image_embeddings=features, input_points=batch.input_points.to(device))
        masks = processor.image_processor.post_process_masks(
            result.pred_masks, batch.original_sizes, batch.reshaped_input_sizes
        )[0][0]
        # Reuse the encoding. Box prompts can recover the complete boundary
        # when a positive point by itself selects printed text or one face.
        boxes = [Image.fromarray(mask.cpu().numpy()).getbbox() for mask in masks]
        boxes = [list(b) for b in boxes if b is not None]
        if not boxes:
            return []
        batch = processor(images=rgb, input_boxes=[boxes], return_tensors="pt")
        result = model(
            image_embeddings=features,
            input_boxes=batch.input_boxes.to(device),
            multimask_output=False,
        )
        masks = processor.image_processor.post_process_masks(
            result.pred_masks, batch.original_sizes, batch.reshaped_input_sizes
        )[0][:, 0]
        return [
            Instance("point", score, mask.cpu().numpy() & foreground)
            for mask, score in zip(masks, result.iou_scores[0, :, 0].tolist(), strict=True)
        ]


def _whole(ranked):
    """Prefer a high-quality enclosing mask when a click also selects a part."""
    best = ranked[0][0]
    choices = [
        i
        for i, (item, report) in enumerate(ranked)
        if not report["clipped"]
        and item.score >= max(0.72, best.score - 0.08)
        and np.count_nonzero(best.mask & item.mask) >= 0.93 * best.mask.sum()
    ]
    if not choices:
        return 0
    return max(choices, key=lambda i: ranked[i][0].mask.sum())


def _boundary(image, mask):
    """Use an existing clean cutout if it covers the same detected object.

    A color change across the label can cause a mask decoder to omit part
    of the product. Never grow into a different connected component.
    """
    try:
        fg = View.capture(image, "front").mask
    except ValueError:
        return mask, "detected"
    labels, count = ndimage.label(fg)
    if count:
        which = 1 + np.argmax(np.bincount(labels[mask], minlength=count + 1)[1:])
        full = labels == which
        common = (full & mask).sum()
        if common >= 0.97 * mask.sum() and common >= 0.70 * full.sum():
            boxes = [Image.fromarray(m).getbbox() for m in (mask, full)]
            x, y, r, b = boxes[0]
            if np.max(np.abs(np.subtract(*boxes))) < 0.05 * min(r - x, b - y):
                return full, "input_cutout"
    return mask, "detected"


def _rank(items, point, size):
    width, height = size
    valid = []
    for item in items:
        if point is not None and not item.mask[point[1], point[0]]:
            continue
        box = item.box
        if not box or item.mask.sum() < 160:
            continue
        clipped = box[0] == 0 or box[1] == 0 or box[2] == width or box[3] == height
        valid.append((item, {"xyxy": list(box), "score": item.score, "clipped": clipped}))
    return sorted(valid, key=lambda entry: entry[0].score, reverse=True)


def locate(paths, root, *, find, at, detector_dir, sam_dir, device):
    """Return selected masks and their evidence. A review result cannot be used as a fit."""
    if len(paths) > 32 or (len(paths) > 1 and any(p.suffix.lower() in VIDEO for p in paths)):
        raise ValueError("Use up to 32 photos or one video")
    if at is not None and (len(paths) != 1 or len(at) != 2 or any(type(x) is not int for x in at)):
        raise ValueError("Use --at with one image or video and integer coordinates X Y")
    if find is not None and (not find.strip() or not find.isprintable() or len(find) > 80):
        raise ValueError("Use a short printable object description")
    if detector_dir is not None and find is None:
        raise ValueError("Use --detector-dir with --find")
    info = {
        "prompt": find,
        "point_xy": list(at) if at is not None else None,
        "masker": MASKER + "@" + MASKER_REV if sam_dir is None else "local",
        "views": [],
    }
    detector = None
    if find is not None:
        info["detector"] = DETECTOR + "@" + DETECTOR_REV if detector_dir is None else "local"
        detector = Segmenter(
            "grounded", labels=[find], device=device, detector_dir=detector_dir, sam_dir=sam_dir
        )
    masks = []
    for index, path in enumerate(paths):
        image = _image(path)
        if at is not None and not (0 <= at[0] < image.width and 0 <= at[1] < image.height):
            raise ValueError("Point outside the input image")
        items = detector(image) if detector else _point(image, at, sam_dir, device)
        ranked = _rank(items, at, image.size)
        selected = 0 if detector or not ranked else _whole(ranked)
        view = {
            "size": list(image.size),
            "image_sha256": image_digest(image),
            "candidates": [candidate for _, candidate in ranked],
        }
        info["views"].append(view)
        if not ranked:
            info["reason"] = "No product found. Point inside the product or supply a mask"
        elif ranked[selected][1]["clipped"]:
            info["reason"] = "The selected object touches the frame edge. Show the whole product"
        elif not detector and ranked[selected][0].score < 0.72:
            info["reason"] = "Low mask quality at this point. Use a description or a mask"
        elif detector and len(ranked) > 1 and ranked[0][0].score - ranked[1][0].score < 0.12:
            info["reason"] = "Multiple plausible masks. Select a point or supply a mask"
        if "reason" in info:
            return [], info
        mask, boundary = _boundary(image, ranked[selected][0].mask)
        view.update(selected=selected, boundary=boundary)
        name = f"mask-{index:02d}.png"
        Image.fromarray(mask).convert("L").save(root / name)
        view.update(mask=name, sha256=_digest((root / name).read_bytes()))
        masks.append(mask)
    return masks, info

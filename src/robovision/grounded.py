"""Text-conditioned detection and one shared SAM image encoding per frame."""

import numpy as np

from .recognition import model_args
from .segment import Instance

DETECTOR = "IDEA-Research/grounding-dino-tiny"
DETECTOR_REV = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
MASKER = "Zigeng/SlimSAM-uniform-77"
MASKER_REV = "79c09c1ce6b4ae51f00634ed171d9b8e888f6911"

SHARED_LABELS = (
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "orange",
    "chair",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "toaster",
    "oven",
    "refrigerator",
    "book",
    "scissors",
)


DEFAULT_LABELS = (
    "box",
    "bottle",
    "can",
    "jar",
    "carton",
    "bag",
    "cup",
    "mug",
    "bowl",
    "plate",
    "fruit",
    "vegetable",
    "utensil",
    "kitchen tool",
    "hand tool",
    "power tool",
    "toy",
    "book",
    "pen",
    "cell phone",
    "keyboard",
    "mouse",
    "laptop",
    "monitor",
    "fan",
    "lamp",
    "microwave",
    "toaster",
    "refrigerator",
    "chair",
    "table",
)


def vocabulary(labels):
    if isinstance(labels, str):
        raise ValueError("Provide a sequence of object labels")
    names = tuple(dict.fromkeys(" ".join(s.lower().split()) for s in labels))
    if not names or any(not s or any(c in s for c in ".?![]") for s in names):
        raise ValueError("Use nonempty object names without sentence delimiters")
    return names


def suppress(instances, overlap=0.65, *, priority=()):
    """Keep distinct masks even when their enclosing rectangles overlap."""
    kept = [(i, i.mask.sum()) for i in priority]
    for item in sorted(instances, key=lambda x: -x.score):
        area = item.mask.sum()
        for other, size in kept:
            common = np.count_nonzero(item.mask & other.mask)
            if common > overlap * (area + size - common):
                break
        else:
            kept.append((item, area))
    return [item for item, _ in kept]


def combine(known, prompted, labels):
    """Prefer vocabulary-matched COCO masks without comparing uncalibrated scores."""
    preferred = suppress([it for it in known if it.label in labels])
    return suppress(prompted, overlap=0.50, priority=preferred)


def consensus(known, prompted):
    """Require agreement on the label and at least half mask IoU, once per instance."""
    from scipy.optimize import linear_sum_assignment

    if not known or not prompted:
        return []
    scores = np.zeros((len(known), len(prompted)))
    for i, a in enumerate(known):
        for j, b in enumerate(prompted):
            if a.label != b.label:
                continue
            intersection = np.count_nonzero(a.mask & b.mask)
            union = np.count_nonzero(a.mask | b.mask)
            if intersection and intersection >= union * 0.5:
                scores[i, j] = np.sqrt(a.score * b.score) * intersection / union
    # Prefer the largest one-to-one set, then the strongest joint evidence.
    cost = np.where(scores > 0, 1 + scores / (1 + min(scores.shape)), 0)
    rows, cols = linear_sum_assignment(cost, maximize=True)
    return suppress(
        [
            Instance(prompted[j].label, float(scores[i, j]), prompted[j].mask)
            for i, j in zip(rows, cols, strict=True)
            if scores[i, j] > 0
        ],
        overlap=0.50,
    )


class Grounded:
    def __init__(self, labels, device, detector_dir, sam_dir):
        self.labels = vocabulary(DEFAULT_LABELS if labels is None else labels)
        try:
            from transformers import (
                AutoModelForZeroShotObjectDetection,
                AutoProcessor,
                SamModel,
                SamProcessor,
            )
        except ImportError as exc:
            raise ImportError("Install robovision[vision] for grounded segmentation") from exc
        self.device = device
        name, options = model_args(detector_dir, DETECTOR, DETECTOR_REV)
        self.processor = AutoProcessor.from_pretrained(name, use_fast=False, **options)
        self.prompt, self.spans = self._tokenize(self.labels)
        self.detector = (
            AutoModelForZeroShotObjectDetection.from_pretrained(name, **options).eval().to(device)
        )
        name, options = model_args(sam_dir, MASKER, MASKER_REV)
        self.sam_processor = SamProcessor.from_pretrained(name, use_fast=False, **options)
        self.sam = SamModel.from_pretrained(name, **options).eval().to(device)

    def _tokenize(self, labels):
        prompt = ". ".join(labels) + "."
        tokens = self.processor.tokenizer(prompt)["input_ids"]
        if len(tokens) > 256:
            raise ValueError("Use fewer labels to fit the 256-token prompt limit")
        # Each query scores tokens, not classes. Ignore special tokens and periods.
        stop = self.processor.tokenizer.convert_tokens_to_ids(".")
        spans = []
        start = 1
        for i, token in enumerate(tokens):
            if token == stop:
                spans.append((start, i))
                start = i + 1
        if len(spans) != len(labels) or any(a >= b for a, b in spans):
            raise ValueError("Each label must tokenize as one phrase")
        return prompt, spans

    def __call__(self, rgb, alpha, threshold, min_area, *, labels=None):
        if labels is None:
            labels, prompt, spans = self.labels, self.prompt, self.spans
        else:
            labels = vocabulary(labels)
            prompt, spans = self._tokenize(labels)
        import torch
        from torchvision.ops import box_convert, clip_boxes_to_image, nms

        h, w = alpha.shape
        with torch.inference_mode():
            batch = self.processor(images=rgb, text=prompt, return_tensors="pt").to(self.device)
            result = self.detector(**batch)
            logits = result.logits[0].sigmoid()
            scores, indices = torch.stack([logits[:, a:b].amax(1) for a, b in spans], dim=1).max(1)
            boxes = box_convert(result.pred_boxes[0], "cxcywh", "xyxy")
            boxes = clip_boxes_to_image(boxes * boxes.new_tensor([w, h, w, h]), (h, w))
            keep = (scores >= threshold) & ((boxes[:, 2:] - boxes[:, :2]).amin(1) >= 1)
            boxes, scores, indices = boxes[keep], scores[keep], indices[keep]
            if not len(boxes):
                return []
            keep = nms(boxes, scores, 0.8)[:64]
            proposals = boxes[keep].tolist()
            batch = self.sam_processor(images=rgb, input_boxes=[proposals], return_tensors="pt")
            outputs = self.sam(
                pixel_values=batch.pixel_values.to(self.device),
                input_boxes=batch.input_boxes.to(self.device),
                multimask_output=False,
            )
            # Bound temporary full-resolution logits and transfer only binary masks.
            chunk = max(1, min(16, 16_000_000 // (h * w)))
            masks = []
            for part in outputs.pred_masks.split(chunk, dim=1):
                binary = self.sam_processor.image_processor.post_process_masks(
                    part, batch.original_sizes, batch.reshaped_input_sizes
                )[0][:, 0]
                masks.extend(binary.cpu().numpy() & alpha)
            return suppress(
                [
                    Instance(labels[i], score, mask)
                    for i, score, mask in zip(
                        indices[keep].tolist(), scores[keep].tolist(), masks, strict=True
                    )
                    if mask.sum() >= min_area
                ]
            )

"""Optional image/text recognition, including non-catalog candidates."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import roboassets as ra
from PIL import Image

from .image import isolate

CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REV = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
# Distractors reduce forced matches. Applications can extend this vocabulary.
OTHER = (
    "banana",
    "apple",
    "orange",
    "tennis racket",
    "umbrella",
    "backpack",
    "computer mouse",
    "wall clock",
    "person",
    "dog",
    "cat",
    "book",
    "bowl",
    "plate",
    "chair",
    "table",
    "desk",
    "shoe",
    "couch",
    "vase",
    "remote control",
    "monitor",
    "pen",
    "pencil",
    "suitcase",
    "wine glass",
    "can",
    "box",
    "television",
    "plant",
    "bed",
    "bag",
    "toy",
    "wall",
    "floor",
    "ceiling",
    "clutter",
)
DESCRIPTIONS = {
    "dinner_fork": "fork",
    "smartphone": "cell phone",
    "keyboard": "computer keyboard",
    "microwave": "microwave oven",
    "slot_toaster": "toaster",
    "mug": "coffee mug",
    "cooling_fan": "electric desk fan",
    "faucet": "sink faucet",
    "striped_tee": "striped t-shirt",
}


def model_args(path, identifier, revision):
    if path is None:
        return identifier, {"revision": revision}
    if not Path(path).is_dir():
        raise ValueError("Expected an existing local model directory")
    return str(path), {"local_files_only": True}


@dataclass(frozen=True)
class Prediction:
    label: str
    reference: str | None
    similarity: float


def object_prompt(label):
    return DESCRIPTIONS.get(label, label.replace("_", " "))


def object_vocabulary(labels, *, limit=4096):
    """Validate user-supplied object prompts before loading a model."""
    if isinstance(labels, str):
        raise ValueError("Provide a sequence of object names")
    entries = tuple(labels)
    if not 2 <= len(entries) <= limit or any(
        not isinstance(s, str) or not s.isprintable() or not 1 <= len(s.strip()) <= 80
        for s in entries
    ):
        raise ValueError(f"Provide 2 to {limit} object names of 1 to 80 printable characters each")
    names = tuple(" ".join(s.split()) for s in entries)
    if len({object_prompt(s).casefold() for s in names}) != len(names):
        raise ValueError("Choose distinct object names")
    return names


OBJECT_PROMPTS = ("a photo of a {}.", "a close-up photo of the {} on a table.")


class ClipEncoder:
    """Shared normalized image and text encoders for local retrieval."""

    def __init__(self, *, device="cpu", model_dir=None):
        try:
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise ImportError("Install robovision[vision] for CLIP recognition") from exc
        name, args = model_args(model_dir, CLIP_ID, CLIP_REV)
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(name, use_fast=False, **args)
        self.model = CLIPModel.from_pretrained(name, **args).eval().to(device)

    def encode_text(self, labels, prompts=OBJECT_PROMPTS):
        import torch

        names = [object_prompt(label) for label in labels]
        with torch.inference_mode():
            features = []
            for prompt in prompts:
                chunks = []
                for start in range(0, len(names), 64):
                    batch = self.processor(
                        text=[prompt.format(n) for n in names[start : start + 64]],
                        padding=True,
                        truncation=True,
                        return_tensors="pt",
                    ).to(self.device)
                    chunks.append(self.model.get_text_features(**batch))
                features.append(torch.nn.functional.normalize(torch.cat(chunks), dim=1))
            return torch.nn.functional.normalize(torch.stack(features).mean(0), dim=1)

    def encode_images(self, subjects):
        import torch

        batch = []
        for s in subjects:
            tile = s.square()
            canvas = Image.new("RGB", (250, 250), (227, 227, 227))
            canvas.paste(tile, (13, 13), tile)
            batch.append(canvas)
        if not batch:
            return []
        with torch.inference_mode():
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            return torch.nn.functional.normalize(self.model.get_image_features(**inputs), dim=1)


class Recognizer(ClipEncoder):
    """Rank reference names and competing free-text labels by CLIP cosine similarity."""

    def __init__(
        self, *, device="cpu", model_dir=None, extra_labels=(), vocabulary=None, object_labels=None
    ):
        if object_labels is not None:
            if extra_labels or vocabulary is not None:
                raise ValueError("Choose object labels, extra candidates or a material vocabulary")
            object_labels = object_vocabulary(object_labels, limit=8192)
        super().__init__(device=device, model_dir=model_dir)
        self.labels = tuple(dict.fromkeys([*sorted(ra.REFERENCES), *OTHER, *extra_labels]))
        prompts = OBJECT_PROMPTS
        if object_labels is not None:
            self.labels = object_labels
        elif vocabulary is not None:
            self.labels = tuple(vocabulary)
            prompts = ("a photo of an object made of {}.", "a close-up of a {} surface.")
        self.text = self.encode_text(self.labels, prompts)

    def rank(self, image, *, mask=None, limit=5):
        return self.rank_batch([isolate(image, mask)], limit=limit)[0]

    def rank_batch(self, subjects, *, limit=5):
        import torch

        if limit < 1:
            raise ValueError("Use a positive result count")
        vectors = self.encode_images(subjects)
        if not len(vectors):
            return []
        with torch.inference_mode():
            scores = (vectors @ self.text.T).cpu().numpy()
        results = []
        for row in scores:
            hits = []
            for idx in np.argsort(-row, kind="stable")[:limit]:
                name = self.labels[idx]
                hits.append(
                    Prediction(name, name if name in ra.REFERENCES else None, float(row[idx]))
                )
            results.append(hits)
        return results


def propose(predictions, *, minimum=0.26, margin=0.02):
    """Conservative masked-crop fallback. Do not reinterpret cosine as probability."""
    if not 0 <= minimum <= 1 or not 0 <= margin <= 2:
        raise ValueError("Invalid CLIP score thresholds")
    if len(predictions) < 2:
        return None
    first, second = predictions[:2]
    if first.similarity >= minimum and first.similarity - second.similarity >= margin:
        return first.reference
    return None

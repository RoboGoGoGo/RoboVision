"""Lazy optional PyTorch backend. No imports or downloads in shape mode."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

WEIGHTS = "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth"
SHA256 = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"


def checkpoint(url, digest):
    import torch

    cache = Path(torch.hub.get_dir()) / "checkpoints"
    cache.mkdir(parents=True, exist_ok=True)
    weights = cache / url.split("/")[-1]
    if not weights.exists():
        with TemporaryDirectory(dir=cache) as d:
            tmp = Path(d) / weights.name
            torch.hub.download_url_to_file(url, str(tmp), hash_prefix=digest)
            tmp.replace(weights)
    if sha256(weights.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected weights checksum for {weights.name}")
    return weights


class MobileNet:
    def __init__(self, device):
        try:
            import torch
            from torchvision.models import mobilenet_v3_small
        except ImportError as exc:
            raise ImportError("Install robovision[ml] for MobileNet recognition") from exc
        weights = checkpoint(WEIGHTS, SHA256)
        model = mobilenet_v3_small(weights=None)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model.classifier = torch.nn.Identity()
        self.model = model.eval().to(device)
        self.device = device

    def __call__(self, squares):
        import torch

        images = []
        for square in squares:
            bg = Image.new("RGB", (256, 256), (237, 237, 237))
            bg.paste(square, (16, 16), square)
            images.append(np.asarray(bg.resize((224, 224))))
        with torch.inference_mode():
            x = torch.from_numpy(np.stack(images)).to(self.device) / 255.0
            x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor([0.229, 0.224, 0.225])
            return (
                torch.nn.functional.normalize(self.model(x.permute(0, 3, 1, 2)), dim=1)
                .cpu()
                .numpy()
            )

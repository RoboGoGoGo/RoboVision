"""Train a room decoder on the training fold only. The final epoch is fixed in advance."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .real_model import SceneDecoder, loss, targets
from .scans import validate


def cached(dataset, cache, row):
    with np.load(dataset / (row["video"] + ".npz")) as scan:
        visual = torch.load(cache / (row["video"] + ".pt"), map_location="cpu", weights_only=True)
        if scan["source"].tolist() != visual["frames"]:
            raise ValueError("Cached features do not match RGB frame IDs")
        # Drop the first sample uniformly because of initial depth transients.
        return (
            visual["features"][1:],
            visual["depth"][1:],
            torch.from_numpy(np.stack([targets(ids) for ids in scan["ids"][1:]])),
            torch.from_numpy(scan["depth"][1:]),
            torch.from_numpy(scan["rear"][1:]),
        )


def index(dataset, cache):
    meta = json.loads((cache / "index.json").read_text())
    validate(meta["scans"])
    if meta["scans"] != json.loads((dataset / "index.json").read_text()):
        raise ValueError("Cached features and scans differ")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("Epochs and batch size must be positive")
    meta = index(args.dataset, args.cache)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    model = SceneDecoder().to(device)
    training = [row for row in meta["scans"] if row["fold"] == "Training"]
    data = [cached(args.dataset, args.cache, row) for row in training]
    features, base, masks, depth, rear = [torch.cat(x).to(device) for x in zip(*data, strict=True)]
    del data
    n = len(features)
    if not n:
        raise ValueError("Need more than one source frame per scan")
    print(
        n,
        "training images",
        sum(p.numel() for p in model.parameters()),
        "trainable parameters",
        flush=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00002)
    config = {"seed": args.seed, "batch": args.batch, "epochs": args.epochs, "samples": n}
    for epoch in range(1, args.epochs + 1):
        total = 0
        for ids in torch.randperm(n, device=device).split(args.batch):
            opt.zero_grad(set_to_none=True)
            x, b, m, d, h = (part[ids] for part in (features, base, masks, depth, rear))
            if torch.rand(()) < 0.5:
                x, b, m, d, h = (t.flip(-1) for t in (x, b, m, d, h))
            value = loss(model(x, b), m, d, h)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += value.detach() * len(ids)
        schedule.step()
        print(epoch, round(float(total / n), 5), flush=True)
        torch.save(
            {
                "model": model.state_dict(),
                "epoch": epoch,
                "config": config,
                "encoder": meta["encoder"],
                "training": training,
            },
            args.output / "latest.tmp",
        )
        (args.output / "latest.tmp").replace(args.output / "model.pt")


if __name__ == "__main__":
    main()

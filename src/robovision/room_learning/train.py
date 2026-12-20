"""Train the image-to-volume transformer locally, with no pretrained parameters."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .camera import RES, render
from .model import RoomModel
from .rooms import MAX_OBJECTS, POSITIONS, SHAPE, sample


def dataset(start, n, device):
    images = np.empty((n, RES, RES, 3), np.uint8)
    indices, kinds, colors = np.zeros((3, n, MAX_OBJECTS), np.int64)
    solids = np.zeros((n, MAX_OBJECTS, *SHAPE), bool)
    for i in range(n):
        room = sample(i + start)
        count = len(room.kinds)
        images[i] = render(room)[0]
        indices[i, :count] = [POSITIONS.index(tuple(p)) for p in room.positions]
        kinds[i, :count] = room.kinds
        colors[i, :count] = room.colors
        solids[i, :count] = room.solids
        if (i + 1) % 1024 == 0:
            print("rendered", i + 1, flush=True)
    return [torch.from_numpy(a).to(device) for a in (images, indices, kinds, colors, solids)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.samples) < 1:
        parser.error("Epochs, batch size and sample count must be positive.")
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), output=str(args.output))
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = RoomModel().to(device)
    print(sum(p.numel() for p in model.parameters()), "parameters", flush=True)
    start = time.monotonic()
    data = dataset(0, args.samples, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        0.002,
        epochs=args.epochs,
        steps_per_epoch=(args.samples + args.batch - 1) // args.batch,
        pct_start=0.1
        if args.epochs * ((args.samples + args.batch - 1) // args.batch) > 10
        else 0.0,
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0
        for index in torch.randperm(args.samples, device=device).split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model.loss(*(part[index] for part in data))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            total += loss.detach() * len(index)
        print(
            epoch,
            round(float(total / args.samples), 5),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        torch.save(
            {"model": model.state_dict(), "config": config, "epoch": epoch},
            args.output / "latest.tmp",
        )
        (args.output / "latest.tmp").replace(args.output / "model.pt")


if __name__ == "__main__":
    main()

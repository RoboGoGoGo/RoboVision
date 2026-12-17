"""Train a small occupancy predictor on procedural solids and simulated visual hulls."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from robovision.completion import network, normalize


def sample(n, device):
    def rand(*dims):
        return torch.rand(n, *dims, device=device)

    axis = torch.linspace(-1, 1, 32, device=device)
    x, y, z = torch.meshgrid(axis, axis, axis, indexing="ij")
    angle = rand(1, 1, 1) * np.pi
    a = (x * angle.cos() + y * angle.sin()) / (0.32 + 0.39 * rand(1, 1, 1))
    b = (-x * angle.sin() + y * angle.cos()) / (0.21 + 0.42 * rand(1, 1, 1))
    c = z / (0.28 + 0.50 * rand(1, 1, 1))
    kind = (rand(1, 1, 1) * 8).long()
    box = (a.abs() < 1) & (b.abs() < 1) & (c.abs() < 1)
    radial = a * a + b * b
    cylinder = (radial < 1) & (c.abs() < 1)
    solids = [
        box,
        cylinder,
        radial + c * c < 1,
        box & ((a.abs() > 0.49) | (c > 0.2)),
        cylinder & (radial > 0.28),
        box & ((b.abs() > 0.45) | (a < 0)),
        box & (c < 0.35 - 0.65 * a),
        cylinder & (radial < 0.7 - 0.3 * c),
    ]
    truth = torch.zeros_like(box)
    for i, solid in enumerate(solids):
        truth |= (kind == i) & solid
    # Several oblique orthographic cameras with a random angular spread.
    start = rand(1, 1, 1) * 2 * np.pi
    spread = 0.12 + rand(1, 1, 1) ** 2 * 2.8
    hull = torch.ones_like(truth)
    seen = torch.zeros_like(truth)
    for i in range(4):
        yaw = start + spread * (i / 3 - 0.5)
        tilt = 0.08 + rand(1, 1, 1) * 1.1
        u = x * yaw.cos() + y * yaw.sin()
        v = z * tilt.cos() + (x * yaw.sin() - y * yaw.cos()) * tilt.sin()
        indices = ((u * 14 + 24).long() * 48 + (v * 14 + 24).long()).flatten(1)
        image = torch.zeros((n, 48 * 48), device=device)
        image.scatter_reduce_(1, indices, truth.flatten(1).float(), "amax")
        dilated = F.max_pool2d(image.reshape(n, 1, 48, 48), 3, 1, 1).flatten(1)
        mask = torch.where(rand(1) < 0.18, dilated, image)
        hull &= mask.gather(1, indices).reshape_as(hull).bool()
        if i == 0:
            seen = hull.clone()
    # Bound hidden extent, as in the metric reconstruction stage.
    pad = 3 + int(torch.randint(0, 6, ()).item())
    bound = F.max_pool3d(
        truth[:, None].float(), kernel_size=(1, 1, pad * 2 + 1), stride=1, padding=(0, 0, pad)
    )
    for axis_id in (2, 3):
        bound = bound.transpose(axis_id, 4)
        bound = F.max_pool3d(bound, (1, 1, pad * 2 + 1), 1, (0, 0, pad)).transpose(axis_id, 4)
    hull = torch.where(rand(1, 1, 1) < 0.08, seen, hull)
    inputs, coords, _ = normalize(hull[:, None].float() * bound)
    target = F.grid_sample(truth[:, None].float(), coords, mode="nearest", align_corners=False)
    return inputs, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=1800)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".npz":
        raise ValueError("Use a new .npz path")
    torch.manual_seed(733)
    model = network().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=0.0002)
    for step in range(args.steps):
        x, y = sample(12, args.device)
        optimizer.zero_grad()
        with torch.autocast("cuda", enabled=args.device.startswith("cuda"), dtype=torch.bfloat16):
            z = model(x)
            loss = (x * F.binary_cross_entropy_with_logits(z, y, reduction="none")).sum() / x.sum()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 100 == 0:
            print(step, loss.item(), flush=True)
    model.eval()
    rng = []
    torch.manual_seed(8374)
    with torch.no_grad():
        for _ in range(16):
            x, y = sample(16, args.device)
            pred = (model(x) > 0) * x
            rng.append(
                torch.stack(
                    [
                        ((a * y).sum((1, 2, 3, 4)) / ((a + y) > 0).sum((1, 2, 3, 4)))
                        for a in (x, pred)
                    ],
                    1,
                )
            )
    print("mean synthetic occupancy IoU before and after", torch.cat(rng).mean(0).tolist())
    np.savez_compressed(
        args.output, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    )


if __name__ == "__main__":
    main()

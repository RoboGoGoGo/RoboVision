"""Predict visible object surfaces from RGB alone. Never fill meshes using the test scan."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from .features import encode, encoder, fingerprint
from .real_model import SceneDecoder, instances
from .scans import H, S, W

# A fixed pinhole approximation for the 4:3 training cameras, in pixels.
FOCAL = 212.0


def surface_scene(rgb, z, labels):
    import trimesh

    image = Image.fromarray(rgb)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=image, metallicFactor=0, roughnessFactor=1, doubleSided=True
    )
    v, u = np.mgrid[:H, :W]
    xyz = (
        np.stack([(u + 0.5 - W / 2) / FOCAL, (H / 2 - v - 0.5) / FOCAL, -np.ones_like(u)], -1)
        * z[..., None]
    )
    uv = np.stack([(u + 0.5) / W, 1 - (v + 0.5) / H], -1)
    a = (v * W + u)[:-1, :-1].flatten()
    faces = np.vstack(
        [np.column_stack([a, a + W, a + 1]), np.column_stack([a + 1, a + W, a + W + 1])]
    )
    depth = z.ravel()[faces]
    # Reject triangles spanning a large discontinuity. Pixels on an instance
    # boundary share coordinates but each triangle belongs to one node only.
    keep = np.ptp(depth, axis=1) < 0.03 + 0.04 * depth.min(1)
    faces = faces[keep]
    votes = labels.ravel()[faces]
    owner = np.where(votes[:, 1] == votes[:, 2], votes[:, 1], votes[:, 0])
    scene = trimesh.Scene()
    for i in np.unique(owner):
        idx, tri = np.unique(faces[owner == i].flatten(), return_inverse=True)
        points = xyz.reshape(-1, 3)[idx]
        center = points.mean(0)
        name = f"object-{i:02d}" if i else "background"
        mesh = trimesh.Trimesh(
            vertices=points - center,
            faces=tri.reshape(-1, 3),
            process=False,
            visual=trimesh.visual.TextureVisuals(uv=uv.reshape(-1, 2)[idx], material=material),
        )
        scene.add_geometry(
            mesh,
            node_name=name,
            geom_name=name,
            transform=trimesh.transformations.translation_matrix(center),
        )

    def unlit(tree):
        tree.setdefault("extensionsUsed", []).append("KHR_materials_unlit")
        for item in tree["materials"]:
            item.setdefault("extensions", {})["KHR_materials_unlit"] = {}

    return trimesh.exchange.gltf.export_glb(scene, tree_postprocessor=unlit)


@torch.no_grad()
def reconstruct(net, decoder, image, output):
    rgb = np.array(
        ImageOps.exif_transpose(image).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    )
    x = torch.from_numpy(rgb).unsqueeze(0).to(next(net.parameters()).device)
    features, base = encode(net, x)
    score, masks, z, rear = decoder(features, base)
    ids = instances(score, masks)[0].cpu().numpy().astype(np.uint8)
    ratio = z / base[:, 0, S // 2 :: S, S // 2 :: S]
    depth = (
        (base * F.interpolate(ratio[:, None], (H, W), mode="bilinear", align_corners=False))[0, 0]
        .cpu()
        .numpy()
    )
    labels = ids.repeat(S, 0).repeat(S, 1)
    glb = surface_scene(rgb, depth, labels)
    output.mkdir(parents=True, exist_ok=False)
    (output / "surfaces.glb").write_bytes(glb)
    Image.fromarray(rgb).save(output / "input.png")
    Image.fromarray(labels).save(output / "instances.png")
    np.savez(output / "depth.npz", front_m=depth, second_m=rear[0].cpu().numpy())
    return int(len(np.unique(ids[ids > 0])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("backbone", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--three", type=Path, help="Studio node_modules/three to generate a local comparison viewer"
    )
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if fingerprint(args.backbone) != state["encoder"]:
        raise ValueError("Backbone does not match training")
    net = encoder(args.backbone, args.device)
    decoder = SceneDecoder().to(args.device).eval()
    decoder.load_state_dict(state["model"])
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for i, path in enumerate(args.images):
        with Image.open(path) as image:
            count = reconstruct(net, decoder, image, args.output / str(i))
        print(path.name, count, flush=True)
        results.append({"input": path.name, "objects": count})
    (args.output / "index.json").write_text(json.dumps(results, indent=2))
    if args.three:
        from .page import comparison

        comparison(args.output, args.three)


if __name__ == "__main__":
    main()

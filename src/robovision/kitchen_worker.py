"""Long-lived photo worker. Reuse models, never detections or camera estimates."""

import json
import sys
from pathlib import Path
from time import perf_counter

from .capture import capture
from .image import _read
from .kitchen import LABELS, recover_fixtures
from .monocular import IndoorDepth, estimate_depth
from .room_fit import detect_structure, merge_structure
from .scene_cli import save_result
from .search import Matcher
from .segment import Segmenter
from .validation import validate


def _compact(model):
    """Resize a private Grounded detector and its SAM image and prompt grids together."""
    import torch
    from torch.nn.functional import interpolate

    model.processor.image_processor.size = {"shortest_edge": 400, "longest_edge": 667}
    sam = model.sam
    vision = sam.vision_encoder
    # SlimSAM uses 16 px patches and 14-patch attention windows.
    side = 448
    grid = side // sam.config.vision_config.patch_size
    vision.patch_embed.image_size = (side, side)
    positions = interpolate(
        vision.pos_embed.detach().permute(0, 3, 1, 2),
        size=(grid, grid),
        mode="bicubic",
        align_corners=False,
    )
    vision.pos_embed = torch.nn.Parameter(positions.permute(0, 2, 3, 1), requires_grad=False)
    sam.prompt_encoder.input_image_size = side
    sam.prompt_encoder.image_embedding_size = (grid, grid)
    sam.config.prompt_encoder_config.image_embedding_size = grid
    processor = model.sam_processor
    processor.target_size = side
    processor.image_processor.size = {"longest_edge": side}
    processor.image_processor.pad_size = {"height": side, "width": side}


class KitchenWorker:
    """Process independent RGB images sequentially, keeping weights in memory."""

    def __init__(
        self,
        *,
        full=False,
        hybrid=True,
        projection=False,
        index=None,
        clip_dir=None,
        detector_dir=None,
        sam_dir=None,
        depth_dir=None,
        device="cpu",
    ):
        if clip_dir and not index:
            raise ValueError("CLIP requires a catalog index")
        self.full = full
        self.projection = projection
        self.detector = Segmenter(
            "hybrid" if full and hybrid else "grounded",
            labels=LABELS,
            device=device,
            detector_dir=detector_dir,
            sam_dir=sam_dir,
        )
        if not full:
            _compact(self.detector.model)
        self.depth = IndoorDepth(device=device, model_dir=depth_dir)
        self.matcher = (
            Matcher(index=index, clip_dir=clip_dir, device=device if clip_dir else "cpu")
            if index
            else None
        )

    @staticmethod
    def warm_physics():
        """Initialize the physics runtime once before accepting simulated jobs."""
        import roboassets as ra

        world = ra.make_world(
            [
                ra.Place("cup", ra.load("cup")),
                ra.Place("oven", ra.load("oven"), (1.0, 0.0, 0.0)),
            ]
        )
        world.step(steps=1)

    def detect(self, frame, structure=None):
        """Detect once so photo candidates share exactly the same masks."""
        if self.full:
            objects = self.detector(frame)
            objects = recover_fixtures(self.detector.model, frame, objects, None)
        else:
            # Allow weaker worktop detections to support otherwise floating objects.
            objects = [
                item
                for item in self.detector(frame, threshold=0.27)
                if item.score >= 0.30 or item.label == "countertop"
            ]
        if structure is None:
            structure = detect_structure(self.detector.model, frame)
        return merge_structure(objects, structure), structure

    def reconstruct(self, frame, *, camera=None, world=None):
        """Detect and assemble one independent PIL frame without publishing it."""
        objects, structure = self.detect(frame, world.structure if world is not None else None)
        detected = perf_counter()
        # A fixed camera keeps its first ground plane even if subsequent frames hide it.
        options = {}
        if camera is not None:
            options = {
                "intrinsics": camera.intrinsics,
                "room_yaw_rad": world.room_yaw if world is not None else None,
                "up": camera.up,
                "height": camera.height_m,
                "depth": estimate_depth(self.depth, frame, camera.intrinsics)
                * (world.depth_scale if world is not None else 1),
            }
        scene = capture(
            frame,
            kitchen=True,
            instances=objects,
            predictor=self.depth,
            matcher=self.matcher,
            **options,
        )
        if camera is not None:
            scene.evidence.update(depth="monocular", scale_source="estimated", height="fixed")
        self.floor_finish(scene, frame, structure)
        if world is not None and world.camera is None:
            world.structure = structure
        scene.evidence["pipeline"] = "full" if self.full else "fitted"
        return objects, scene, detected

    @staticmethod
    def floor_finish(scene, frame, structure):
        floor = next((o for o in structure if o.label == "floor" and o.score >= 0.38), None)
        if floor is not None:
            import numpy as np

            scene.evidence["floor_rgb"] = (
                np.median(np.asarray(frame.convert("RGB"))[floor.mask], axis=0).astype(int).tolist()
            )

    def process(self, image, output, *, steps=100):
        """Measure from opening the source through publication, excluding worker startup."""
        start = perf_counter()
        output = Path(output)
        if output.exists():
            raise ValueError("Use a new scene directory")
        frame = _read(image)
        objects, scene, detected = self.reconstruct(frame)
        assembled = perf_counter()
        report = validate(scene, steps=steps)
        validated = perf_counter()
        save_result(
            output,
            scene,
            report,
            frame,
            objects,
            record=True,
            started=start,
            projection=self.projection,
        )
        end = perf_counter()
        return {
            "output": str(output),
            "mode": scene.evidence["pipeline"],
            "detections": len(objects),
            "placed": len(objects) - len(scene.evidence["skipped"]),
            "ok": report["ok"],
            "steps": report["simulation"]["steps"],
            "seconds": round(end - start, 4),
            "stages_s": {
                "detect": round(detected - start, 4),
                "depth_and_placement": round(assembled - detected, 4),
                "validate": round(validated - assembled, 4),
                "publish": round(end - validated, 4),
            },
        }


def register(commands):
    cmd = commands.add_parser("kitchen", help="Process kitchen photos with one reusable worker")
    cmd.add_argument("images", nargs="+", help="Photo paths or - for one path per line on stdin")
    cmd.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Parent directory for scenes named after each input",
    )
    cmd.add_argument(
        "--full", action="store_true", help="Use the original hybrid detector and fixture recovery"
    )
    for name in ("index", "detector-dir", "sam-dir", "depth-dir", "clip-dir"):
        cmd.add_argument("--" + name, type=Path)
    cmd.add_argument(
        "--projection",
        action="store_true",
        help="Render a source-camera comparison PNG for Studio (requires RoboGraphics)",
    )
    cmd.add_argument("--steps", type=int, default=100)
    cmd.add_argument("--device", default="cpu")
    cmd.add_argument("--threads", type=int, default=8, help="CPU threads for PyTorch")


def run(images, output, *, steps, threads, **options):
    if threads < 1 or steps < 0:
        raise ValueError("Use positive threads and nonnegative steps")
    start = perf_counter()
    if options["device"] == "cpu":
        import torch

        torch.set_num_threads(threads)
    worker = KitchenWorker(**options)
    if steps:
        worker.warm_physics()
    print(json.dumps({"load_seconds": round(perf_counter() - start, 4)}), flush=True)
    failures = 0
    for source in images:
        for line in sys.stdin if source == "-" else [source]:
            path = Path(line.rstrip("\r\n"))
            try:
                if path.stem in {"", ".", ".."}:
                    raise ValueError("Supply a photo path")
                result = worker.process(path, output / path.stem, steps=steps)
            except (ValueError, OSError, RuntimeError) as exc:
                failures += 1
                result = {"image": str(path), "error": str(exc)}
            print(json.dumps(result), flush=True)
    if failures:
        raise SystemExit(1)

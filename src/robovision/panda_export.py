"""Local LeRobot v3 export of causal, successful Panda training trajectories."""

import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .lerobot import PANDA_SCHEMA, LeRobotSource, alignment_digest
from .panda_data import load_panda
from .recording import _digest, encode


def _features(contract, cameras):
    joints = contract["joints"]
    names = [f"{key}.{name}" for key in ("q", "v") for name in joints]
    names.extend(f"tcp.{axis}_m" for axis in "xyz")
    actions = contract["action"]
    features = {
        "observation.state": {"dtype": "float32", "shape": (len(names),), "names": names},
        "action": {"dtype": "float32", "shape": (len(actions),), "names": actions},
        "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    }
    for camera in cameras:
        features["observation.images." + camera["mount"]["name"]] = {
            "dtype": "video",
            "shape": (3, camera["height"], camera["width"]),
            "names": ["channels", "height", "width"],
        }
    return features


def _append(dataset, root, index, cameras, trajectory, instruction):
    states = np.concatenate([trajectory[k] for k in ("q", "v", "tcp")], axis=1).astype("f4")
    actions = trajectory["action"].astype("f4")
    rgb = trajectory["rgb"]
    for i, action in enumerate(actions):
        dataset.add_frame(
            {
                "task": instruction,
                "action": action,
                "observation.state": states[i],
                "next.done": np.array([i == len(actions) - 1]),
                **{name: rgb[i, j] for j, name in enumerate(cameras)},
            }
        )
    dataset.save_episode()
    # A separate successor keeps both the last valid command and the true
    # post-action observation without training a policy on a fabricated command.
    terminal = root / "robovision" / f"{index}.npz"
    np.savez_compressed(terminal, state=states[-1], rgb=rgb[-1])
    return {
        "rgb_sha256": _digest(rgb[:-1].tobytes()),
        "terminal_sha256": _digest(terminal.read_bytes()),
        "alignment_sha256": alignment_digest(index, instruction, states[:-1], actions),
    }


def _encoder(compression):
    from lerobot.configs.video import RGBEncoderConfig

    if compression == "yuv420p":
        return RGBEncoderConfig(vcodec="h264", g=12, crf=9, preset="fast")
    if compression != "rgb":
        raise ValueError("Expected rgb or yuv420p compression")

    class RGBLossless(RGBEncoderConfig):
        # The SDK's standard h264 name selects the subsampling YUV encoder.
        # Choose PyAV's RGB encoder explicitly and keep the SDK option checks.
        def resolve_vcodec(self):
            if self.vcodec != "libx264rgb" or not self.detect_available_encoders(self.vcodec):
                raise ValueError("Lossless export requires PyAV with libx264rgb")

    return RGBLossless(
        vcodec="libx264rgb",
        pix_fmt="rgb24",
        g=12,
        crf=0,
        preset="fast",
        extra_options={"threads": "2"},
    )


def export_panda_lerobot(sources, output, *, compression="rgb"):
    """Write only the successful training partition selected by RoboScenario."""
    from roboscenario import vla

    paths = [sources] if isinstance(sources, (str, Path)) else list(sources)
    paths = [Path(path).resolve() for path in paths]
    output = Path(output)
    if output.exists():
        raise ValueError("Use a new output directory")
    training = vla.TrainingSet(paths).summary()
    if not training["training_episodes"]:
        raise ValueError("No successful training episodes")
    docs = []
    for path, source in zip(paths, training["sources"], strict=True):
        doc, _ = load_panda(path)
        raw = (path / "manifest.json").read_bytes()
        if _digest(raw) != source["manifest_sha256"] or json.loads(raw) != doc:
            raise ValueError("Panda manifest changed during export")
        source["scan_sha256"] = doc["source_sha256"]
        docs.append(doc)

    contract = docs[0]["contract"]
    features = _features(contract, training["cameras"])
    cameras = [key for key in features if key.startswith("observation.images.")]
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise ImportError("Install robovision[panda-export] in a separate environment") from exc

    if compression == "yuv420p" and docs[0]["size"] % 2:
        raise ValueError("Use even camera dimensions for YUV 4:2:0")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "dataset"
        dataset = LeRobotDataset.create(
            "local/robovision-panda",
            training["control_hz"],
            features,
            root=root,
            robot_type=contract["robot"],
            streaming_encoding=True,
            video_backend="pyav",
            encoder_threads=2,
            rgb_encoder=_encoder(compression),
        )
        episodes = []
        try:
            (root / "robovision").mkdir()
            for j, (path, doc, source) in enumerate(
                zip(paths, docs, training["sources"], strict=True)
            ):
                for key in source["episodes"]:
                    row = doc["episodes"][key]
                    data = vla._trajectory(path, key, row, doc["size"], len(cameras))
                    hashes = _append(
                        dataset, root, len(episodes), cameras, data, row["instruction"]
                    )
                    episodes.append(
                        {
                            "source": j,
                            "key": key,
                            "trajectory_sha256": row["trajectory_sha256"],
                            **hashes,
                        }
                    )
        finally:
            dataset.finalize()
        metadata = {
            "schema": PANDA_SCHEMA,
            "lerobot_version": version("lerobot"),
            "contract": contract,
            "training": training,
            "episodes": episodes,
            "camera_keys": cameras,
            "compression": compression,
        }
        (root / "robovision" / "manifest.json").write_bytes(encode(metadata))
        saved = LeRobotSource(root)
        report = saved.summary()
        if report["frames"] != training["training_steps"] or report["episodes"] != len(episodes):
            raise ValueError("Exported training membership changed")
        for i in saved.episodes:
            episode = saved.episode(i)
            if compression == "rgb":
                # A full read verifies the synchronized RGB digest.
                for _ in episode.frames():
                    pass
        report["compression"] = compression
        if output.exists():
            raise FileExistsError(output)
        root.rename(output)
    return report

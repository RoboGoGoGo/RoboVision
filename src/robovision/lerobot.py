"""Stream synchronized robot observations from local LeRobot v3 Parquet and MP4 shards."""

import json
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .demonstration import _channels, export_demonstration
from .recording import Writer


def _parquet(path):
    try:
        from pyarrow.parquet import ParquetFile
    except ImportError as exc:
        raise ImportError("Install robovision[lerobot] to read Parquet recordings") from exc
    return ParquetFile(path)


def _index(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer index")
    return value


def _names(feature, key):
    shape = feature["shape"]
    if len(shape) != 1 or not _index(shape[0]):
        raise ValueError(f"Expected a flat {key} vector")
    names = feature.get("names")
    if isinstance(names, dict) and len(names) == 1:
        names = next(iter(names.values()))
    if names is None:
        names = [f"{key}[{i}]" for i in range(shape[0])]
    if _channels(names) != shape[0]:
        raise ValueError(f"Incorrect channel count for {key}")
    return tuple(names)


def _vectors(table, key, width):
    values = np.asarray(table[key].to_pylist())
    if values.shape != (len(table), width) or values.dtype.kind not in "fiu":
        raise ValueError(f"Expected numeric {key} vectors of width {width}")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite {key} values")
    return values


def _read_span(path, start, end):
    """Read only row groups overlapping this episode. A shard can start at a nonzero index."""
    import pyarrow as pa

    columns = [
        "index",
        "episode_index",
        "frame_index",
        "timestamp",
        "task_index",
        "action",
        "observation.state",
    ]
    with _parquet(path) as file:
        if "next.done" in file.schema_arrow.names:
            columns.append("next.done")
        if file.metadata.num_rows == 0:
            raise ValueError("Empty data shard")
        first = next(file.iter_batches(batch_size=1, columns=["index"]))[0][0].as_py()
        pos = _index(first)
        parts = []
        for i in range(file.num_row_groups):
            stop = pos + file.metadata.row_group(i).num_rows
            if start < stop and end > pos:
                begin = max(start, pos)
                parts.append(
                    file.read_row_group(i, columns=columns).slice(
                        begin - pos, min(stop, end) - begin
                    )
                )
            if stop >= end:
                break
            pos = stop
    if not parts or sum(map(len, parts)) != end - start:
        raise ValueError("Episode extends beyond the selected data shard")
    return pa.concat_tables(parts)


class LeRobotSource:
    """Index a local LeRobot v3 release without decoding video or importing model libraries."""

    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.info = json.loads(self._path("meta/info.json").read_bytes())
        version = self.info["codebase_version"]
        if not re.fullmatch(r"v3\.\d+", version):
            raise ValueError("Expected a LeRobot v3 release")
        self.fps = float(self.info["fps"])
        if not 0 < self.fps < np.inf:
            raise ValueError("Expected a positive frame rate")
        features = self.info["features"]
        self.action_names = _names(features["action"], "action")
        self.state_names = _names(features["observation.state"], "observation.state")
        self.cameras = tuple(
            k
            for k, v in features.items()
            if v["dtype"] == "video"
            and not v.get("video_info", v.get("info", {})).get("video.is_depth_map", False)
        )
        if not self.cameras or any(not re.fullmatch(r"[\w.-]+", k) for k in self.cameras):
            raise ValueError("Expected named RGB video cameras")
        self._tasks = {}
        with _parquet(self._path("meta/tasks.parquet")) as f:
            for row in f.read().to_pylist():
                label = row.get("task", row.get("__index_level_0__"))
                key = _index(row["task_index"])
                if key in self._tasks or not isinstance(label, str):
                    raise ValueError("Invalid or duplicate task metadata")
                self._tasks[key] = label.strip()
        episodes = {}
        columns = [
            "episode_index",
            "data/chunk_index",
            "data/file_index",
            "dataset_from_index",
            "dataset_to_index",
            "length",
            "tasks",
        ]
        for name in self.cameras:
            columns += [
                f"videos/{name}/{key}"
                for key in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
            ]
        for path in sorted(self._path("meta/episodes").glob("chunk-*/file-*.parquet")):
            with _parquet(self._path(path)) as f:
                for row in f.read(columns=columns).to_pylist():
                    key = _index(row["episode_index"])
                    start, stop = _index(row["dataset_from_index"]), _index(row["dataset_to_index"])
                    if (
                        key in episodes
                        or start >= stop
                        or stop - start != _index(row["length"])
                        or stop > _index(self.info["total_frames"])
                    ):
                        raise ValueError("Duplicate or inconsistent episode span")
                    episodes[key] = row
        if not episodes:
            raise ValueError("Missing episode metadata")
        previous = 0
        for row in sorted(episodes.values(), key=lambda row: row["dataset_from_index"]):
            if row["dataset_from_index"] < previous:
                raise ValueError("Overlapping episode spans")
            previous = row["dataset_to_index"]
        self._episodes = episodes
        self.episodes = tuple(sorted(episodes))
        self.labeled_episodes = tuple(
            i
            for i in self.episodes
            if len(episodes[i]["tasks"]) == 1 and episodes[i]["tasks"][0].strip()
        )

    def _path(self, relative):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Dataset path escapes its root")
        return path

    def _shard(self, row, camera=None):
        prefix = "data" if camera is None else f"videos/{camera}"
        template = self.info["data_path" if camera is None else "video_path"]
        if not re.fullmatch(
            r"(?:[\w./-]|\{(?:chunk_index|file_index)(?::0?[1-9]d)?\}|\{video_key\})+", template
        ):
            raise ValueError("Invalid shard path template")
        path = self._path(
            template.format(
                chunk_index=_index(row[prefix + "/chunk_index"]),
                file_index=_index(row[prefix + "/file_index"]),
                video_key=camera,
            )
        )
        if path.suffix != (".parquet" if camera is None else ".mp4") or not path.is_file():
            raise ValueError(f"Missing or unsupported {prefix} shard")
        return path

    def summary(self):
        return {
            "version": self.info["codebase_version"],
            "episodes": len(self.episodes),
            "single_instruction_episodes": len(self.labeled_episodes),
            "frames": sum(r["length"] for r in self._episodes.values()),
            "fps": self.fps,
            "cameras": self.cameras,
            "action_names": self.action_names,
            "state_names": self.state_names,
        }

    def episode(self, index):
        """Check Parquet rows and task identity before opening any RGB stream."""
        if _index(index) not in self._episodes:
            raise ValueError("Unknown episode index")
        return LeRobotEpisode(self, self._episodes[index])


class LeRobotEpisode:
    """One contiguous episode with state at t and the recorded command for t to t+1."""

    def __init__(self, source, row):
        self.source, self._row = source, row
        self.index = row["episode_index"]
        start, end = row["dataset_from_index"], row["dataset_to_index"]
        self.length = end - start
        table = _read_span(source._shard(row), start, end)
        expected = np.arange(self.length)
        for key, values in (
            ("index", expected + start),
            ("frame_index", expected),
            ("episode_index", np.full(self.length, self.index)),
        ):
            data = table[key].to_numpy()
            if data.dtype.kind not in "ui" or not np.array_equal(data, values):
                raise ValueError(f"Discontinuous or incorrect {key}")
        self.timestamps = table["timestamp"].to_numpy().astype(float)
        if not np.allclose(self.timestamps * source.fps, expected, atol=0.01, rtol=0):
            raise ValueError("Timestamps disagree with the episode frame rate")
        if "next.done" in table.column_names and np.any(table["next.done"].to_numpy()[:-1]):
            raise ValueError("An episode cannot contain an early terminal step")
        tasks = set(map(_index, table["task_index"].to_pylist()))
        if len(tasks) != 1 or not tasks <= source._tasks.keys():
            raise ValueError("Expected a single known task per episode")
        self.task_index = tasks.pop()
        self.instruction = source._tasks[self.task_index]
        if [s.strip() for s in row["tasks"]] != [self.instruction]:
            raise ValueError("Episode and frame task labels disagree")
        self.states = _vectors(table, "observation.state", len(source.state_names))
        self.actions = _vectors(table, "action", len(source.action_names))

    def _text(self, instruction):
        text = self.instruction if instruction is None else instruction
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "This episode has no instruction. Supply a verified instruction or omit the episode"
            )
        return text.strip()

    @contextmanager
    def _stream(self, camera):
        from .registration import _cv

        if camera not in self.source.cameras:
            raise ValueError(f"Unknown RGB camera {camera}")
        cv = _cv()
        fps = self.source.fps
        prefix = f"videos/{camera}/"
        start, end = (self._row[prefix + k + "_timestamp"] * fps for k in ("from", "to"))
        if (
            not 0 <= start < end < np.inf
            or abs(start - round(start)) > 0.01
            or abs(end - round(start) - self.length) > 0.01
        ):
            raise ValueError("Video timestamps disagree with the episode span")
        offset = round(start)
        path = self.source._shard(self._row, camera)
        cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
        try:
            if not cap.isOpened() or not np.isclose(cap.get(cv.CAP_PROP_FPS), fps, rtol=1e-4):
                raise ValueError("Cannot decode the selected video at its declared frame rate")
            if cap.get(cv.CAP_PROP_FRAME_COUNT) < offset + self.length:
                raise ValueError("Video shard is shorter than the episode")
            if offset and not cap.set(cv.CAP_PROP_POS_FRAMES, offset):
                raise ValueError("Cannot seek to the episode start")
            feature = self.source.info["features"][camera]
            shape = feature["shape"]
            if feature.get("names") in (
                ["channel", "height", "width"],
                ["channels", "height", "width"],
            ):
                shape = [*shape[1:], shape[0]]

            def read(i):
                ok, image = cap.read()
                if (
                    not ok
                    or list(image.shape) != shape
                    or cap.get(cv.CAP_PROP_POS_FRAMES) != offset + i + 1
                ):
                    raise ValueError("Missing or misaligned RGB frame")
                return cv.cvtColor(image, cv.COLOR_BGR2RGB)

            yield read
        finally:
            cap.release()

    def frames(self, *cameras):
        """Decode selected cameras in lockstep. The default includes all RGB views."""
        names = cameras or self.source.cameras
        if len(set(names)) != len(names):
            raise ValueError("Use distinct cameras")
        with ExitStack() as stack:
            readers = {name: stack.enter_context(self._stream(name)) for name in names}
            for i in range(self.length):
                frame = {key: read(i) for key, read in readers.items()}
                yield frame

    def training_windows(self, horizon=1, *, cameras=None, instruction=None):
        """Stream RGB and command chunks with an observed successor for every command."""
        if type(horizon) is not int or horizon < 1:
            raise ValueError("Choose a positive horizon in frame intervals")
        text = self._text(instruction)
        names = self.source.cameras if cameras is None else tuple(cameras)
        if not names or isinstance(cameras, str):
            raise ValueError("Provide a sequence of camera names")
        times = self.timestamps
        for i, images in enumerate(self.frames(*names)):
            if i + horizon >= len(times):
                break
            yield {
                "episode": self.index,
                "frame": i,
                "rgb": images[names[0]],
                "images": images,
                "instruction": text,
                "state": self.states[i].copy(),
                "actions": self.actions[i : i + horizon].copy(),
                "dt_s": np.diff(times[i : i + horizon + 1]),
            }

    def export(self, output, *, camera, controller, source, instruction=None):
        """Write one camera and aligned commands to a standalone RoboVision episode."""
        text = self._text(instruction)
        if (
            self.length < 2
            or source not in ("robot", "simulation")
            or not isinstance(controller, str)
            or not controller.strip()
        ):
            raise ValueError(
                "Specify a controller, robot or simulation source and at least two frames"
            )
        with TemporaryDirectory() as root:
            writer = Writer(root, "action")
            samples = []
            for i, images in enumerate(self.frames(camera)):
                writer.frame(i, images[camera])
                sample = {"frame": i, "state": self.states[i].tolist()}
                if i + 1 < self.length:
                    sample.update(next_frame=i + 1, actions=[self.actions[i].tolist()])
                samples.append(sample)
            writer.timing = [(t, self.source.fps) for t in self.timestamps]
            details = {
                "format": "lerobot",
                "version": self.source.info["codebase_version"],
                "camera": camera,
                "episode_index": self.index,
                "dataset_from_index": self._row["dataset_from_index"],
                "task_index": self.task_index,
                "instruction_source": "dataset" if instruction is None else "supplied",
            }
            result = writer.finish(entities={}, calibration={"source": details})
            controls = {
                "recording": result["recording"],
                "controller": controller,
                "source": source,
                "action_names": list(self.source.action_names),
                "state_names": list(self.source.state_names),
                "samples": samples,
            }
            return export_demonstration(root, output, instruction=text, controls=controls)


def convert_lerobot(
    directory,
    *,
    episode=None,
    output=None,
    camera=None,
    controller=None,
    source=None,
    instruction=None,
):
    dataset = LeRobotSource(directory)
    if episode is None and all(
        x is None for x in (output, camera, controller, source, instruction)
    ):
        return dataset.summary()
    if None in (episode, output, camera, controller, source):
        raise ValueError("Export requires --episode, --camera, --controller, --source and --output")
    return dataset.episode(episode).export(
        output, camera=camera, controller=controller, source=source, instruction=instruction
    )

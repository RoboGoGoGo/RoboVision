"""Index public video sources and download repeatable, size-limited local samples."""

import argparse
import base64
import csv
import hashlib
import json
import os
import re
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.error import URLError
from urllib.request import Request, urlopen

OBJECTRON = "https://storage.googleapis.com/objectron"
ARKIT = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/threedod"
DROID = "https://storage.googleapis.com/gresearch/robotics/droid/1.0.0"
CATEGORIES = ("bike", "book", "bottle", "camera", "cereal_box", "chair", "cup", "laptop", "shoe")
MIB = 1024**2


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


def document(path, data):
    write(path, (json.dumps(data, allow_nan=False, indent=2) + "\n").encode())


def retry(function, *args):
    for i in range(3):
        try:
            return function(*args)
        except (URLError, TimeoutError, ConnectionError):
            if i == 2:
                raise
            time.sleep(0.5 * 2**i)


def metadata(path, url):
    if not path.exists():

        def read():
            with urlopen(url, timeout=30) as response:
                data = response.read(8 * MIB + 1)
                if not 0 < len(data) <= 8 * MIB:
                    raise ValueError("Unexpected dataset index size")
                return data

        write(path, retry(read))
    return path.read_text(encoding="utf-8-sig")


def objectron_index(root):
    out = {}
    for category in CATEGORIES:
        for split in ("train", "test"):
            name = f"{category}_annotations_{split}"
            source = metadata(root / "objectron" / "index" / name, f"{OBJECTRON}/v1/index/{name}")
            ids = source.split()
            if (
                not ids
                or len(set(ids)) != len(ids)
                or not all(re.fullmatch(category + r"/batch-\d+/\d+", key) for key in ids)
            ):
                raise ValueError(f"Invalid {name} index")
            out[category, split] = ids
        if set(out[category, "train"]) & set(out[category, "test"]):
            raise ValueError(f"Overlapping Objectron splits for {category}")
    return out


def room_index(root):
    data = metadata(root / "arkitscenes" / "metadata.csv", ARKIT + "/metadata.csv")
    result = {"Training": [], "Validation": []}
    for row in csv.DictReader(data.splitlines()):
        key = row["video_id"]
        if not re.fullmatch(r"[0-9]+", key):
            raise ValueError("Unexpected ARKitScenes video ID")
        result[row["fold"]].append(key)
    return result


def robot_index(root):
    text = metadata(root / "droid" / "dataset_info.json", DROID + "/dataset_info.json")
    data = json.loads(text)
    if data["name"] != "r2d2_faceblur" or data["fileFormat"] != "tfrecord":
        raise ValueError("Expected the DROID 1.0.0 RLDS release")
    lengths = next(s["shardLengths"] for s in data["splits"] if s["name"] == "train")
    return [int(n) for n in lengths]


def sample(keys, count, seed):
    """Stable prefixes independent of file ordering, machine and Python version."""
    if count < 0 or count > len(keys):
        raise ValueError("Sample count outside the available split")
    return sorted(keys, key=lambda key: hashlib.sha256(f"{seed}/{key}".encode()).digest())[:count]


def checksum(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(MIB), b""):
            sha.update(block)
    return sha.hexdigest()


def masked_crc(data):
    try:
        import crc32c
    except ImportError as exc:
        raise ImportError("Install crc32c to verify DROID records") from exc
    value = crc32c.crc32c(data)
    return (((value >> 15) | (value << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def range_request(url, start, end):
    request = Request(url, headers={"Range": f"bytes={start}-{end}"})
    response = urlopen(request, timeout=60)
    if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
        f"bytes {start}-{end}/"
    ):
        response.close()
        raise ValueError("Server did not return the requested byte range")
    return response


def first_record(url):
    with range_request(url, 0, 11) as response:
        header = response.read(12)
        version = response.headers["x-goog-generation"]
    if len(header) != 12 or not version or not version.isdigit():
        raise ValueError("Incomplete or unversioned TFRecord")
    size, crc = struct.unpack("<QI", header)
    if masked_crc(header[:8]) != crc or not 0 < size <= 256 * MIB:
        raise ValueError("Invalid TFRecord header")
    return url + "?generation=" + version, size + 16


def verify_record(data):
    if len(data) < 16:
        raise ValueError("Short TFRecord")
    size, crc = struct.unpack_from("<QI", data)
    if (
        len(data) != size + 16
        or crc != masked_crc(data[:8])
        or masked_crc(data[12:-4]) != struct.unpack("<I", data[-4:])[0]
    ):
        raise ValueError("TFRecord checksum or size mismatch")
    return data[12:-4]


class Cache:
    """Stream to a temporary file, check publisher hashes when available and pin a local digest."""

    def __init__(self, root, budget):
        self.root = root
        self.remaining = budget
        self.lock = Lock()

    def reserve(self, size):
        with self.lock:
            if size > self.remaining:
                raise ValueError("Download budget exceeded. Verified files remain cached")
            self.remaining -= size

    def fetch(self, entry):
        relative, url, partial = entry
        path = self.root / relative
        receipt = path.with_name(path.name + ".json")
        if path.exists() and receipt.exists():
            row = json.loads(receipt.read_bytes())
            if (
                row["url"] == url
                and row["size"] == path.stat().st_size
                and row["sha256"] == checksum(path)
            ):
                return row
        path.parent.mkdir(exist_ok=True, parents=True)
        row = retry(self._download, path, url, partial)
        document(receipt, row)
        print(relative, row["size"], flush=True)
        return row

    def _download(self, path, url, partial):
        if partial:
            source, size = first_record(url)
            response = range_request(source, 0, size - 1)
        else:
            response = urlopen(url, timeout=90)
        with response:
            length = response.headers.get("Content-Length", "")
            if not length.isdigit() or not int(length) > 0:
                raise ValueError(f"Missing size for {url}")
            size = int(length)
            self.reserve(size)
            md5 = hashlib.md5(usedforsecurity=False)
            sha = hashlib.sha256()
            tmp = None
            try:
                with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                    tmp = Path(f.name)
                    for block in iter(lambda: response.read(MIB), b""):
                        if f.tell() + len(block) > size:
                            raise ValueError("Download exceeded expected size")
                        md5.update(block)
                        sha.update(block)
                        f.write(block)
                    if f.tell() != size:
                        raise ConnectionError("Incomplete download")
                if partial:
                    verify_record(tmp.read_bytes())
                else:
                    hashes = ",".join(response.headers.get_all("x-goog-hash", []))
                    expected = re.search(r"md5=([^, ]+)", hashes)
                    if expected and base64.b64decode(expected[1]) != md5.digest():
                        raise ValueError("Cloud Storage checksum mismatch")
                os.replace(tmp, path)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
        return {"url": url, "size": size, "sha256": sha.hexdigest(), "first_record": partial}


def plan(
    root, *, objects=0, rooms=0, demonstrations=0, seed=42, train=False, categories=CATEGORIES
):
    index = objectron_index(root)
    scans = room_index(root)
    lengths = robot_index(root)
    sizes = {
        "objectron": {
            split: sum(len(index[c, split]) for c in CATEGORIES) for split in ("train", "test")
        },
        "arkitscenes": {key: len(value) for key, value in scans.items()},
        "droid": {"shards": len(lengths), "episodes": sum(lengths)},
    }
    print(json.dumps(sizes), flush=True)
    document(root / "counts.json", sizes)
    jobs = []
    split = "train" if train else "test"
    for category in dict.fromkeys(categories):
        for key in sample(index[category, split], objects, seed):
            base = f"objectron/{split}/{key}"
            jobs.append(
                (base + "/annotation.pbdata", f"{OBJECTRON}/annotations/{key}.pbdata", False)
            )
            jobs.append((base + "/video.MOV", f"{OBJECTRON}/videos/{key}/video.MOV", False))
    fold = "Training" if train else "Validation"
    for key in sample(scans[fold], rooms, seed):
        jobs.append((f"arkitscenes/{fold}/{key}.zip", f"{ARKIT}/{fold}/{key}.zip", False))
    for shard in sample(range(len(lengths)), demonstrations, seed):
        name = f"r2d2_faceblur-train.tfrecord-{shard:05d}-of-{len(lengths):05d}"
        jobs.append((f"droid/train/{shard:05d}.tfrecord", DROID + "/" + name, True))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--objects", type=int, default=0, help="Objectron clips per category")
    parser.add_argument("--category", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    parser.add_argument(
        "--rooms", type=int, default=0, help="ARKitScenes 3D object detection scans"
    )
    parser.add_argument(
        "--demonstrations", type=int, default=0, help="First DROID episode of each sampled shard"
    )
    parser.add_argument(
        "--train", action="store_true", help="Use training splits for Objectron and ARKitScenes"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--max-gib",
        type=float,
        default=2,
        help="Maximum new payload GiB, excluding small metadata files",
    )
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or not 0 < args.max_gib < float("inf"):
        parser.error("Use 1 to 16 workers and a positive download budget")
    jobs = plan(
        args.root,
        objects=args.objects,
        rooms=args.rooms,
        demonstrations=args.demonstrations,
        seed=args.seed,
        train=args.train,
        categories=args.category,
    )
    if args.plan_only or not jobs:
        print(f"{len(jobs)} files planned")
        return
    cache = Cache(args.root, int(args.max_gib * 1024**3))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(cache.fetch, jobs))
    print(f"Verified {len(results)} files, {sum(r['size'] for r in results)} bytes")


if __name__ == "__main__":
    main()

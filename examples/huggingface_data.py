"""Read selected uCO3D previews and LeRobot DROID files directly from Hugging Face."""

import argparse
import hashlib
import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

from public_data import MIB, Cache, checksum, document, metadata, range_request, retry, sample

UCO3D = "56f6662a6aada86f8da7a6087330ba46e7e48dd3"
DROID = "87301a2d2e99340e2010c9ef0f1d8e780b08aaf9"
HUB = "https://huggingface.co"
PREVIEW = f"{HUB}/datasets/facebook/uco3d/resolve/{UCO3D}/examples.zip"
PREVIEW_BYTES = 9357019517


class RangedZip(io.RawIOBase):
    """Supply zipfile with the archive directory and one bounded member at a time."""

    def __init__(self, url, length, tail):
        self.url, self.length, self.tail = url, length, tail
        self.pos = self.start = 0
        self.block = b""

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        target = (0, self.pos, self.length)[whence] + offset
        if target < 0:
            raise OSError("Negative archive offset")
        self.pos = target
        return self.pos

    def read(self, count=-1):
        end = self.length if count < 0 else min(self.length, self.pos + count)
        if self.pos >= end:
            return b""
        if self.pos >= self.length - len(self.tail):
            buf, base = self.tail, self.length - len(self.tail)
        elif self.start <= self.pos and end <= self.start + len(self.block):
            buf, base = self.block, self.start
        else:
            raise ValueError("Requested bytes outside the selected archive member")
        data = buf[self.pos - base : end - base]
        self.pos = end
        return data

    def prime(self, info, cache):
        # The ZIP local header can differ from the central directory header.
        # Include space for its filename and ZIP64 extra fields.
        self.start = info.header_offset
        length = min(info.compress_size + 4096, self.length - self.start)
        self.block = read_range(self.url, self.start, length, cache)


def read_range(url, offset, size, cache):
    if not 0 < size <= 256 * MIB or offset < 0:
        raise ValueError("Invalid archive member size or offset")
    cache.reserve(size)
    with range_request(url, offset, offset + size - 1) as response:
        data = response.read(size + 1)
        if len(data) != size:
            raise ConnectionError("Truncated HTTP range")
        return data


def receive(path, source, size, open_stream, *, digest=None, git_oid=None):
    """Check cached bytes, stream to disk, verify and atomically publish."""
    if not 0 < size <= 512 * MIB:
        raise ValueError("Invalid object size")
    receipt = path.with_suffix(path.suffix + ".receipt.json")
    if path.is_file() and receipt.is_file() and path.stat().st_size == size:
        old = json.loads(receipt.read_bytes())
        if (
            old["source"] == source
            and checksum(path) == old["sha256"]
            and (digest is None or old["sha256"] == digest)
        ):
            return old
    path.parent.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False) if git_oid else None
    tmp = None
    try:
        with open_stream() as src, NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            for data in iter(lambda: src.read(MIB), b""):
                if f.tell() + len(data) > size:
                    raise ValueError("Response exceeded the expected file size")
                sha.update(data)
                if blob is not None:
                    blob.update(data)
                f.write(data)
            if f.tell() != size:
                raise ConnectionError("Truncated Hugging Face download")
        if digest and sha.hexdigest() != digest or blob is not None and blob.hexdigest() != git_oid:
            raise ValueError("Publisher digest mismatch")
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    row = {"source": source, "size": size, "sha256": sha.hexdigest()}
    document(receipt, row)
    print(path.name, size, flush=True)
    return row


def safe_name(name):
    if not re.fullmatch(r"[\w./-]+", name) or any(
        part in (".", "..", "") for part in name.split("/")
    ):
        raise ValueError("Unsafe dataset entry")
    return name


def uco3d(cache, count, classes, seed, workers, listing=False):
    tail = retry(read_range, PREVIEW, PREVIEW_BYTES - 256 * 1024, 256 * 1024, cache)
    with ZipFile(RangedZip(PREVIEW, PREVIEW_BYTES, tail)) as z:
        members = {s.filename: s for s in z.infolist()}
    prefixes = [key.rsplit("/", 1)[0] for key in members if key.endswith("/rgb_video.mp4")]
    by_class = {s.split("/")[-2]: s for s in prefixes}
    if len(prefixes) != 52 or len(by_class) != 52:
        raise ValueError("Unexpected uCO3D preview index")
    if listing:
        print(" ".join(sorted(by_class)))
        return []
    if classes:
        missing = set(classes) - by_class.keys()
        if missing:
            raise ValueError(f"Unknown preview categories {sorted(missing)}. See --list")
        categories = sorted(set(classes))
    else:
        categories = sample(by_class, count, seed)
    jobs = ["metadata.sqlite"]
    for key in categories:
        folder = by_class[key]
        jobs.extend(
            folder + "/" + filename
            for filename in ("rgb_video.mp4", "mask_video.mkv", "segmented_point_cloud.ply")
        )
        print("Selected", folder, flush=True)

    def fetch(name):
        reader = RangedZip(PREVIEW, PREVIEW_BYTES, tail)
        info = members[name]

        def open_member():
            reader.prime(info, cache)
            # ZIP verifies each decompressed member against its published CRC32.
            with ZipFile(reader) as z:
                return z.open(info)

        return retry(
            receive,
            cache.root / "uco3d" / safe_name(name),
            PREVIEW + "#" + name,
            info.file_size,
            open_member,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fetch, jobs))


def droid(cache, workers):
    url = f"{HUB}/api/datasets/lerobot/droid_100/tree/{DROID}?recursive=true"
    base = cache.root / "droid_100"
    items = json.loads(metadata(cache.root / f"droid-{DROID}.json", url))
    files = [
        r
        for r in items
        if r["type"] == "file" and r["path"].startswith(("meta/", "data/", "videos/"))
    ]
    if len(files) != 8:
        raise ValueError("Incomplete DROID 100 listing")

    def fetch(row):
        name = safe_name(row["path"])
        source = f"{HUB}/datasets/lerobot/droid_100/resolve/{DROID}/{name}"

        def open_stream():
            cache.reserve(row["size"])
            return urlopen(source, timeout=120)

        def download():
            args = {"digest": row["lfs"]["oid"]} if "lfs" in row else {"git_oid": row["oid"]}
            return receive(base / name, source, row["size"], open_stream, **args)

        return retry(download)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fetch, files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    choose = parser.add_mutually_exclusive_group()
    choose.add_argument("--list", action="store_true", help="List the 52 uCO3D examples")
    choose.add_argument("--category", nargs="+", help="Choose uCO3D categories by name")
    choose.add_argument("--uco3d", type=int, default=0, help="Number of uCO3D preview clips")
    parser.add_argument(
        "--droid", action="store_true", help="Fetch all synchronized DROID 100 streams"
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-gib", type=float, default=2)
    args = parser.parse_args()
    if not 1 <= args.workers <= 6 or not 0 < args.max_gib < float("inf"):
        parser.error("Choose 1 to 6 workers and a positive download budget")
    cache = Cache(args.root, int(args.max_gib * 1024**3))
    results = []
    if args.uco3d or args.category or args.list:
        results.extend(uco3d(cache, args.uco3d, args.category, args.seed, args.workers, args.list))
    elif not args.droid:
        parser.error("Specify --list, --category, --uco3d or --droid")
    if args.droid:
        results.extend(droid(cache, args.workers))
    if results:
        print(f"Verified {len(results)} files, {sum(r['size'] for r in results)} bytes")


if __name__ == "__main__":
    main()

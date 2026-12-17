"""Offline tests for the public video sampling tools."""

import io
import json
import struct
from email.message import Message
from pathlib import Path

import pytest


@pytest.fixture
def public(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import public_data

    return public_data


def test_sampling_and_indexes(public, tmp_path, monkeypatch):
    keys = list(range(25))
    assert public.sample(keys, 4, 42) == public.sample(keys[::-1], 8, 42)[:4]
    with pytest.raises(ValueError, match="count"):
        public.sample(keys, 26, 42)

    def index(_, url):
        if url.endswith("metadata.csv"):
            return "video_id,fold\n2,Training\n7,Validation\n"
        if url.endswith("dataset_info.json"):
            return json.dumps(
                {
                    "name": "r2d2_faceblur",
                    "fileFormat": "tfrecord",
                    "splits": [{"name": "train", "shardLengths": ["2", "3"]}],
                }
            )
        k, split = url.split("/")[-1].split("_annotations_")
        return k + "/batch-1/" + ("2" if split == "train" else "3")

    monkeypatch.setattr(public, "metadata", index)
    jobs = public.plan(tmp_path, objects=1, rooms=1, demonstrations=2, categories=["book"])
    assert len(jobs) == 5
    assert jobs[1][0] == "objectron/test/book/batch-1/3/video.MOV"
    assert jobs[2][0] == "arkitscenes/Validation/7.zip"
    assert jobs[3][2] and jobs[4][2]
    assert json.loads((tmp_path / "counts.json").read_bytes())["droid"]["episodes"] == 5
    monkeypatch.setattr(public, "metadata", lambda *_: "../../bad")
    with pytest.raises(ValueError, match="index"):
        public.objectron_index(tmp_path)


class Response(io.BytesIO):
    def __init__(self, body):
        super().__init__(body)
        self.headers = Message()
        self.headers["Content-Length"] = str(len(body))
        self.status = 200


def test_cache_budget_integrity_and_recovery(public, tmp_path, monkeypatch):
    def serve(*args, **kwargs):
        return Response(b"data")

    monkeypatch.setattr(public, "urlopen", serve)
    job = ("objects/1.mov", "https://example.org/movie", False)
    limited = public.Cache(tmp_path, 3)
    with pytest.raises(ValueError, match="budget"):
        limited.fetch(job)
    assert not (tmp_path / job[0]).exists()
    cache = public.Cache(tmp_path, 8)
    row = cache.fetch(job)
    assert row == cache.fetch(job) and cache.remaining == 4
    (tmp_path / job[0]).write_bytes(b"oops")
    assert row == cache.fetch(job) and cache.remaining == 0
    assert (tmp_path / job[0]).read_bytes() == b"data"
    with pytest.raises(ValueError, match="range"):
        public.range_request(job[1], 0, 3)


def test_tfrecord_validates_both_checksums(public):
    pytest.importorskip("crc32c")
    data = b"example"
    size = struct.pack("<Q", len(data))
    record = (
        size
        + struct.pack("<I", public.masked_crc(size))
        + data
        + struct.pack("<I", public.masked_crc(data))
    )
    assert public.verify_record(record) == data
    for index in (0, 8, 14, len(record) - 1):
        corrupt = bytearray(record)
        corrupt[index] ^= 1
        with pytest.raises(ValueError, match="checksum"):
            public.verify_record(corrupt)
    with pytest.raises(ValueError, match="Short"):
        public.verify_record(b"")


@pytest.fixture
def hub(public):
    import huggingface_data

    return huggingface_data


def test_ranged_zip_access(hub, tmp_path, monkeypatch):
    from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("home_décor/rgb.mp4", b"selected" * 1000, ZIP_DEFLATED)
        archive.writestr("unselected", b"extra" * 10000)
    payload = bytearray(data.getvalue())
    requests = []

    def request(url, start, end):
        requests.append((start, end))
        return io.BytesIO(payload[start : end + 1])

    monkeypatch.setattr(hub, "range_request", request)
    reader = hub.RangedZip("archive", len(payload), payload[-300:])
    cache = hub.Cache(tmp_path, 9000)
    with ZipFile(reader) as archive:
        entry = archive.getinfo(hub.safe_name("home_décor/rgb.mp4"))
        with pytest.raises(ValueError, match="outside"):
            archive.read(entry)
        reader.prime(entry, cache)
        assert archive.read(entry) == b"selected" * 1000
        assert requests == [(0, entry.compress_size + 4095)]
        entry.CRC ^= 1
        with pytest.raises(BadZipFile, match="CRC"):
            archive.read(entry)
        with pytest.raises(ValueError, match="budget"):
            hub.read_range("archive", 0, 5000, cache)
    for invalid in ("../out", "a//b", "/file", "a/./file", r"a\..\x", "a:b"):
        with pytest.raises(ValueError, match="Unsafe"):
            hub.safe_name(invalid)


def test_hub_cache_checks_publisher_and_local_digest(hub, tmp_path):
    import hashlib

    path = tmp_path / "item"
    payload = b"test"
    digest = hashlib.sha256(payload).hexdigest()
    oid = hashlib.sha1(b"blob 4\0test", usedforsecurity=False).hexdigest()
    opened = []

    def stream():
        opened.append(1)
        return io.BytesIO(payload)

    row = hub.receive(path, "url", 4, stream, git_oid=oid)
    assert row == {"source": "url", "size": 4, "sha256": digest}
    assert hub.receive(path, "url", 4, stream, digest=digest) == row
    assert len(opened) == 1
    path.write_bytes(b"oops")
    assert hub.receive(path, "url", 4, stream, digest=digest) == row
    assert len(opened) == 2
    with pytest.raises(ValueError, match="digest"):
        hub.receive(path, "url", 4, stream, digest="bad")
    with pytest.raises(ValueError, match="digest"):
        hub.receive(path, "new", 4, stream, git_oid="bad")
    with pytest.raises(ConnectionError, match="Truncated"):
        hub.receive(path, "new", 5, stream)
    with pytest.raises(ValueError, match="exceeded"):
        hub.receive(path, "new", 3, stream)
    assert path.read_bytes() == payload
    assert len(list(tmp_path.iterdir())) == 2

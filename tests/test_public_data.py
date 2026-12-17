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

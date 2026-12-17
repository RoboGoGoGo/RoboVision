from pathlib import Path

import numpy as np


def test_sparse_sampling_and_failure_accounting(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from benchmark_photo import sparse, summary

    depth = np.full((40, 60), 1.5)
    depth[8:13, 13:18] = np.nan
    samples = sparse(depth)
    assert len(samples) == 4
    assert samples[0] == (30, 20, 1.5)
    rows = [
        {"targets": 2, "errors_m": [0.1], "objects": 3, "issues": [], "ms": 250.0},
        {"targets": 4, "errors_m": [], "failure": "No support", "ms": 30.0},
    ]
    report = summary(rows)
    assert report["targets"] == 6 and report["matches"] == 1
    assert report["other_nodes"] == 2 and report["failures"] == 1
    assert report["clean_after_refine"] == 1
    assert report["capture_ms_p50_p90"] == [250.0, 250.0]
    assert report["center_mm_p50_p90"] == [100.0, 100.0]

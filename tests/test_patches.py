"""Check texture patch selection independently from appearance and camera fitting."""

from itertools import product

import numpy as np
import pytest

from robovision.patches import _expand, optimize


def test_binary_move_matches_exhaustive_search():
    rng = np.random.default_rng(123)
    links = np.array([[0, 1], [1, 2], [1, 4], [2, 3], [3, 4], [3, 5], [4, 5]])
    a, b = links.T
    for _ in range(40):
        quality = rng.integers(-4, 5, (6, 3)).astype(float)
        owner = rng.integers(0, 3, 6)
        active = (owner != 1) & (rng.random(6) > 0.25)
        cost = rng.integers(1, 4, len(a)).astype(float)

        def energy(ids, cost=cost, quality=quality):
            return cost[ids[a] != ids[b]].sum() - quality[np.arange(len(ids)), ids].sum()

        best = energy(owner)
        for choices in product([False, True], repeat=int(active.sum())):
            ids = owner.copy()
            ids[active] = np.where(choices, 1, owner[active])
            best = min(energy(ids), best)
        result = owner.copy()
        _expand(result, 1, active, quality, links, cost)
        assert energy(result) == best
        assert np.array_equal(result[~active], owner[~active])


def test_source_labels_respect_visibility_and_observation_support():
    mesh = pytest.importorskip("trimesh").creation.icosphere(subdivisions=2)
    n = len(mesh.faces)
    scores = np.ones((n, 3), np.float32) * 0.98
    choices = np.arange(n) % 2
    scores[np.arange(n), choices] = 1
    choices[:3] = 3
    scores[:3] = 0
    scores[12, :] = [1, 0, 0.2]
    scores[21, :] = [0.01, 1, 0]
    colors = np.full((n, 3, 3), 100, np.uint8)
    colors[:, 2] = 255
    result, report = optimize(mesh, choices, scores, colors, np.ones((3, 3)))
    assert np.array_equal(result == 3, choices == 3)
    assert result[12] == 0 and result[21] == 1
    assert np.all(result[3:] != 2)
    assert 0 < report["seams"] < report["initial_seams"] / 5
    assert report["changed_faces"] == int((result != choices).sum())
    assert report["observed_edges"] < len(mesh.face_adjacency)
    assert np.array_equal(choices[3:], np.arange(3, n) % 2)

"""Find coherent source photographs for textured triangles by graph cuts."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

# Cap the optional working set independently of the atlas size.
MAX_FACES = 250_000
MAX_SAMPLES = 4_000_000


def _quality(mesh, scores, colors, gains, links, weights):
    """Score agreement on broad colors while retaining local high-frequency contrast."""
    n, count = scores.shape
    a, b = links.T
    walk = csr_matrix((np.r_[weights, weights], (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    smooth = np.empty_like(colors, dtype=np.float32)
    quality = scores.copy()
    # Average only valid observations in the neighborhood. These colors
    # influence camera choice but never replace the source pixels in the GLB.
    for view in range(count):
        rgb = colors[:, view] * gains[view].astype(np.float32)
        data = np.column_stack([rgb, np.ones(n, np.float32)])
        data[scores[:, view] <= 0.15] = 0
        for _ in range(4):
            data = walk @ data + 2 * data
        low = data[:, :3] / np.maximum(data[:, 3:], 1e-6)
        smooth[:, view] = low
        contrast = np.abs(rgb - low).mean(1).clip(0, 72)
        quality[:, view] += 0.6 * contrast / 255
    good = scores > 0.25
    shared = np.flatnonzero(good.sum(1) >= 3)
    for start in range(0, len(shared), 8192):
        ids = shared[start : start + 8192]
        local = smooth[ids]
        target = np.nanmedian(np.where(good[ids, :, None], local, np.nan), axis=1)
        delta = np.abs(local - target[:, None, :]).mean(2)
        quality[ids] -= 2.4 * (delta - 10).clip(0, 130) / 255
    return quality * np.clip(mesh.area_faces[:, None] / (mesh.area / n), 0.2, 4).astype(np.float32)


def _expand(owner, view, active, quality, links, cost):
    """Solve one binary move. Each active face may keep its view or switch to `view`."""
    index = np.flatnonzero(active)
    n = len(index)
    if not n:
        return
    local = np.full(len(owner), -1)
    local[index] = np.arange(n)
    a, b = links.T
    x, y = active[a], active[b]
    # Unary energy difference for adopting this source camera.
    delta = quality[index, owner[index]] - quality[index, view]
    boundary = x ^ y
    here = np.where(x[boundary], a[boundary], b[boundary])
    other = np.where(x[boundary], b[boundary], a[boundary])
    difference = (owner[other] != view).astype(float) - (owner[here] != owner[other])
    delta += np.bincount(local[here], weights=cost[boundary] * difference, minlength=n)

    # A seam between identical labels costs the full edge weight if one end
    # switches. With different labels the seam disappears only if both switch.
    # That second case has half the edge cost plus two unary discounts.
    both = x & y
    u, v = local[a[both]], local[b[both]]
    w = cost[both]
    discount = (owner[a[both]] != owner[b[both]]) * w * 0.5
    delta -= np.bincount(u, weights=discount, minlength=n)
    delta -= np.bincount(v, weights=discount, minlength=n)
    if not (delta < 0).any():
        return
    pair = w - discount
    src = np.where(delta < 0, n, np.arange(n))
    dst = np.where(delta < 0, np.arange(n), n + 1)
    # SciPy expects integer capacities. Source-side faces in the residual
    # graph form the minimum cut and adopt the candidate label together.
    capacity = np.rint(1024 * np.r_[pair, pair, np.abs(delta)]).astype(np.int32)
    graph = csr_matrix((capacity, (np.r_[u, v, src], np.r_[v, u, dst])), shape=(n + 2, n + 2))
    residual = graph - maximum_flow(graph, n, n + 1).flow
    residual.eliminate_zeros()
    chosen = breadth_first_order(residual, n, return_predecessors=False)[1:]
    owner[index[chosen]] = view


def optimize(mesh, original, scores, colors, gains):
    """One alpha-expansion sweep, with visibility, orientation and coverage fixed as constraints."""
    count = scores.shape[1]
    a, b = mesh.face_adjacency.T
    measured = (original[a] < count) & (original[b] < count)
    links = mesh.face_adjacency[measured]
    a, b = links.T
    before = int(np.count_nonzero(original[a] != original[b]))
    info = {"observed_edges": len(a), "initial_seams": before, "seams": before, "changed_faces": 0}
    if not before:
        return original, info
    edges = mesh.face_adjacency_edges[measured]
    lengths = np.linalg.norm(mesh.vertices[edges[:, 1]] - mesh.vertices[edges[:, 0]], axis=1)
    angles = mesh.face_adjacency_angles[measured]
    # A short or sharp edge is a less conspicuous place for a texture seam.
    weights = np.clip(lengths / max(lengths.mean(), 1e-10), 0.25, 1.9) * np.clip(
        1 - angles * 0.7, 0.22, 1
    )
    quality = _quality(mesh, scores, colors, gains, links, weights.astype(np.float32))
    eligible = (
        (original[:, None] < count)
        & (scores > 0.08)
        & (scores >= 0.52 * scores.max(1, keepdims=True))
    )
    owner = original.copy()
    for view in np.argsort(-eligible.sum(0), kind="stable"):
        _expand(owner, view, eligible[:, view] & (owner != view), quality, links, 0.85 * weights)
    seams = int(np.count_nonzero(owner[a] != owner[b]))
    if seams >= before:
        return original, info
    info.update(seams=seams, changed_faces=int(np.count_nonzero(owner != original)))
    return owner, info

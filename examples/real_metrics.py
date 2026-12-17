"""Common matching and geometry scores for exported assets."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, cKDTree, distance


def overlap(a, b):
    common = np.count_nonzero(a & b)
    return common / max(1, np.count_nonzero(a) + np.count_nonzero(b) - common)


def assignment(scores):
    """Prioritize the count of valid matches before the sum of their mask IoUs."""
    allowed = scores >= 0.5
    weights = np.where(allowed, 1 + scores / (max(scores.shape) + 1), 0)
    a, b = linear_sum_assignment(weights, maximize=True)
    return [(int(i), int(j)) for i, j in zip(a, b, strict=True) if allowed[i, j]]


def fscore(a, b, tol=0.01):
    ab = cKDTree(b).query(a)[0]
    ba = cKDTree(a).query(b)[0]
    precision = float(np.mean(ab <= tol))
    recall = float(np.mean(ba <= tol))
    return 2 * precision * recall / max(precision + recall, 1e-12)


def diameter(points):
    hull = points[ConvexHull(points).vertices]
    return float(
        max(
            distance.cdist(block, hull).max()
            for block in np.array_split(hull, 1 + len(hull) // 512)
        )
    )


def samples(mesh):
    import trimesh as tm

    return tm.sample.sample_surface(mesh, 10000, seed=83)[0]


def summary(rows):
    targets = [t for r in rows for t in r["targets"]]
    matched = [t for t in targets if "track" in t]
    hidden = [t for t in targets if "held_out" in t]

    def median(name):
        values = [t[name] for t in matched if name in t]
        return round(float(np.median(values)), 4) if values else None

    return {
        "scenes": len(rows),
        "exported": sum("error" not in r for r in rows),
        "clean": sum(r["clean"] for r in rows),
        "exports": sum(r["exports"] for r in rows),
        "targets": len(targets),
        "matches": len(matched),
        "textured": sum(t["skin"] for t in matched),
        "test_targets": len(hidden),
        "test_matches": sum("test_iou" in t for t in hidden),
        "test_iou_ge_50": sum(t.get("test_iou", 0) >= 0.5 for t in hidden),
        "size_within_20pct": sum(t["size_error"] <= 0.2 for t in matched),
        "median": {
            field: median(field)
            for field in (
                "mask_iou",
                "test_iou",
                "size_error",
                "center_mm",
                "surface_f1",
                "centered_f1",
            )
        },
    }

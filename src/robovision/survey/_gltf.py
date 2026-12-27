"""Portable pinhole cameras and editable landmark empties for Blender or other glTF readers."""

import numpy as np


def scene(report):
    fit = report["solution"]
    w, h = fit["image_size"]
    # Survey coordinates are Z up. glTF uses Y up, and cameras look down -Z.
    up = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    nodes = []
    cameras = []
    for f in report["review"]["frames"]:
        c = fit["cameras"][f]
        transform = np.eye(4)
        transform[:3, :3] = up @ np.array(c["R"]).T @ np.diag([1, -1, -1])
        transform[:3, 3] = up @ c["pos"]
        nodes.append(
            {"name": f"Frame {f}", "camera": len(cameras), "matrix": transform.T.ravel().tolist()}
        )
        cameras.append(
            {
                "type": "perspective",
                "perspective": {
                    "aspectRatio": w / h,
                    "yfov": float(2 * np.arctan(h / (2 * fit["f"]))),
                    "znear": 0.01,
                },
            }
        )
    for name, xyz in report["landmarks_m"].items():
        nodes.append(
            {
                "name": name,
                "translation": (up @ xyz).tolist(),
                "extras": {"stderr_m": fit["stderr"][name]},
            }
        )
    for i, marks in enumerate(report["review"]["grid_marks"]):
        seen = set()
        for m in marks:
            ij = tuple(m["ij"])
            if (
                ij in seen
                or m["frame"] not in report["review"]["frames"]
                or m["depth"] <= 0
                or m["error_px"] > 6
            ):
                continue
            seen.add(ij)
            nodes.append({"name": f"Grid {i} {ij}", "translation": (up @ m["xyz"]).tolist()})
    return {
        "asset": {"version": "2.0", "generator": "RoboVision survey"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "cameras": cameras,
    }

import numpy as np
import pytest

import robovision as rv
from robovision.recording import Writer


def tracks(root, *, hand_depth=1.0, lost=None, offset=0, recovered=None, target="cup"):
    writer = Writer(root, "action")
    labels = {"a": "hand", "b": target, "c": "handle"}
    for i, x in enumerate((20, 25, 30, 35, 35, 35)):
        masks = {k: np.zeros((100, 120), bool) for k in labels}
        masks["b"][35:55, x : x + 20] = True
        masks["c"][40:50, x + 15 : x + 19] = True
        y = x if i < 4 else 16
        masks["a"][35:55, y - 10 : y] = True
        depth = np.ones((100, 120))
        if hand_depth is not None:
            depth[masks["a"]] = hand_depth
        pose = np.eye(4)
        pose[:3, 3] = [offset, 0, 0]
        row = writer.frame(
            2 * i,
            np.zeros((100, 120, 3), np.uint8),
            depth=depth if hand_depth is not None else None,
            pose=pose,
        )
        for k, m in masks.items():
            if k == "b" and i == lost:
                continue
            writer.observe(row, k, rv.Instance(labels[k], 0.9, m), recovered=i == recovered)
    writer.finish(
        entities={k: {"label": name} for k, name in labels.items()},
        fps=20,
        calibration={"intrinsics": [100, 100, 60, 50], "fixed_camera": True},
    )
    return rv.build_graph(root).data


@pytest.mark.parametrize(("depth", "kind"), [(None, "near_image"), (1, "near_3d")])
def test_contact_carry_release(tmp_path, depth, kind):
    g = tracks(tmp_path, hand_depth=depth)
    assert [e["event"] for e in g["events"]] == [
        "contact_candidate",
        "carry_candidate",
        "release_candidate",
    ]
    assert g["events"][0]["evidence"] == kind
    assert g["events"][0]["end_s"] == pytest.approx(0.3)
    assert {"subject": "c", "object": "b", "relation": "part_of_candidate"} in g["edges"]


@pytest.mark.parametrize("depth", [0, 1.2, float("nan")])
def test_depth_vetoes_projection(tmp_path, depth):
    assert not tracks(tmp_path, hand_depth=depth)["events"]


def test_missing_is_not_release(tmp_path):
    events = tracks(tmp_path, lost=4)["events"]
    assert [e["event"] for e in events] == ["contact_candidate", "carry_candidate"]


def test_recovery_breaks_motion(tmp_path):
    assert all(
        e["start_frame"] >= 4 or e["end_frame"] < 4 for e in tracks(tmp_path, recovered=2)["events"]
    )


def test_lift_and_gradual_release_in_container():
    from robovision.interaction import interactions

    rows = []
    for i, (height, distance) in enumerate(
        ((0, 0.08), (0.06, 0.08), (0.1, 0.08), (0.1, 0.08), (0.1, 0.13))
    ):
        edges = []
        if i < 3:
            edges.append({"subject": "hand", "relation": "near_3d", "object": "cup"})
        if i >= 2:
            edges.append({"subject": "cup", "relation": "inside_candidate", "object": "box"})
        rows.append(
            {
                "frame": i,
                "time_s": i * 0.1,
                "relations": edges,
                "observations": {
                    "hand": {"surface_world_m": [0, 0, height + distance]},
                    "cup": {"surface_world_m": [0, 0, height]},
                },
            }
        )
    events = list(interactions(rows, [640, 480], True))
    assert [e["event"] for e in events] == [
        "contact_candidate",
        "carry_candidate",
        "pick_up_candidate",
        "release_candidate",
        "place_inside_candidate",
    ]
    assert events[-1]["object"] == "box"
    rows[-1]["observations"]["cup"]["surface_world_m"][0] = 0.05
    assert not any(
        e["event"] == "place_inside_candidate" for e in interactions(rows, [640, 480], True)
    )


def test_camera_motion_does_not_carry_cabinet(tmp_path):
    g = tracks(tmp_path, hand_depth=None, target="cabinet")
    assert [e["event"] for e in g["events"]] == ["contact_candidate"]

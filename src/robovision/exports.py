"""Offline asset-library and scenario exports from a shared observation record."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import roboassets as ra
from roboassets.solids import body_frame

from .graph import SceneGraph
from .parts import bind_parts, blocked_goals, functionalize
from .proposals import describe_controls
from .recording import Recording, _digest, encode, publish
from .scene import Node, Scene
from .validation import validate


def _observation_evidence(kind, scene, node):
    """Retain acquisition and fit diagnostics, excluding paths, imagery and calibration pixels."""
    obs = node.evidence
    warnings = list(obs.get("warnings", []))
    scale = scene.get("scale_source", "unknown")
    if scene.get("depth") == "provided":
        scale = "provided_depth"
    elif (
        scene.get("depth") == "monocular"
        or "depth_anchors" in scene
        or "measured_distances" in scene
    ):
        scale = scene.get("scale_source", "estimated")
        if "measured_distances" in scene:
            scale = "measured_distances"
            if scene["measured_distances"].get("disagreement"):
                warnings.append("distance_disagreement")
        elif "depth_anchors" in scene:
            scale = "depth_anchors"
            if scene["depth_anchors"].get("disagreement"):
                warnings.append("anchor_disagreement")
        elif scene.get("height") == "supplied":
            scale = "camera_height"
    if scale in ("estimated", "unknown"):
        warnings.append(f"{scale}_scale")
    result = {
        "kind": kind,
        "geometry": obs.get("geometry", scene.get("geometry_source", "unknown")),
        "scale_source": scale,
    }
    for key in (
        "depth",
        "depth_model",
        "registration",
        "intrinsics",
        "up",
        "dynamics_source",
        "rms_m",
    ):
        if key in scene:
            result[key] = scene[key]
    for key in ("score", "depth_points", "observed_joint", "surface_inlier_fraction"):
        if key in obs:
            result[key] = obs[key]
    scan = obs.get("scan", {})
    for key in ("views", "size_m", "projected_area_fraction", "triangles", "proxy_boxes"):
        if key in scan:
            result[key] = scan[key]
    if scan.get("views") == 1:
        warnings.append("assumed_hidden_surface")
    if scan:
        result["mass_source"] = scan.get("physics", {}).get("assumption", "estimated")
    fusion = scan.get("fusion", {})
    if "twin" in fusion:
        twin = fusion["twin"]
        for key in (
            "geometry",
            "shape",
            "selection",
            "reference",
            "reference_sha256",
            "source_scan_sha256",
            "original_recording",
            "original_track",
            "original_label",
            "identity_verified",
            "collision",
            "mass_source",
            "friction_source",
            "palette",
            "pose_source",
            "intrinsics_source",
        ):
            if key in twin:
                result[key] = twin[key]
        for key in ("mask_iou", "source_box_iou", "visible_fraction", "median_depth_error_m"):
            if key in twin["metrics"]:
                result[key] = twin["metrics"][key]
        for key in ("source_recording", "source_track", "source_label"):
            if key in fusion:
                result[key] = fusion[key]
        warnings.extend(twin["warnings"])
    if "box" in fusion:
        faces = scan["texture"].get("observed_faces", [])
        mass = scan["mass_kg"]
        friction = scan["material"]["friction"]
        result.update(
            geometry="box",
            mask_iou=fusion["box"]["mask_iou"],
            observed_faces=faces,
            mass_source="supplied" if mass["reference"] == "supplied mass" else mass["source"],
            friction_source="supplied"
            if friction["reference"] == "supplied contact coefficient"
            else friction["source"],
        )
        for key in ("source_recording", "source_track", "source_label", "intrinsics_source"):
            if key in fusion:
                result[key] = fusion[key]
        if len(faces) < 6:
            warnings.append("unseen_faces_solid_color")
    recognition = fusion.get("recognition")
    if recognition:
        result["recognition"] = recognition
        if recognition.get("source") == "predicted":
            warnings.append("predicted_label")
        elif recognition.get("source") == "unknown":
            warnings.append("unidentified_object")
    if "functional" in obs:
        report = obs["functional"]
        result.update(
            functional=report,
            mass_source=report["mass_source"],
            dynamics_source=report["dynamics_source"],
        )
    result["warnings"] = sorted(set(warnings))
    return result


def _label_reviews(reviews):
    """Accept a decision only for the exact scan report it was made against."""
    if isinstance(reviews, (str, Path)):
        reviews = [reviews]
    names = {}
    for path in reviews:
        with Path(path).open("rb") as stream:
            data = stream.read(4097)
        if len(data) > 4096:
            raise ValueError("Oversized label review")
        doc = json.loads(data)
        if not isinstance(doc, dict) or doc.get("schema") != "robovision/label-review/1":
            raise ValueError("Unsupported label review")
        digest = doc.get("scan_sha256")
        label = doc.get("label")
        if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Invalid label review digest")
        if (
            not isinstance(label, str)
            or not label.isprintable()
            or not 1 <= len(label.strip()) <= 80
        ):
            raise ValueError("A reviewed name must contain 1 to 80 printable characters")
        if digest in names:
            raise ValueError("Duplicate label review for one scan")
        names[digest] = label.strip()
    return names


def export_assets(recordings, output, *, select=None, graph=None, reviews=(), parts=None):
    """Export one asset or a native GGG catalog with per-observation visual references."""
    if isinstance(recordings, (str, Path)):
        recordings = [recordings]
    output = Path(output)
    pending = _label_reviews(reviews)
    if pending and output.suffix == ".ggg":
        raise ValueError("Label reviews require a catalog directory")
    if graph is not None:
        recordings = list(recordings)
        if len(recordings) != 1 or output.suffix == ".ggg":
            raise ValueError("Graph annotations require one recording and a catalog directory")
    if parts is not None:
        recordings = list(recordings)
        if len(recordings) != 1 or graph is not None:
            raise ValueError("Parts require one source without a pre-existing graph")
    unique = {}
    occurrences = []
    seen = set()

    def collect(root):
        for source in recordings:
            path = Path(source)
            if (path / "twin.json").is_file() and not (path / "scan.json").is_file():
                raise ValueError("A twin awaiting review has no asset to export")
            if (path / "scan.json").is_file() and not (path / "recording.json").exists():
                if graph is not None:
                    raise ValueError("Graph annotations require a recording")
                node = Node.from_scan(path)
                report = node.evidence["scan"]
                # Include the skin and report so multiple observations of one GGG
                # can share the proxy while keeping different visual evidence.
                key = _digest(encode([_digest(node.record), _digest(node.visual), report]))
                kind, annotation, nodes = "scan", None, [node]
                fusion = report.get("fusion", {})
                context = {"scale_source": fusion.get("scale_source", "unknown")}
            else:
                take = Recording.load(source)
                annotation = SceneGraph.load(graph, take).data if graph is not None else None
                key = take.id
                kind = take.data["kind"]
                if kind == "mechanism":
                    context, nodes = json.loads(take.read("motion.json")), take.nodes()
                else:
                    scene = take.scene()
                    context, nodes = scene.evidence, scene.nodes
            if key in seen:
                continue
            seen.add(key)
            if parts is not None:
                nodes = bind_parts([n for n in nodes if select is None or n.name == select], parts)
            for node in nodes:
                if select is not None and node.name != select:
                    continue
                digest = _digest(node.record)
                ra.ggg.loads(node.record)
                name = "observed/" + digest
                unique.setdefault(name, node.record)
                row = {"recording": key, "track": node.name, "label": node.label, "key": name}
                evidence = _observation_evidence(kind, context, node)
                row["evidence"] = evidence
                if kind == "scan" and node.evidence.get("scan_sha256") in pending:
                    if "sha256" not in node.evidence["scan"]:
                        raise ValueError("Label reviews require a checksummed scan")
                    sha = node.evidence["scan_sha256"]
                    row["label"] = pending.pop(sha)
                    evidence["label_review"] = {"scan_sha256": sha, "original_label": node.label}
                    evidence["warnings"] = [
                        w
                        for w in evidence["warnings"]
                        if w not in ("predicted_label", "unidentified_object")
                    ]
                if annotation is not None:
                    row["parts"] = {
                        k: v for k, v in annotation["nodes"].items() if v.get("owner") == node.name
                    }
                    row["events"] = [
                        e
                        for e in annotation["events"]
                        if node.name in (e["object"], e.get("subject"))
                    ]
                    row["observed_parts"] = [
                        e["subject"]
                        for e in annotation["edges"]
                        if e["relation"] == "part_of_candidate" and e["object"] == node.name
                    ]
                if root is not None and node.visual:
                    skin = f"skins/{_digest(node.visual)}.glb"
                    if not (root / skin).exists():
                        (root / skin).write_bytes(node.visual)
                    row["visual"] = skin
                occurrences.append(row)
        if pending:
            raise ValueError("Label review does not match a selected scan. Check for changed files")
        if not unique:
            raise ValueError("No reconstructed asset matched the selection")

    if output.suffix == ".ggg":
        collect(None)
        if len(unique) != 1:
            raise ValueError("Choose a single object with --select or use a catalog directory")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            stream.write(next(iter(unique.values())))
    else:
        with publish(output) as root:
            (root / "skins").mkdir()
            collect(root)
            ra.ggg.build_catalog(root / "catalog", unique.items())
            doc = {"schema": "robovision/library/1", "occurrences": occurrences}
            (root / "library.json").write_bytes(encode(doc) + b"\n")
            with ra.ObservationLibrary(root) as library:
                for item in library:
                    item.record()
                    item.visual()
    return {"unique_assets": len(unique), "occurrences": len(occurrences), "recordings": len(seen)}


_GOAL_FRACTION = 0.8


def _goals(nodes, blocked):
    for node in nodes:
        p = node.place
        if p.asset.movable:
            local, _ = body_frame(p.asset)
            yield {
                "name": f"lift_{p.name}",
                "component": f"{p.name}.body",
                "field": "position",
                "goal": float((p.root @ local)[2, 3]) + 0.10,
                "description": f"Lift {node.label} by 10 cm",
            }
        for j in p.asset.joints:
            if (node.name, j.name) in blocked or node.evidence.get(
                "observed_joint", j.name
            ) != j.name:
                continue
            yield {
                "name": f"move_{p.name}_{j.name}",
                "component": f"{p.name}.{j.name}",
                "field": "q",
                "goal": _GOAL_FRACTION * j.travel,
                "description": f"Move {node.label} {j.name} through 80% of travel",
            }


@dataclass(frozen=True)
class Scenario:
    """Recovered placements and task goals without assumptions about a room generator."""

    places: tuple
    goals: tuple
    scene: Scene | None
    graph: dict | None = None

    @classmethod
    def load(cls, directory):
        root = Path(directory)
        doc = json.loads((root / "scenario.json").read_bytes())
        if doc["schema"] != "robovision/scenario/1":
            raise ValueError("Unsupported scenario version")
        if "fixture" in doc:
            fixture = doc["fixture"]
            payload = (root / "mechanism.ggg").read_bytes()
            if _digest(payload) != fixture["sha256"]:
                raise ValueError("Mechanism digest mismatch")
            places = (ra.Place("fixture", ra.ggg.loads(payload), fixture["translation_m"]),)
            scene = None
        else:
            scene = Scene.load(root)
            places = scene.places
        return cls(places, tuple(doc["goals"]), scene, doc.get("graph"))

    def tasks(self):
        """Instantiate native RoboScenario success predicates only when requested."""
        from roboscenario.asset_room import Task

        return tuple(Task(**row) for row in self.goals)

    def world(self, **options):
        return ra.make_world(self.places, **options)

    def visuals(self, **options):
        if self.scene and "skins" not in options:
            options["skins"] = self.scene.skins()
        return ra.Visuals(self.places, **options)


def export_scenario(recording, output, *, steps=0, graph=None, parts=None):
    """Copy only simulation data. No source frames, masks or inferred architecture."""
    take = Recording.load(recording)
    if parts is not None and (graph is not None or take.data["kind"] == "mechanism"):
        raise ValueError("Parts require a rigid scene without a pre-existing graph")
    doc = {"schema": "robovision/scenario/1", "recording": take.id, "units": "m", "up": "Z"}
    if graph is not None:
        doc["graph"] = SceneGraph.load(graph, take).summary()
    blocked = set()
    with publish(output) as root:
        if take.data["kind"] == "mechanism":
            nodes = take.nodes()
            node = nodes[0]
            (root / "mechanism.ggg").write_bytes(node.record)
            doc["fixture"] = {
                "sha256": _digest(node.record),
                "translation_m": node.translation,
                "controls": describe_controls(node.place.asset),
            }
            if type(steps) is not int or steps < 0:
                raise ValueError("Use a nonnegative step count")
            if steps:
                world = ra.make_world([node.place])
                key = world.key("fixture." + node.evidence["observed_joint"], "q")
                q = world.step(steps=steps)[key]
                doc["validation"] = {"steps": steps, "rest_q": float(q), "ok": abs(q) < 1e-5}
        else:
            scene = take.scene()
            if scene.evidence.get("unanchored"):
                raise ValueError(
                    "Asset-only recording has no support frame. Supply up and camera height for a scenario"
                )
            if parts is not None:
                scene = functionalize(scene, parts)
            scene._write(root)
            nodes = scene.nodes
            doc["validation"] = validate(scene, steps=steps)
            for issue in blocked_goals(scene, _GOAL_FRACTION):
                doc["validation"]["issues"].append(issue)
                doc["validation"]["ok"] = False
                blocked.add((issue["object"], issue["joint"]))
        doc["goals"] = list(_goals(nodes, blocked))
        (root / "scenario.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        Scenario.load(root)
    return {"objects": len(nodes), "goals": len(doc["goals"]), "validation": doc.get("validation")}

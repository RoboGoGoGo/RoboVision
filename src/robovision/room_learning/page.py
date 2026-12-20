"""Render the local solver client or portable offline viewer."""

import base64
import json
from pathlib import Path


def page(path, three, *, native):
    # Embed the installed Studio dependencies and the actual exported GLB.
    # This lets the experiment open directly from disk without a server or CDN.
    imports = {}
    for name, file in {
        "core": "build/three.core.js",
        "three": "build/three.module.js",
        "controls": "examples/jsm/controls/OrbitControls.js",
        "loader": "examples/jsm/loaders/GLTFLoader.js",
        "exporter": "examples/jsm/exporters/GLTFExporter.js",
        "geometry": "examples/jsm/utils/BufferGeometryUtils.js",
        "skeleton": "examples/jsm/utils/SkeletonUtils.js",
    }.items():
        source = (three / file).read_text()
        source = (
            source.replace("'./three.core.js'", "'core'")
            .replace("'../utils/BufferGeometryUtils.js'", "'geometry'")
            .replace("'../utils/SkeletonUtils.js'", "'skeleton'")
        )
        imports[name] = "data:text/javascript;base64," + base64.b64encode(source.encode()).decode()
    license_text = (three / "LICENSE").read_text()
    if not native:
        license_text += "\n" + (three.parent / "@dimforge/rapier3d-compat/LICENSE").read_text()
        rapier = three.parent / "@dimforge/rapier3d-compat"
        for name, source in (
            ("rapier", rapier / "rapier.es.js"),
            ("dynamics", Path(__file__).with_name("dynamics.mjs")),
        ):
            imports[name] = (
                "data:text/javascript;base64," + base64.b64encode(source.read_bytes()).decode()
            )
    template = Path(__file__).with_name("viewer.html").read_text()
    html = (
        template.replace("__LICENSE__", license_text)
        .replace("__NATIVE__", json.dumps(native))
        .replace("__ENGINE__", "RoboPhysics" if native else "Rapier · offline")
        .replace("__IMPORTS__", json.dumps({"imports": imports}))
        .replace(
            "__SPEC__",
            json.dumps(
                json.loads(path.with_name("physics.json").read_text()), allow_nan=False
            ).replace("<", r"\u003c"),
        )
        .replace("__WORLD__", base64.b64encode(path.read_bytes()).decode())
    )
    return html


def viewer(path, three):
    path.with_suffix(".html").write_text(page(path, three, native=False))

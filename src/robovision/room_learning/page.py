"""Render the local solver client or portable offline viewer."""

import base64
import json
from pathlib import Path


def three_modules(three):
    # Embed the installed Studio dependencies and the actual exported GLB.
    # This lets the experiment open directly from disk without a server or CDN.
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
        yield name, source


def page(path, three, *, native):
    imports = {
        k: "data:text/javascript;base64," + base64.b64encode(v.encode()).decode()
        for k, v in three_modules(three)
    }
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


def comparison(folder, three):
    """Serve only the viewer and its assets from a local static directory."""
    imports = {}
    for key, script in three_modules(three):
        if key != "exporter":
            imports[key] = f"./{key}.mjs"
            (folder / (key + ".mjs")).write_text(script)
    (folder / "three-license.txt").write_text((three / "LICENSE").read_text())
    html = Path(__file__).with_name("comparison.html").read_text()
    (folder / "inspect.html").write_text(
        html.replace("__IMPORTS__", json.dumps({"imports": imports}))
    )


def assembly_page(folder, three, *, native):
    """Studio reads local files. The loopback physics server serves a self-contained page."""
    imports = {}
    for key, script in three_modules(three):
        if native:
            imports[key] = (
                "data:text/javascript;base64," + base64.b64encode(script.encode()).decode()
            )
        else:
            imports[key] = "./" + key + ".mjs"
            (folder / (key + ".mjs")).write_text(script)
    template = Path(__file__).with_name("assembly.html").read_text()
    html = (
        template.replace("__IMPORTS__", json.dumps({"imports": imports}))
        .replace("__LICENSE__", (three / "LICENSE").read_text())
        .replace("__NATIVE__", json.dumps(native))
    )
    if native:
        for name, mime in [
            ("room.glb", "model/gltf-binary"),
            ("catalog.glb", "model/gltf-binary"),
            ("physics.json", "application/json"),
            ("reference.png", "image/png"),
            ("plan.json", "application/json"),
            ("resolved.json", "application/json"),
        ]:
            f = folder / name
            if f.exists():
                html = html.replace(
                    "./" + name,
                    "data:" + mime + ";base64," + base64.b64encode(f.read_bytes()).decode(),
                )
    return html

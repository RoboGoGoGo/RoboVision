"""Loopback-only interactive RoboPhysics viewer for one trusted local export."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from .native import BASIS, NativeRoom
from .page import assembly_page, page


def vector(values):
    v = np.asarray(values, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) > 100:
        raise ValueError("Invalid motion")
    return v


def tick(room, command):
    steps = command["steps"]
    if type(steps) is not int or not 0 <= steps <= 12:
        raise ValueError("Invalid timestep count")
    drag = None
    if command.get("drag"):
        name, target = command["drag"]
        if name not in room.bodies:
            raise ValueError("Unknown body")
        drag = name, vector(target)
    impulses = []
    for name, delta in command.get("push", []):
        body = room.bodies[name]
        velocity = vector(delta)
        if np.linalg.norm(velocity) > 3 or len(impulses) >= 8:
            raise ValueError("Invalid impulse")
        impulses.append((body, body.mass * (BASIS @ velocity)))
    if command.get("reset"):
        room.reset()
    for body, impulse in impulses:
        body.apply_impulse(impulse)
    room.step(steps, drag)
    return room.poses()


def server(folder, three, port):
    spec = json.loads((folder / "physics.json").read_text())
    room = NativeRoom(spec)
    if "camera" in spec and (folder / "plan.json").is_file():
        html = assembly_page(folder, three, native=True).encode()
    else:
        html = page(folder / "room.glb", three, native=True).encode()
    room.step()
    room.reset()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, content, mime):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path != "/" or self.headers.get("Host") != host:
                self.send_error(404)
                return
            self.reply(html, "text/html; charset=utf-8")

        def do_POST(self):
            if (
                self.path != "/tick"
                or self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get_content_type() != "application/json"
            ):
                self.send_error(403)
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 4096:
                    raise ValueError("Invalid input length")
                command = json.loads(self.rfile.read(size))
                poses = tick(room, command)
                data = json.dumps(poses, allow_nan=False).encode()
            except (TypeError, KeyError, ValueError, OverflowError, FloatingPointError):
                self.send_error(400)
                return
            self.reply(data, "application/json")

    http = HTTPServer(("127.0.0.1", port), Handler)
    host = f"127.0.0.1:{http.server_port}"
    return http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--three", type=Path, default=Path("studio/node_modules/three"))
    parser.add_argument("--port", type=int, default=3021)
    args = parser.parse_args()
    with server(args.folder, args.three, args.port) as http:
        print(f"RoboPhysics listening on http://127.0.0.1:{http.server_port}/", flush=True)
        http.serve_forever()


if __name__ == "__main__":
    main()

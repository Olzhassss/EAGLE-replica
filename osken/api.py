"""HTTP endpoints for network state, telemetry, and acknowledged slot actions."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from network_schema import valid_support_action

Reply = tuple[int, Any]


def get_state(app: Any, _query: dict[str, str], _body: bytes) -> Reply:
    """Report peer presence, slot ownership, ports, and action revisions."""
    with app.lock:
        return 200, app.presence()


def get_stats(app: Any, query: dict[str, str], _body: bytes) -> Reply:
    """Serve a slot snapshot or report that its owner is waiting for coherent telemetry."""
    slot = query.get("controller_id", app.controller_id)
    if slot not in app.network.controllers:
        return 400, {"error": "Unknown controller slot"}
    if query.get("view", "active") != "active":
        return 400, {"error": "Only active telemetry is supported"}
    with app.lock:
        snapshot = app.stats(slot)
        if snapshot is None:
            return 503, {
                "error": app.route_error or "Waiting for ownership and a complete sample",
                "owner": app.topology.owners.get(slot),
            }
        return 200, snapshot


def put_actions(app: Any, query: dict[str, str], body: bytes) -> Reply:
    """Validate a support-switch bitmask for an owned slot and acknowledge its revision."""
    slot = query.get("controller_id", app.controller_id)
    if query.get("network", app.network.fingerprint) != app.network.fingerprint:
        return 409, {"error": "Network fingerprint mismatch"}
    if slot not in app.network.controllers:
        return 400, {"error": "Unknown controller slot"}
    try:
        payload = json.loads(body)
    except ValueError:
        payload = None
    controller = app.network.controllers[slot]
    if (
        not isinstance(payload, list)
        or len(payload) != 1
        or not valid_support_action(controller, payload[0])
    ):
        maximum = (1 << len(controller["support_switches"])) - 1
        return 400, {"error": f"Expected [mask] with an integer from 0 to {maximum}"}
    with app.lock:
        owner = app.topology.owners.get(slot)
        if owner != app.controller_id:
            return 503, {"error": "Controller does not own this slot", "owner": owner}
        current = app.topology.resources[slot]
        if current["action"] != payload[0]:
            stamp = max(time.time_ns(), current["revision"][0] + 1)
            app.topology.set_support_action(slot, payload[0], [stamp, app.controller_id])
            app.telemetry.reset()
            app.sequence += 1
        update = app.topology.resources[slot]
        return 200, {
            "controller_id": slot,
            "served_by": app.controller_id,
            "action": update["action"],
            "network": app.network.fingerprint,
            "revision": update["revision"],
            "accepted_at": time.time(),
            "changed": current != update,
        }


ROUTES = {
    ("GET", "/network/state"): get_state,
    ("GET", "/network/stats"): get_stats,
    ("PUT", "/model/actions"): put_actions,
}


class _Handler(BaseHTTPRequestHandler):
    def _dispatch(self, method: str) -> None:
        url = urlsplit(self.path)
        route = ROUTES.get((method, url.path))
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if route is None:
            status, data = 404, {"error": "Unknown endpoint"}
        else:
            query = {key: values[-1] for key, values in parse_qs(url.query).items()}
            status, data = route(self.server.app, query, body)
        content = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def log_message(self, *_: object) -> None:
        """Keep request logs out of controller output."""


def serve(app: Any, host: str, port: int) -> ThreadingHTTPServer:
    """Serve the API for an app from a daemon thread; call shutdown() to stop it."""
    server = ThreadingHTTPServer((host, port), _Handler)
    server.daemon_threads = True
    server.app = app
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server

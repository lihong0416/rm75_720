import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path


def handler(agent, run):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, code, body, mime="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (ConnectionResetError, BrokenPipeError):
                pass

        def do_GET(self):
            assets = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                "/app.css": ("app.css", "text/css; charset=utf-8"),
            }
            if self.path in assets:
                name, mime = assets[self.path]
                self.send(200, (Path("/web") / name).read_bytes(), mime)
            elif self.path == "/api/arm/state":
                self.send(200, agent.planner.state())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/api/arm":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if (
                    not 0 < size <= 8192
                    or self.headers.get_content_type() != "application/json"
                ):
                    raise ValueError("请求应为一条中文指令")
                payload = json.loads(self.rfile.read(size))
                self.send(
                    200, run(payload.get("text") if isinstance(payload, dict) else None)
                )
            except (ValueError, RuntimeError, OSError) as exc:
                self.send(422, {"error": str(exc)})

    return Handler

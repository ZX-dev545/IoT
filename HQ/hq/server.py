"""Tiny HTTP server: serves the Three.js viewer and the latest scene as JSON."""
import json
import os
import threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

STATIC = os.path.join(os.path.dirname(__file__), "static")


class SceneServer:
    def __init__(self, port=8000):
        self.port = port
        self._scene = b"{}"
        self._static = {}
        self._lock = threading.Lock()

    def set_static(self, **kw):
        self._static.update(kw)

    def set_scene(self, **kw):
        data = json.dumps({**self._static, **kw}).encode()
        with self._lock:
            self._scene = data

    def start(self):
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.startswith("/scene.json"):
                    with srv._lock:
                        body, ctype = srv._scene, "application/json"
                elif self.path in ("/", "/index.html"):
                    body, ctype = open(os.path.join(STATIC, "index.html"), "rb").read(), "text/html"
                elif self.path.startswith("/static/"):
                    rel = os.path.normpath(self.path[len("/static/"):]).lstrip("/\\")
                    path = os.path.join(STATIC, rel)
                    if ".." in rel or not os.path.isfile(path):
                        self.send_error(404)
                        return
                    body = open(path, "rb").read()
                    ctype = "text/javascript" if path.endswith(".js") else "application/octet-stream"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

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
        self._posts = []             # (path, json) from the viewer, taken by the main loop
        self._images = {}            # name -> encoded image bytes, served at /img/<name>

    def set_static(self, **kw):
        self._static.update(kw)

    def set_scene(self, **kw):
        data = json.dumps({**self._static, **kw}).encode()
        with self._lock:
            self._scene = data

    def set_image(self, name, data):
        with self._lock:
            self._images[name] = data

    def take_posts(self, path):
        """JSON bodies POSTed to `path` since the last call (oldest first)."""
        with self._lock:
            out = [d for p, d in self._posts if p == path]
            self._posts = [(p, d) for p, d in self._posts if p != path]
        return out

    def start(self):
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                if self.path != "/goal":
                    self.send_error(404)
                    return
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    data = json.loads(self.rfile.read(min(n, 4096)) or b"{}")
                    if not data.get("clear"):
                        data = dict(x=float(data["x"]), y=float(data["y"]))
                except (ValueError, KeyError, TypeError):
                    self.send_error(400)
                    return
                with srv._lock:
                    srv._posts.append((self.path, data))
                self.send_response(204)
                self.end_headers()

            def do_GET(self):
                if self.path.startswith("/scene.json"):
                    with srv._lock:
                        body, ctype = srv._scene, "application/json"
                elif self.path.startswith("/img/"):
                    name = self.path[len("/img/"):].split("?")[0]
                    with srv._lock:
                        body = srv._images.get(name)
                    if body is None:
                        self.send_error(404)
                        return
                    ctype = "image/png" if name.endswith(".png") else "image/jpeg"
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

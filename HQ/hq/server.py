import json
import os
import threading
import time
from collections import deque
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

STATIC = os.path.join(os.path.dirname(__file__), "static")
CTYPES = {".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".png": "image/png",
          ".jpg": "image/jpeg", ".svg": "image/svg+xml", ".json": "application/json"}


class SceneServer:
    def __init__(self, port=8000):
        self.port = port
        self._scene = b"{}"
        self._scene_t = None
        self._static = {}
        self._lock = threading.Lock()
        self._posts = []             # (path, json) from the viewer, taken by the main loop
        self._images = {}            # name -> encoded image bytes, served at /img/<name>
        self._asked = {}             # name -> when a browser last asked for it
        self.log = deque(maxlen=400)  # (time, line) of what HQ printed
        self.on_stop = None          # called on POST /stop, from the request's thread
        self.replay = None           # replay.Clock when replaying: /replay.json, POST /replay
        self.requests = 0
        self.history = None          # history.History: per-technique performance over the run

    def set_static(self, **kw):
        self._static.update(kw)

    def set_scene(self, **kw):
        data = json.dumps({**self._static, **kw}, separators=(",", ":")).encode()
        with self._lock:
            self._scene, self._scene_t = data, kw.get("t")

    def set_image(self, name, data):
        with self._lock:
            self._images[name] = data

    def wanted(self, name, within_s=5.0):
        """Whether a browser asked for picture `name` in the last within_s seconds."""
        return time.time() - self._asked.get(name, 0.0) < within_s

    def take_posts(self, path):
        """JSON bodies POSTed to `path` since the last call (oldest first)."""
        with self._lock:
            out = [d for p, d in self._posts if p == path]
            self._posts = [(p, d) for p, d in self._posts if p != path]
        return out

    def start(self):
        srv = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"          # keep-alive: no new connection per poll

            def log_message(self, *a):
                pass

            def _send(self, code, body=b"", ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0) or 0)
                raw = self.rfile.read(min(n, 4096)) if n else b""
                if self.path == "/stop":
                    if srv.on_stop is not None:
                        try:
                            srv.on_stop()
                        except Exception as e:             # report, don't kill the server
                            print(f"[server] stop failed: {e}")
                    with srv._lock:
                        srv._posts.append(("/goal", dict(clear=True)))
                    self._send(204)
                    return
                if self.path == "/replay":
                    if srv.replay is None:
                        self._send(404)
                        return
                    try:
                        data = json.loads(raw or b"{}")
                        a = data["action"]
                        if a == "pause":
                            srv.replay.pause()
                        elif a == "play":
                            srv.replay.play()
                        elif a == "seek":
                            srv.replay.seek(float(data["t"]))
                        else:
                            raise ValueError(a)
                    except (ValueError, KeyError, TypeError):
                        self._send(400)
                        return
                    self._send(200, json.dumps(srv.replay.state()).encode())
                    return
                if self.path not in ("/goal", "/cameras", "/sources"):
                    self._send(404)
                    return
                try:
                    data = json.loads(raw or b"{}")
                    if self.path == "/cameras":
                        data = dict(may_move=bool(data["may_move"]))
                    elif self.path == "/sources":
                        data = {k: bool(data[k]) for k in ("corners", "blankets", "tof", "unknown") if k in data}
                    elif not data.get("clear"):
                        data = dict(x=float(data["x"]), y=float(data["y"]))
                except (ValueError, KeyError, TypeError):
                    self._send(400)
                    return
                with srv._lock:
                    srv._posts.append((self.path, data))
                self._send(204)

            def do_GET(self):
                srv.requests += 1
                path, _, query = self.path.partition("?")
                if path == "/replay.json":
                    if srv.replay is None:
                        self._send(404)
                    else:
                        self._send(200, json.dumps(srv.replay.state()).encode())
                    return
                if path == "/scene.json":
                    q = dict(kv.split("=", 1) for kv in query.split("&") if "=" in kv)
                    with srv._lock:
                        body, t = srv._scene, srv._scene_t
                    if t is not None and q.get("since") == repr(t):
                        self._send(204)
                        return
                    self._send(200, body)
                elif path == "/history.json":
                    q = dict(kv.split("=", 1) for kv in query.split("&") if "=" in kv)
                    try:
                        after = float(q.get("after", "0"))
                    except ValueError:
                        after = 0.0
                    h = srv.history.after(after) if srv.history is not None else dict(start=0, rows=[], events=[])
                    self._send(200, json.dumps(h, separators=(",", ":")).encode())
                elif path == "/log.json":
                    lines = list(srv.log)[-200:]
                    self._send(200, json.dumps([[round(t, 1), s] for t, s in lines]).encode())
                elif path.startswith("/img/"):
                    name = path[len("/img/"):]
                    srv._asked[name] = time.time()
                    with srv._lock:
                        body = srv._images.get(name)
                    if body is None:
                        self._send(404)
                        return
                    self._send(200, body, "image/png" if name.endswith(".png") else "image/jpeg")
                elif path in ("/", "/index.html"):
                    self._send(200, open(os.path.join(STATIC, "index.html"), "rb").read(), "text/html")
                elif path.startswith("/static/"):
                    rel = os.path.normpath(path[len("/static/"):]).lstrip("/\\")
                    full = os.path.join(STATIC, rel)
                    if ".." in rel or not os.path.isfile(full):
                        self._send(404)
                        return
                    self._send(200, open(full, "rb").read(),
                               CTYPES.get(os.path.splitext(full)[1], "application/octet-stream"))
                else:
                    self._send(404)

        self.httpd = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True, name="http").start()
        return self


class Tee:
    """Wraps sys.stdout: prints as before and keeps each finished line in `sink` (a deque of
    (time, line)), so the dashboard can show what HQ printed. Safe from any thread."""

    def __init__(self, stream, sink):
        self.stream, self.sink, self.buf, self.lock = stream, sink, "", threading.Lock()

    def write(self, s):
        self.stream.write(s)
        with self.lock:
            self.buf += s
            while "\n" in self.buf:
                line, self.buf = self.buf.split("\n", 1)
                if line.strip():
                    self.sink.append((time.time(), line))
        return len(s)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, k):
        return getattr(self.stream, k)

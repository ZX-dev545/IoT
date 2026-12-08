"""Background reader for the CameraWebServer cameras.

Two modes:
- stream (default): the MJPEG stream (port 81, /stream). Keeps only the latest decoded
  frame and its arrival time, so the processing loop never works on a stale frame.
- snapshot (snapshot_hz set): one JPEG from /capture (port 80) per tick, all cameras on the
  same clock ticks. HQ only uses ~2 frames/s, but a stream sends 8-10/s; the camera's
  radio and JPEG encoder then run flat out and the ESP32-CAMs overheat and slow down
  (5 Dec 2026). Snapshots cut that work ~4x, and because every camera is asked at the same
  moment, the frames are close in time (the stamp is the request time, not arrival).
"""
import threading
import time
import urllib.request

import cv2
import numpy as np


def open_streams(cfg, names=None, snapshot_hz=None):
    out = []
    for c in cfg["cameras"]:
        if names is None or c["name"] in names:
            out.append(CamStream(c["name"], c["host"], stream_port=c.get("stream_port", 81),
                                 http_port=c.get("http_port", 80), snapshot_hz=snapshot_hz).start())
    return out


class CamStream:
    def __init__(self, name, host, timeout=5.0, stream_port=81, http_port=80, snapshot_hz=None):
        self.name = name
        self.host = host
        self.http_port = http_port
        self.url = f"http://{host}:{stream_port}/stream"
        self.timeout = timeout
        self._frame = None
        self._t = 0.0
        self._t_cap = (0.0, 0.0)     # when the latest picture was taken: no earlier, no later
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.fps = 0.0
        self.snapshot_hz = snapshot_hz
        run = self._run if not snapshot_hz else self._run_snapshots
        self.thread = threading.Thread(target=run, daemon=True, name=f"cam-{name}")

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self._stop.set()

    def latest(self):
        """(frame BGR, timestamp) or (None, 0)."""
        with self._lock:
            return self._frame, self._t

    def capture_window(self):
        """(earliest, latest) time the latest picture can have been taken. A snapshot is taken
        after it was asked for and before the camera answers (CameraWebServer grabs the frame,
        then sends the headers), however long the picture then takes to arrive; a streamed
        frame is taken within a sensor frame or so before it arrives."""
        with self._lock:
            return self._t_cap

    def wait_frame(self, timeout=30.0):     # a camera can take ~20 s to drop a previous client
        t0 = time.time()
        while time.time() - t0 < timeout:
            f, t = self.latest()
            if f is not None:
                return f, t
            time.sleep(0.05)
        raise TimeoutError(f"{self.name}: no frames from {self.url}")

    def control(self, var, val):
        """Set a sensor parameter via the web server's /control endpoint (port 80)."""
        urllib.request.urlopen(f"http://{self.host}:{self.http_port}/control?var={var}&val={val}",
                               timeout=self.timeout).read()

    def _resolve(self):
        """Windows' mDNS lookup of "camN.local" fails now and then, so look the name up once
        and reconnect by IP; look it up again only if the IP stops working."""
        import socket
        try:
            self._ip = socket.gethostbyname(self.host)
        except OSError:
            self._ip = None
        return self._ip

    def _run(self):
        self._ip, fails = None, 0
        while not self._stop.is_set():
            if self._ip is None or fails >= 3:
                self._resolve()
                fails = 0
            url = self.url.replace(self.host, self._ip, 1) if self._ip else self.url
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as r:
                    fails = 0
                    self._read_parts(r)
            except Exception as e:                     # camera reboot, Wi-Fi drop, ...
                fails += 1
                print(f"[{self.name}] stream error: {e}; reconnecting")
                time.sleep(1.0)

    def _run_snapshots(self):
        """One /capture per tick; ticks are multiples of the period on the wall clock, so
        every camera is asked at the same moment."""
        period = 1.0 / self.snapshot_hz
        self._ip, fails = None, 0
        n, t_fps = 0, time.time()
        while not self._stop.is_set():
            if self._ip is None or fails >= 3:
                self._resolve()
                fails = 0
            time.sleep(max(0.0, period - time.time() % period))
            host = self._ip or self.host
            t_req = time.time()
            try:
                with urllib.request.urlopen(f"http://{host}:{self.http_port}/capture",
                                            timeout=max(self.timeout, 15.0)) as r:  # weak links trickle
                    t_hdr = time.time()          # the camera answered: the frame was taken by now
                    jpg = r.read()
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    with self._lock:
                        self._frame, self._t, self._t_cap = img, t_req, (t_req, t_hdr)
                    n += 1
                fails = 0
            except Exception as e:
                fails += 1
                print(f"[{self.name}] capture error: {e}; retrying")
                time.sleep(0.5)
            if time.time() - t_fps > 2.0:
                self.fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()

    def _read_parts(self, r):
        buf = b""
        n, t_fps = 0, time.time()
        while not self._stop.is_set():
            chunk = r.read(4096)
            if not chunk:
                return
            buf += chunk
            # JPEG start/end markers delimit frames regardless of multipart headers.
            while True:
                a = buf.find(b"\xff\xd8")
                b = buf.find(b"\xff\xd9", a + 2)
                if a < 0 or b < 0:
                    break
                jpg, buf = buf[a:b + 2], buf[b + 2:]
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    with self._lock:
                        now = time.time()
                        self._frame, self._t, self._t_cap = img, now, (now - 0.15, now)
                    n += 1
            if len(buf) > 2_000_000:                   # resync on garbage
                buf = b""
            if time.time() - t_fps > 2.0:
                self.fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()

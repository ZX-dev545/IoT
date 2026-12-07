"""End-to-end test without hardware: two fake ESP32 MJPEG servers rendering a
synthetic room (two boxes + the robot marker), matching calibration files, and
an empty-floor background. Then `python -m hq --config tests/fake_config.json run`.

Run from the HQ folder:  python -m tests.fake_cams   (Ctrl+C to stop)
"""
import json
import os
import threading
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import cv2
import numpy as np

from hq.geometry import Camera
from hq.markers import aruco
from hq.robotcal import stop_corners_world
from tests.synthetic import look_at, render, K, W, H

HERE = os.path.dirname(os.path.abspath(__file__))
BOXES = [((0.6, 0.5, 0.0), (0.9, 0.7, 0.25)), ((1.4, 1.3, 0.0), (1.6, 1.6, 0.4))]
EYES = {"cam1": (-0.8, -0.6, 1.5), "cam2": (2.9, -0.7, 1.3)}
TARGET = (1.1, 1.0, 0.1)


def cameras():
    out = {}
    for n, e in EYES.items():
        R, t = look_at(e, TARGET)
        out[n] = Camera(n, K, np.zeros(5), (W, H), R, t)
    return out


def draw_marker(img, cam, cfg, xyyaw):
    r = cfg["robot"]
    mk = aruco.generateImageMarker(aruco.getPredefinedDictionary(getattr(aruco, r["dictionary"])),
                                   r["marker_id"], 600)
    mk = cv2.copyMakeBorder(mk, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)
    full = r["marker_mm"] / 1000 * 800 / 600
    uv, _ = cam.project(stop_corners_world(xyyaw, full, r["marker_height_mm"] / 1000))
    SS = 4
    src = np.array([[-.5, -.5], [799.5, -.5], [799.5, 799.5], [-.5, 799.5]], np.float32)
    Hm = cv2.getPerspectiveTransform(src, ((uv + 0.5) * SS - 0.5).astype(np.float32))
    big = cv2.warpPerspective(mk, Hm, (W * SS, H * SS), flags=cv2.INTER_LINEAR, borderValue=0)
    m = cv2.warpPerspective(np.full_like(mk, 255), Hm, (W * SS, H * SS), borderValue=0)
    big = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA).astype(float)
    a = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(float) / 255
    return (img * (1 - a) + big * a).astype(np.uint8)


# Stop-and-go, like a real run: drive 3 s to the next waypoint, stand still 2.5 s.
# HQ registers the cameras live from the stops (hq/livecal.py).
WAYPOINTS = [(0.3, 1.3, 1.6), (0.3, 0.3, 0.0), (1.2, 0.2, 0.8), (1.9, 0.6, 2.4), (1.0, 1.0, -2.0),
             (0.5, 1.7, -0.5), (1.9, 1.8, 3.0), (1.1, 0.4, -1.2), (0.2, 0.8, 2.0), (1.6, 1.1, 0.3)]
T0 = time.time()


def robot_at(t, move=3.0, wait=2.5):
    t = t - T0
    seg = move + wait
    i = int(t // seg) % len(WAYPOINTS)
    a, b = np.array(WAYPOINTS[i - 1]), np.array(WAYPOINTS[i])
    f = min(1.0, (t % seg) / move)
    d = (b[2] - a[2] + np.pi) % (2 * np.pi) - np.pi
    return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * d


FOLLOW = None          # pose file written by tests.fake_robot --pose-file


def robot_now(t):
    if FOLLOW:
        try:
            return tuple(json.load(open(FOLLOW)))
        except (OSError, ValueError):
            pass
    return robot_at(t)


def frame(cam, cfg, t, with_boxes=True):
    pose = robot_now(t)          # the shutter: where the robot is when the picture is asked for
    gray, _ = render(cam, BOXES if with_boxes else [])
    rng = np.random.default_rng(int(t * 10) % 1000)
    if with_boxes:
        gray = draw_marker(gray, cam, cfg, pose)
    gray = np.clip(gray + rng.normal(0, 2, gray.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def serve(cam, cfg, port):
    class H_(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/capture"):          # snapshot mode (config snapshot_hz)
                ok, jpg = cv2.imencode(".jpg", frame(cam, cfg, time.time()), [cv2.IMWRITE_JPEG_QUALITY, 90])
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg.tobytes())
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace;boundary=frame")
            self.end_headers()
            try:
                while True:
                    ok, jpg = cv2.imencode(".jpg", frame(cam, cfg, time.time()),
                                           [cv2.IMWRITE_JPEG_QUALITY, 90])
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
                    time.sleep(0.1)
            except ConnectionError:       # client went away (Windows: WinError 10053/10054)
                pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H_)
    threading.Thread(target=srv.serve_forever, daemon=True).start()


def main():
    global FOLLOW
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--follow", help="draw the robot where tests.fake_robot --pose-file says it is")
    FOLLOW = ap.parse_args().follow
    base = json.load(open(os.path.join(HERE, "..", "config.json")))
    cfg = dict(base)
    cfg["cameras"] = [{"name": "cam1", "host": "127.0.0.1", "stream_port": 8181, "http_port": 8181, "height_m": 1.5},
                      {"name": "cam2", "host": "127.0.0.1", "stream_port": 8182, "http_port": 8182, "height_m": 1.3}]
    cfg["calib_dir"] = "tests/fake_calib"
    cfg["region"] = None            # the world frame is the robot's first stop: let HQ size it
    cfg["viewer_port"] = 8010
    cfg["robot"] = dict(base["robot"], host="127.0.0.1")     # tests.fake_robot
    cfg["tof"] = dict(base.get("tof", {}), log_dir="tests/fake_logs")
    json.dump(cfg, open(os.path.join(HERE, "fake_config.json"), "w"), indent=2)
    cd = os.path.join(HERE, "fake_calib")
    os.makedirs(cd, exist_ok=True)
    for (n, cam), port in zip(cameras().items(), (8181, 8182)):
        json.dump(cam.to_dict(), open(os.path.join(cd, f"{n}.json"), "w"))
        cv2.imwrite(os.path.join(cd, f"{n}_background.png"), frame(cam, cfg, 0, with_boxes=False))
        serve(cam, cfg, port)
    print("fake cameras on :8181 and :8182; now run:\n"
          "  python -m hq --config tests/fake_config.json run")
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()

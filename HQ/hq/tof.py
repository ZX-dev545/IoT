"""Time-of-flight (VL53L1X) readings from the robot: receive, log, and carve free space.

The robot sends one UDP datagram per reading. A valid reading d means the
nearest surface inside the sensor's cone is d away, so the whole cone up to d
is empty. Those cones are subtracted from the visual hull, trimming two-view
bloat and deleting ghosts that sit in front of the robot.

Two conservative choices keep this from carving real obstacles:
  - the modelled cone is NARROWER than the sensor's real field of view, so the
    sensor has always seen everything inside the cone we carve;
  - each cone stops `margin` short of the measured distance (covers range
    noise and the robot moving between pose and reading).
"""
import csv
import json
import os
import socket
import threading
import time
from collections import deque

import numpy as np
import manifold3d as m3d


class ToFReceiver:
    def __init__(self, port, log_dir=None):
        self.port = port
        self._buf = deque(maxlen=400)                  # (t_recv, reading dict)
        self._lock = threading.Lock()
        self.count = 0
        self._log = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            path = os.path.join(log_dir, time.strftime("tof_%Y%m%d_%H%M%S.csv"))
            self._logf = open(path, "w", newline="")
            self._log = csv.writer(self._logf)
            self._log.writerow(["t_recv", "seq", "t_robot_ms", "d_mm", "status", "signal_mcps"])
            self.log_path = path

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="tof-udp").start()
        return self

    def _run(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("0.0.0.0", self.port))
        while True:
            data, _ = s.recvfrom(512)
            t = time.time()
            try:
                r = json.loads(data)
            except ValueError:
                continue
            with self._lock:
                self._buf.append((t, r))
                self.count += 1
            if self._log:
                self._log.writerow([f"{t:.3f}", r.get("seq"), r.get("t"), r.get("d"),
                                    r.get("st"), r.get("sig")])
                if self.count % 20 == 0:
                    self._logf.flush()

    def near(self, t, window=0.1):
        """Valid readings received within `window` s of time t."""
        with self._lock:
            return [r for tr, r in self._buf if abs(tr - t) <= window and r.get("st") == 0]

    def latest(self):
        with self._lock:
            return self._buf[-1] if self._buf else (0.0, None)


def sensor_ray(cfg, robot_xy, yaw):
    """Sensor origin and unit direction in world, from the robot pose.
    Mount offsets are relative to the marker centre, in the robot frame
    (x forward along the marker's +x axis, y left, z up from the floor)."""
    t = cfg["tof"]
    mx, my, mz = (v / 1000 for v in t["mount_mm"])
    c, s = np.cos(yaw), np.sin(yaw)
    origin = np.array([robot_xy[0] + c * mx - s * my, robot_xy[1] + s * mx + c * my, mz])
    a = yaw + np.radians(t.get("yaw_deg", 0.0))
    p = np.radians(t.get("pitch_deg", 0.0))
    d = np.array([np.cos(a) * np.cos(p), np.sin(a) * np.cos(p), np.sin(p)])
    return origin, d


def cone_solid(origin, direction, length, half_angle_rad, segments=24):
    """Solid cone, apex at origin, axis along direction, given length."""
    r = length * np.tan(half_angle_rad)
    cone = m3d.Manifold.cylinder(length, 0.0, r, segments)        # apex at z=0, opens toward +z
    z = direction / np.linalg.norm(direction)
    helper = np.array([0, 0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0, 0])
    x = np.cross(helper, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.column_stack([x, y, z, origin])                        # 3x4: local -> world
    return cone.transform(T)


class FreeSpace:
    """Accumulates carved cones (static-scene assumption) with a cap and a
    minimum robot motion between cones, so the union stays cheap."""

    def __init__(self, cfg):
        t = cfg["tof"]
        self.half = np.radians(t["model_half_angle_deg"])
        self.margin = t["margin_mm"] / 1000
        self.min_move = t.get("min_move_mm", 20) / 1000
        self.min_turn = np.radians(t.get("min_turn_deg", 3))
        self.cones = deque(maxlen=t.get("max_cones", 200))
        self._last = None
        self._union = None
        self.last_beam = None

    def reset(self):
        self.cones.clear(); self._last = None; self._union = None

    def add(self, cfg, robot, d_mm):
        origin, direction = sensor_ray(cfg, robot["pos"], robot["yaw"])
        d = d_mm / 1000
        self.last_beam = (origin, origin + d * direction)
        L = d - self.margin
        if L < 0.05:
            return False
        key = np.r_[robot["pos"][:2], robot["yaw"]]
        if self._last is not None:
            moved = np.linalg.norm(key[:2] - self._last[:2])
            turned = abs((key[2] - self._last[2] + np.pi) % (2 * np.pi) - np.pi)
            if moved < self.min_move and turned < self.min_turn:
                return False
        self._last = key
        self.cones.append(cone_solid(origin, direction, L, self.half))
        self._union = None
        return True

    def solid(self):
        if not self.cones:
            return None
        if self._union is None:
            self._union = m3d.Manifold.batch_boolean(list(self.cones), m3d.OpType.Add)
        return self._union

"""Fake robot: speaks the same UDP protocol as firmware/Robot/Robot.ino, so HQ's
robot link, `python -m hq drive` and (later) the planner can be tested without hardware.

It integrates a differential-drive model from the wheel commands, honours each
command's time limit like the firmware does, and prints the pose.

Run from HQ:  python -m tests.fake_robot [--blocked]
Then:         python -m hq --config tests/fake_config.json drive
--blocked pretends an obstacle is 100 mm in front, so forward commands are refused.
--pose-file F writes the pose (x, y, yaw in the fake room's frame) to F for
tests.fake_cams --follow F, which then draws the marker there: a closed loop. With it the
robot also lives in fake_cams' room: its time-of-flight beam (mount from the config) is
cast against the boxes and sent to UDP 5005 at 20 Hz like the firmware, forward motion
stops and is refused under TOF_STOP_MM like the firmware, and the boxes are solid.
"""
import json
import os
import argparse
import math
import socket
import time

WHEEL_BASE_M = 0.14        # distance between the wheels
TOP_SPEED_M_S = 0.30       # wheel speed at command 1.0
MAX_CMD_MS = 1000
TOF_STOP_MM = 150          # firmware/Robot/robot_config.h
TOF_MAX_MM = 2000          # VL53L0X long-range mode
BODY_R = 0.09              # marker centre may come no closer than this to a box (body half-width)


def ray_box(o, d, lo, hi):
    """Distance along unit ray o + s*d to the axis-aligned box, or None (slab method)."""
    t0, t1 = 0.0, float("inf")
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if not lo[k] <= o[k] <= hi[k]:
                return None
            continue
        a, b = (lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return t0 if t0 <= t1 else None


class FakeRobot:
    def __init__(self, blocked=False, start=(0.0, 0.0, 0.0), room=None, tof=None):
        self.x, self.y, self.yaw = start
        self.room, self.tof = room or [], tof      # boxes [(lo, hi)], cfg["tof"]
        self.tof_mm = None
        self.l = self.r = 0.0
        self.until = 0.0
        self.blocked = blocked
        self.last_seq = None
        self.t = time.time()

    def step(self):
        now = time.time()
        if now >= self.until:
            self.l = self.r = 0.0
        dt, self.t = now - self.t, now
        vl, vr = self.l * TOP_SPEED_M_S, self.r * TOP_SPEED_M_S
        v, w = (vl + vr) / 2, (vr - vl) / WHEEL_BASE_M
        if self.tof is not None:
            self.tof_mm = self.read_tof()
            if self.tof_mm is not None and self.tof_mm < TOF_STOP_MM and self.l + self.r > 0:
                self.l = self.r = 0.0                    # firmware: stop when too close
        yaw = self.yaw + w * dt
        x, y = self.x + v * math.cos(yaw) * dt, self.y + v * math.sin(yaw) * dt
        if not any(lo[0] - BODY_R < x < hi[0] + BODY_R and lo[1] - BODY_R < y < hi[1] + BODY_R
                   for lo, hi in self.room):
            self.x, self.y = x, y                        # boxes are solid
        self.yaw = yaw

    def read_tof(self):
        """mm to the nearest box along the beam, or None beyond range (like hq.tof.sensor_ray)."""
        mx, my, mz = (v / 1000 for v in self.tof["mount_mm"])
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        o = (self.x + c * mx - s * my, self.y + s * mx + c * my, mz)
        a = self.yaw + math.radians(self.tof.get("yaw_deg", 0.0))
        p = math.radians(self.tof.get("pitch_deg", 0.0))
        d = (math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), math.sin(p))
        hits = [h for lo, hi in self.room if (h := ray_box(o, d, lo, hi)) is not None]
        mm = 1000 * min(hits) if hits else None
        return mm if mm is not None and mm <= TOF_MAX_MM else None

    def blocked_now(self):
        return self.blocked or (self.tof_mm is not None and self.tof_mm < TOF_STOP_MM)

    def handle(self, text):
        p = text.split()
        if len(p) < 2:
            return None
        op, seq = p[0], int(p[1])
        stale = self.last_seq is not None and 0 <= self.last_seq - seq < 1000
        if not stale:
            self.last_seq = seq
        extra = 0
        if op == "S":
            self.l = self.r = 0.0
        elif op == "D" and len(p) == 5 and not stale:
            l, r = (max(-1.0, min(1.0, float(v))) for v in p[2:4])
            ms = max(0, min(MAX_CMD_MS, int(p[4])))
            if self.blocked_now() and l + r > 0:
                self.l = self.r = 0.0
                extra = 4
            else:
                self.l, self.r, self.until = l, r, time.time() + ms / 1000
        flags = 1 | (2 if self.blocked_now() else 0) | extra | 8
        mm = 100 if self.blocked else (int(self.tof_mm) if self.tof_mm is not None else 8190)
        return f"A {seq} {flags} {mm} 0 {int(time.time() * 1000) % 2**32}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5006)
    ap.add_argument("--blocked", action="store_true")
    ap.add_argument("--pose-file")
    ap.add_argument("--start", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "YAW"))
    a = ap.parse_args()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", a.port))
    s.settimeout(0.05)
    room = tof = None
    if a.pose_file:                       # live in fake_cams' room, with its time-of-flight
        from tests.fake_cams import BOXES
        here = os.path.dirname(os.path.abspath(__file__))
        tof = json.load(open(os.path.join(here, "fake_config.json")))["tof"]
        room = BOXES
    bot = FakeRobot(a.blocked, a.start, room, tof)
    tof_to, tof_seq, tof_next = None, 0, 0.0
    print(f"fake robot on udp 127.0.0.1:{a.port}" + ("  (blocked)" if a.blocked else ""))
    last_print = 0.0
    while True:
        try:
            data, addr = s.recvfrom(128)
            bot.step()
            out = bot.handle(data.decode(errors="replace"))
            if out:
                s.sendto(out.encode(), addr)
                tof_to = (addr[0], tof["udp_port"]) if tof else None   # firmware: last commander
        except (socket.timeout, ConnectionResetError):
            pass
        bot.step()
        if tof_to and time.time() >= tof_next:
            tof_next = time.time() + 0.05
            mm = bot.tof_mm
            s.sendto(json.dumps({"seq": tof_seq, "t": int(time.time() * 1000) % 2**32,
                                 "d": 8190 if mm is None else int(mm), "st": 2 if mm is None else 0,
                                 "sig": 1.5}).encode(), tof_to)
            tof_seq += 1
        if a.pose_file:
            tmp = a.pose_file + ".tmp"
            json.dump([bot.x, bot.y, bot.yaw], open(tmp, "w"))
            try:
                os.replace(tmp, a.pose_file)
            except PermissionError:       # Windows: the cameras are reading it; next time
                pass
        if time.time() - last_print > 0.5:
            last_print = time.time()
            print(f"\r  x {bot.x:+.2f} m  y {bot.y:+.2f} m  yaw {math.degrees(bot.yaw):+6.1f} deg"
                  f"  wheels {bot.l:+.2f} {bot.r:+.2f}   ", end="", flush=True)


if __name__ == "__main__":
    main()

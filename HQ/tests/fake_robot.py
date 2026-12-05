"""Fake robot: speaks the same UDP protocol as firmware/Robot/Robot.ino, so HQ's
robot link, `python -m hq drive` and (later) the planner can be tested without hardware.

It integrates a differential-drive model from the wheel commands, honours each
command's time limit like the firmware does, and prints the pose.

Run from HQ:  python -m tests.fake_robot [--blocked]
Then:         python -m hq --config tests/fake_config.json drive
--blocked pretends an obstacle is 100 mm in front, so forward commands are refused.
"""
import argparse
import math
import socket
import time

WHEEL_BASE_M = 0.14        # distance between the wheels
TOP_SPEED_M_S = 0.30       # wheel speed at command 1.0
MAX_CMD_MS = 1000


class FakeRobot:
    def __init__(self, blocked=False):
        self.x = self.y = self.yaw = 0.0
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
        self.yaw += w * dt
        self.x += v * math.cos(self.yaw) * dt
        self.y += v * math.sin(self.yaw) * dt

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
            if self.blocked and l + r > 0:
                self.l = self.r = 0.0
                extra = 4
            else:
                self.l, self.r, self.until = l, r, time.time() + ms / 1000
        flags = 1 | (2 if self.blocked else 0) | extra | 8
        mm = 100 if self.blocked else 1500
        return f"A {seq} {flags} {mm} 0 {int(time.time() * 1000) % 2**32}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5006)
    ap.add_argument("--blocked", action="store_true")
    a = ap.parse_args()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", a.port))
    s.settimeout(0.05)
    bot = FakeRobot(a.blocked)
    print(f"fake robot on udp 127.0.0.1:{a.port}" + ("  (blocked)" if a.blocked else ""))
    last_print = 0.0
    while True:
        try:
            data, addr = s.recvfrom(128)
            bot.step()
            out = bot.handle(data.decode(errors="replace"))
            if out:
                s.sendto(out.encode(), addr)
        except (socket.timeout, ConnectionResetError):
            pass
        bot.step()
        if time.time() - last_print > 0.5:
            last_print = time.time()
            print(f"\r  x {bot.x:+.2f} m  y {bot.y:+.2f} m  yaw {math.degrees(bot.yaw):+6.1f} deg"
                  f"  wheels {bot.l:+.2f} {bot.r:+.2f}   ", end="", flush=True)


if __name__ == "__main__":
    main()

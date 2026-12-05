"""Live registration without an extrinsics phase (hq/livecal.py), in simulation.

Two cameras at arbitrary spots; the robot drives around and pauses. Halfway through,
cam2 is moved somewhere else. Checks camera and robot accuracy against the truth,
expressed in the world frame LiveCal uses (the robot's first pose).
Run from the HQ folder:  python -m tests.livecal_sim [--px-noise 0.3]
"""
import json
import sys
import time

import numpy as np

from hq.geometry import Camera
from hq.livecal import LiveCal, _corners_world, _rz
from tests.synthetic import look_at, W, H

K = np.array([[752.0, 0, 400], [0, 752.0, 300], [0, 0, 1]])   # the real cameras' intrinsics
cfg = json.load(open("config.json"))
s = cfg["robot"]["marker_mm"] / 1000
h = cfg["robot"]["marker_height_mm"] / 1000
noise = float(sys.argv[sys.argv.index("--px-noise") + 1]) if "--px-noise" in sys.argv else 0.3
rng = np.random.default_rng(3)

# Room frame: the robot starts at (0.3, 0.2) facing 40 deg. LiveCal's world = that pose.
def set_origin(x):
    global start, Rs, ps
    start = np.array(x, float)
    Rs, ps = _rz(start[2]), np.array([start[0], start[1], 0.0])
set_origin([0.3, 0.2, np.radians(40)])
def room_to_world_cam(R, t):           # camera pose in room frame -> in the robot-start frame
    return R @ Rs, t + R @ ps
def room_to_world_xy(x):
    d = Rs.T @ (np.array([x[0], x[1], 0]) - ps)
    return np.array([d[0], d[1], x[2] - start[2]])

def make_cam(eye, target):
    R, t = look_at(eye, target)
    return Camera("c", K, np.zeros(5), (W, H), R, t)

layouts = {
    "first": [((-0.3, -0.6, 2.1), (0.8, 0.7, 0)), ((0.6, -0.4, 2.05), (0.3, 1.0, 0))],   # ~like the real rig
    "cam2 moved": [((-0.3, -0.6, 2.1), (0.8, 0.7, 0)), ((2.4, 1.6, 1.8), (0.6, 0.5, 0))],
}

def observe(true_cams, x):
    out = []
    for c in true_cams:
        uv, z = c.project(_corners_world(x, s, h))
        ok = np.all(z > 0) and np.all((uv > 5) & (uv < [W - 5, H - 5]))
        side = np.linalg.norm(uv[1] - uv[0]) if ok else 0
        out.append(uv + rng.normal(0, noise, uv.shape) if ok and side > 14 else None)
    return out

def run_phase(lc, true_cams, n_stops, first=False, quiet=False):
    xs = [start] if first else []
    xs += [np.array([rng.uniform(-0.3, 1.5), rng.uniform(0.0, 1.5), rng.uniform(-np.pi, np.pi)])
           for _ in range(n_stops)]
    t = time.time()
    for x in xs:
        o = observe(true_cams, x)
        # the robot drives there (moving: not still), then pauses for ~1.5 s at 2 Hz
        lc.update([None if c is None else c + 5.0 for c in o], now=t); t += 0.5
        for _ in range(3):
            ep = lc.epoch
            kf = lc.update([None if c is None else c + rng.normal(0, 0.1, c.shape) for c in o], now=t); t += 0.5
            if kf and lc.epoch != ep:
                set_origin(x)                # the map restarted here: truth follows the new frame
                print(f"  (map restarted at room pose {np.round(x, 2)})")
    return xs

def report(lc, true_cams, label):
    print(f"--- {label}: {lc.status()}")
    for k, (c, tc, r) in enumerate(zip(lc.cams, true_cams, lc.registered)):
        if not r:
            print(f"  {c.name}: not registered"); continue
        Rt, tt = room_to_world_cam(tc.R, tc.t)
        Ct = -Rt.T @ tt
        rot = np.degrees(np.arccos(np.clip((np.trace(c.R @ Rt.T) - 1) / 2, -1, 1)))
        print(f"  {c.name}: centre error {np.linalg.norm(c.centre - Ct) * 1000:.0f} mm, rotation {rot:.2f} deg")
    errs = []
    for _ in range(40):
        x = np.array([rng.uniform(-0.3, 1.5), rng.uniform(0, 1.5), rng.uniform(-np.pi, np.pi)])
        rp = lc.pose(observe(true_cams, x))
        if rp is not None:
            errs.append(np.linalg.norm(rp[0][:2] - room_to_world_xy(x)[:2]))
    if errs:
        print(f"  robot position error: median {np.median(errs) * 1000:.0f} mm, 90% {np.percentile(errs, 90) * 1000:.0f} mm "
              f"({len(errs)}/40 seen)")

cams = [Camera("cam1", K, np.zeros(5), (W, H)), Camera("cam2", K, np.zeros(5), (W, H))]
lc = LiveCal(cfg, cams, log=lambda m: None if "keyframe" in m else print(m))
true1 = [make_cam(*e) for e in layouts["first"]]
t0 = time.time()
run_phase(lc, true1, 3, first=True)
report(lc, true1, "after 4 stops")
run_phase(lc, true1, 21)
report(lc, true1, "after 25 stops")
print(f"  (bundle adjustment time per keyframe ~{(time.time() - t0) / max(len(lc.stops), 1) * 1000:.0f} ms)")

true2 = [make_cam(*e) for e in layouts["cam2 moved"]]
run_phase(lc, true2, 6)
report(lc, true2, "cam2 moved, 6 stops later")
run_phase(lc, true2, 20)
report(lc, true2, "cam2 moved, 26 stops later")

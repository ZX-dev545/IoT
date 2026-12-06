"""Live registration (hq/livecal.py) replayed on the real lab stops (calib/stops.npz).

The 35 marker stops recorded in the lab are fed to LiveCal in the order they were taken,
as a robot that drives, then stands still for ~1.5 s at 2 Hz. After selected keyframes the
live camera poses are compared with the offline bundle adjustment (calib/cam*.json):
cam2's pose relative to cam1, and each camera's height. The world frames differ (LiveCal's
starts at the first stop), so only frame-free quantities are compared.

Result (5 Dec 2026): both cameras registered after 3 stops; within 0.7 deg / 29 mm of the
offline solution after 10 stops and 0.4 deg / 18 mm after all 35. So the separate
extrinsics phase isn't needed: the cameras register themselves while the robot drives.
Run from the HQ folder:  python -m tests.livecal_replay
"""
import json

import numpy as np

from hq.calibrate import load_cameras
from hq.geometry import Camera
from hq.livecal import LiveCal


def ang(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def relative(c1, c2):
    """cam2's pose in cam1's frame (independent of the world frame)."""
    R = c2.R @ c1.R.T
    return R, c2.t - R @ c1.t


def compare(live, ref):
    R, t = relative(*live)
    Rr, tr = relative(*ref)
    return (ang(R @ Rr.T), 1000 * np.linalg.norm(t - tr),
            [1000 * (a.centre[2] - b.centre[2]) for a, b in zip(live, ref)])


def main():
    cfg = json.load(open("config.json"))
    cfg["calib_dir"] = "calib"
    d = np.load("calib/stops.npz")
    stops, h_mm = d["stops"], float(d["marker_height_mm"])
    cfg["robot"] = dict(cfg["robot"], marker_height_mm=h_mm)   # the stops were taken with the marker flat
    ref = load_cameras(cfg)
    print(f"{len(stops)} real stops, marker {cfg['robot']['marker_mm']} mm at {h_mm:.0f} mm; "
          f"offline solution: cameras {1000 * np.linalg.norm(ref[0].centre - ref[1].centre):.0f} mm apart")
    lc = LiveCal(cfg, [Camera(c.name, c.K, c.dist, c.size) for c in ref],
                 log=lambda m: None if "keyframe" in m else print("   ", m))
    rng = np.random.default_rng(0)
    t = 0.0
    for k, s in enumerate(stops):
        obs = [s[0], s[1]]
        lc.update([None, None], now=t)                                  # driving (between stops)
        t += 0.5
        for _ in range(3):                                              # stands still ~1.5 s
            lc.update([o + rng.normal(0, 0.15, o.shape) for o in obs], now=t)
            t += 0.5
        if k + 1 in (2, 3, 4, 6, 8, 10, 15, 20, 25, 35):
            st = lc.status()
            if all(lc.registered):
                a, dmm, h = compare(lc.cams, ref)
                sg = [lc.sigma[i] for i in range(2)]
                if all(x is not None for x in sg):
                    sp = 1000 * np.hypot(sg[0][0], sg[1][0])
                    sa = np.degrees(np.hypot(sg[0][1], sg[1][1]))
                    claim = f"; reported uncertainty (1 sigma) {sa:.2f} deg / {sp:.0f} mm"
                else:
                    claim = "; no uncertainty yet"
                print(f"  after {k + 1:2d} stops: {st['keyframes']:2d} keyframes, rms {st['rms_px']} px; "
                      f"cam2 relative to cam1 off by {a:.2f} deg / {dmm:.0f} mm{claim}")
            else:
                print(f"  after {k + 1:2d} stops: registered {st['registered']}")
    print(f"  settled cameras: {[c.name for c in lc.settled()]}")


if __name__ == "__main__":
    main()

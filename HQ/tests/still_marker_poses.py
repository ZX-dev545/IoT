"""Camera poses from a long stretch of the robot standing still (a recorded run).

When the robot didn't move enough for live registration (recordings/20261206_160438: three
stops in 4 minutes, then 55 minutes standing still), each camera can still be placed
relative to the marker from its own view: one planar PnP per camera. A ~25 px marker leaves
the angles rough, so the corners are averaged over every frame of the stretch (noise falls
as 1/sqrt(n)), and the remaining uncertainty is estimated from the spread across frames
and the PnP Jacobian, for the map to blur by.

Writes <run>/still_poses.json: per camera R, t, sigma (m, rad), frames used. World frame
as live registration: origin under the marker, x along the robot's heading, z up.

Run from HQ:  python -m tests.still_marker_poses recordings/<run> [--from-min 5]
"""
import argparse
import json
import os

import cv2
import numpy as np

from hq.__main__ import load_config
from hq.calibrate import load_cameras
from hq.livecal import LiveCal
from hq.markers import robot_detector, detect_robot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--from-min", type=float, default=5.0)
    ap.add_argument("--step", type=int, default=5, help="use every n-th tick")
    a = ap.parse_args()
    cfg = load_config("config.json")
    cams = load_cameras(cfg, need_pose=False)
    det = robot_detector(cfg)
    lc = LiveCal(cfg, cams, log=lambda m: None)
    ticks = [json.loads(l) for l in open(os.path.join(a.run, "scene.jsonl"))]
    t0 = ticks[0]["t"]
    ticks = [tk for tk in ticks if tk["t"] - t0 >= 60 * a.from_min][::a.step]
    obs = {c.name: {} for c in cams}
    for tk in ticks:
        for k, c in enumerate(cams):
            im = cv2.imread(os.path.join(a.run, c.name, f"raw_{tk['i']:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
            cs = None if im is None else detect_robot(det, cfg, im)
            if cs is not None:
                obs[c.name][round(tk["frame_t"][k], 3)] = np.asarray(cs, float)   # one per frame
    out = {}
    for c in cams:
        O = np.array(list(obs[c.name].values()))
        if len(O) < 10:
            print(f"{c.name}: only {len(O)} frames with the marker; skipped")
            continue
        med = np.median(O, axis=0)
        keep = np.abs(O - med).max(axis=(1, 2)) < 2.0          # drop a frame where it moved
        O = O[keep]
        mean = O.mean(axis=0)
        spread = float(O.std(axis=0).mean())                    # per-corner noise (px)
        Rcm, tcm = lc._pnp_marker_to_cam(c, mean.astype(np.float64))
        p = np.array([0.0, 0.0, lc.h])                          # marker = world origin, heading +x
        R, t = Rcm, tcm - Rcm @ p
        # Uncertainty: perturb the averaged corners by their standard error plus the corner
        # bias seen live (~0.5 px blur shrink, robotcal.py), and see how far the pose moves.
        se = np.hypot(spread / np.sqrt(len(O)), 0.5)
        rng = np.random.default_rng(0)
        cs_, ang = [], []
        for _ in range(200):
            Rk, tk_ = lc._pnp_marker_to_cam(c, (mean + rng.normal(0, se, mean.shape)).astype(np.float64))
            Rw, tw = Rk, tk_ - Rk @ p
            cs_.append(-Rw.T @ tw)
            ang.append(np.degrees(np.arccos(np.clip((np.trace(Rw @ R.T) - 1) / 2, -1, 1))))
        cs_ = np.array(cs_)
        centre = -R.T @ t
        sig_pos = float(np.sqrt(((cs_ - centre) ** 2).sum(1).mean()))
        sig_ang = float(np.radians(np.sqrt(np.mean(np.square(ang)))))
        out[c.name] = dict(R=R.tolist(), t=t.tolist(), sigma=[sig_pos, sig_ang], frames=int(len(O)),
                           corner_noise_px=round(spread, 3))
        side = float(np.mean(np.linalg.norm(np.roll(mean, -1, 0) - mean, axis=1)))
        print(f"{c.name}: {len(O)} frames, marker {side:.0f} px, corner noise {spread:.2f} px; "
              f"centre {np.round(centre, 2)} m, uncertainty ±{100 * sig_pos:.0f} cm, "
              f"±{np.degrees(sig_ang):.1f}°")
    json.dump(out, open(os.path.join(a.run, "still_poses.json"), "w"), indent=1)
    if len(out) == 2:
        (n1, a1), (n2, a2) = out.items()
        C = [-np.array(v["R"]).T @ np.array(v["t"]) for v in (a1, a2)]
        print(f"baseline {n1}-{n2}: {np.linalg.norm(C[0] - C[1]):.2f} m")


if __name__ == "__main__":
    main()

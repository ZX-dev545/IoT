"""Self-calibration (hq/selfcal.py) on two real frames, one per camera, taken at the same time.

Reference: each camera's pose from its own view of the robot marker (planar PnP, one frame,
so itself only good to a few cm / degrees with a 30-50 px marker). The floor alignment
doesn't use that: it only borrows 'down' and the height scale from the marker, so the
relative yaw and the distance between the cameras are an independent check.

Run from the HQ folder:  python -m tests.selfcal_room cam1.jpg cam2.jpg [overlay.png]
"""
import json
import os
import sys

import cv2
import numpy as np

from hq import selfcal
from hq.__main__ import load_config
from hq.geometry import Camera
from hq.markers import robot_detector, detect_robot
from tests.selfcal_sim import describe


def pnp_pose(corners, K, side, hm):
    """Camera <- world and centre, world = robot frame on the floor (marker at height hm)."""
    obj = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * side / 2
    _, rv, tv = cv2.solvePnP(obj, corners.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    R, _ = cv2.Rodrigues(rv)
    t = tv.ravel() - R @ np.array([0, 0, hm])
    return R, -R.T @ t


def main(p1, p2, out=None):
    cfg = load_config("config.json")
    r = cfg["robot"]
    side, hm = r["marker_mm"] / 1000, r["marker_height_mm"] / 1000
    det = robot_detector(cfg)
    grays, Ks, corners, masks = [], [], [], []
    for name, p in (("cam1", p1), ("cam2", p2)):
        cam = Camera.from_dict(json.load(open(os.path.join(cfg["calib_dir"], f"{name}.json"))))
        g = cv2.cvtColor(cam.undistort(cv2.imread(p)), cv2.COLOR_BGR2GRAY)
        cr = detect_robot(det, cfg, g)
        m = np.full(g.shape, 255, np.uint8)
        if cr is not None:                         # the robot (about 3x the marker) isn't floor
            ctr = cr.mean(0)
            cv2.fillConvexPoly(m, ((cr - ctr) * 3.5 + ctr).astype(np.int32), 0)
        print(f"{name}: marker {'not seen' if cr is None else f'{np.linalg.norm(cr[1] - cr[0]):.0f} px'}")
        grays.append(g); Ks.append(cam.K); corners.append(cr); masks.append(m)
    out_ = selfcal.solve(grays, Ks, marker=dict(corners=corners, side=side, height=hm), masks=masks,
                         log=lambda s: print("  " + s))
    b = out_["best"]
    est = describe(b["R1"], b["C1"], b["R2"], b["C2"])
    print(f"\nfloor alignment: NCC {b['ncc']:.3f} over {b['neff']:.0f} independent samples (SE {b['se']:.3f}); "
          f"{out_['likely']['n']} likely poses (spread {out_['likely']['rot_deg']:.1f} deg, "
          f"{100 * out_['likely']['pos_m']:.1f} cm); ambiguous: {out_['ambiguous']}")
    if all(c is not None for c in corners):
        ref = [pnp_pose(c, K, side, hm) for c, K in zip(corners, Ks)]
        refd = describe(ref[0][0], ref[0][1], ref[1][0], ref[1][1])
        print("\n          self-cal    marker PnP (one frame)")
        for k in ("h1", "h2", "sep"):
            print(f"  {k:5s}  {est[k]:7.3f} m   {refd[k]:7.3f} m   diff {100 * (est[k] - refd[k]):+.1f} cm")
        for k in ("tilt1", "tilt2", "yaw"):
            print(f"  {k:5s}  {est[k]:7.1f} deg {refd[k]:7.1f} deg diff {est[k] - refd[k]:+.1f} deg")
    else:
        for k, v in est.items():
            print(f"  {k}: {v:.3f}")
    if out:
        cv2.imwrite(out, selfcal.overlay(out_["views"]))
        print("overlay:", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])

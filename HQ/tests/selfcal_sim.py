"""Self-calibration (hq/selfcal.py) in the virtual room: two cameras, one frame each, no
calibration step. Compares the found poses with the true ones.

Frame-free comparisons: each camera's height and tilt, the distance between the cameras,
and the angle between their viewing directions seen from above (relative yaw).
Run from the HQ folder:  python -m tests.selfcal_sim
"""
import os

import cv2
import numpy as np

from hq import selfcal
from hq.geometry import Camera
from tests.synthetic import K, W, H, look_at, render
import tests.fake_cams as fc

SIDE = 0.085                             # black square of the marker (card is 800/600 of it)
HM = 0.076
LAYOUTS = {
    "fake_cams (as HQ tests)": ((-0.8, -0.6, 1.5), (2.9, -0.7, 1.3), (1.1, 1.0, 0.1)),
    "steep + shallow": ((1.0, -0.4, 2.0), (2.6, 1.8, 1.1), (1.1, 1.0, 0.0)),
    "close together": ((-0.3, -0.5, 1.6), (0.9, -0.7, 1.4), (1.0, 1.0, 0.0)),
}
ROBOT = (1.05, 0.55, 0.4)


def describe(R1, C1, R2, C2):
    """Heights, tilts (deg below horizontal), separation, relative yaw (deg)."""
    out = {}
    fw = []
    for k, (R, C) in enumerate(((R1, C1), (R2, C2))):
        z = R[2]                                  # optical axis in world
        out[f"h{k + 1}"] = C[2]
        out[f"tilt{k + 1}"] = np.degrees(np.arcsin(-z[2]))
        fw.append(z[:2] / np.linalg.norm(z[:2]))
    out["sep"] = np.linalg.norm(C1 - C2)
    out["yaw"] = np.degrees(np.arccos(np.clip(fw[0] @ fw[1], -1, 1)))
    return out


def main():
    cfg = {"robot": {"dictionary": "DICT_4X4_50", "marker_id": 42, "marker_mm": 85.0, "marker_height_mm": 76}}
    from hq.markers import robot_detector, detect_robot
    det = robot_detector(cfg)
    for name, (e1, e2, tgt) in LAYOUTS.items():
        cams = []
        for n, e in (("cam1", e1), ("cam2", e2)):
            R, t = look_at(e, tgt)
            cams.append(Camera(n, K, np.zeros(5), (W, H), R, t))
        grays, corners, masks = [], [], []
        for j, c in enumerate(cams):
            g, _ = render(c, fc.BOXES)
            g = fc.draw_marker(g, c, cfg, ROBOT)
            g = np.clip(g + np.random.default_rng(j).normal(0, 2, g.shape), 0, 255).astype(np.uint8)
            cr = detect_robot(det, cfg, g)
            m = np.full(g.shape, 255, np.uint8)
            if cr is not None:                     # the robot isn't floor
                ctr = cr.mean(0)
                cv2.fillConvexPoly(m, ((cr - ctr) * 2.5 + ctr).astype(np.int32), 0)
            grays.append(g); corners.append(cr); masks.append(m)
        print(f"\n=== {name} ===")
        try:
            out = selfcal.solve(grays, [K, K], marker=dict(corners=corners, side=SIDE, height=HM),
                                masks=masks, log=lambda s: print("  " + s))
        except RuntimeError as e:
            print("  FAILED:", e)
            continue
        b = out["best"]
        est = describe(b["R1"], b["C1"], b["R2"], b["C2"])
        tru = describe(cams[0].R, cams[0].centre, cams[1].R, cams[1].centre)
        print(f"  NCC {b['ncc']:.3f} (SE {b['se']:.3f}, {b['neff']:.0f} independent samples); "
              f"{out['likely']['n']} likely poses, spread {out['likely']['rot_deg']:.1f} deg / "
              f"{100 * out['likely']['pos_m']:.1f} cm; ambiguous: {out['ambiguous']}")
        for k in ("h1", "h2", "sep"):
            print(f"  {k:5s} true {tru[k]:.3f} m   found {est[k]:.3f} m   error {100 * (est[k] - tru[k]):+.1f} cm")
        for k in ("tilt1", "tilt2", "yaw"):
            print(f"  {k:5s} true {tru[k]:6.1f} deg found {est[k]:6.1f} deg error {est[k] - tru[k]:+.1f} deg")
        out_dir = os.path.join("..", "Footage", "virtual")
        if os.path.isdir(out_dir):
            cv2.imwrite(os.path.join(out_dir, f"fig13_selfcal_sim_{name.split()[0]}.png"), selfcal.overlay(out["views"]))


if __name__ == "__main__":
    main()

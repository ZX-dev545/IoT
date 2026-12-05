"""Floor-parallax obstacle masks (hq/parallax.py) on the synthetic room, no background.

Renders both fake cameras (two boxes + robot marker on a textured floor), perturbs the
camera poses the way the marker calibration is off (a few px on the floor), refines the
floor mapping on texture, and scores the masks against the true box silhouettes.
Run from the HQ folder:  python -m tests.parallax_sim   (writes tests/parallax_sim.jpg)
"""
import json
import time

import cv2
import numpy as np

from hq.geometry import Camera
from hq.parallax import floor_homography, refine_floor_homography, parallax_mask
from tests.fake_cams import cameras, frame, BOXES
from tests.synthetic import render

cfg = json.load(open("config.json"))
cams = list(cameras().values())
t = time.time()
grays = [cv2.cvtColor(frame(c, cfg, t), cv2.COLOR_BGR2GRAY) for c in cams]
truth = []
for c in cams:
    _, mask = render(c, BOXES)                # nonzero where a box is seen
    truth.append(mask > 0)

def pert(c, deg=0.6, mm=25, seed=0):
    r = np.random.default_rng(seed)
    dR = cv2.Rodrigues(np.radians(deg) * r.normal(size=3) / np.sqrt(3))[0]
    return Camera(c.name, c.K, c.dist, c.size, dR @ c.R, c.t + r.normal(0, mm / 1000, 3))

def score(m, tr, over):
    m = (m > 0) & over
    tr = tr & over
    tp = (m & tr).sum()
    return tp / max(tr.sum(), 1), tp / max(m.sum(), 1)

est = [pert(cams[0], seed=1), pert(cams[1], seed=2)]
for label, cs in (("true poses", cams), ("poses ~0.6 deg / 25 mm off", est)):
    H0 = floor_homography(cs[0], cs[1])
    Ht = floor_homography(cams[0], cams[1])
    ys, xs = np.mgrid[30:570:40, 30:770:40]
    g = np.float64(np.c_[xs.ravel(), ys.ravel()])
    err0 = np.median(np.linalg.norm(cv2.perspectiveTransform(g[None], H0)[0] - cv2.perspectiveTransform(g[None], Ht)[0], axis=1))
    H, n = refine_floor_homography(grays[0], grays[1], H0)
    err1 = np.median(np.linalg.norm(cv2.perspectiveTransform(g[None], H)[0] - cv2.perspectiveTransform(g[None], Ht)[0], axis=1))
    m, over = parallax_mask(grays[0], grays[1], H)
    rec, prec = score(m, truth[1], over)
    print(f"{label}: floor mapping error {err0:.1f} px -> {err1:.1f} px after texture refinement "
          f"({n} matches); cam2 mask: {100 * rec:.0f}% of box pixels found, {100 * prec:.0f}% of detections are boxes")
    if cs is est:
        m0, _ = parallax_mask(grays[0], grays[1], H0)
        r0, p0 = score(m0, truth[1], over)
        print(f"  without refinement: {100 * r0:.0f}% found, {100 * p0:.0f}% precise")
        vis = cv2.cvtColor(grays[1], cv2.COLOR_GRAY2BGR)
        vis[m > 0] = (0.5 * vis[m > 0] + [0, 0, 127]).astype(np.uint8)
        c, _ = cv2.findContours(truth[1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, c, -1, (0, 255, 0), 1)
        cv2.imwrite("tests/parallax_sim.jpg", vis)

"""Corner/edge 3D map (hq/sparse3d.py) on the synthetic room: no background, no silhouettes.

Ticks through the fake cameras while the robot drives, accumulates corners and edges into
the persistent map, infers block surfaces, and scores them against the true boxes
(footprint overlap and height). Then removes one box and checks the map lets it go.
Run from the HQ folder:  python -m tests.sparse3d_sim
"""
import json

import cv2
import numpy as np

from hq.app import robot_box_corners
from hq.edges import detect_segments, side_colours, match_and_triangulate
from hq.parallax import floor_homography, refine_floor_homography, parallax_mask
from hq.sparse3d import PointMap, match_corners, edge_points, cluster, supported_hulls
import tests.fake_cams as fc
from tests.synthetic import render

cfg = json.load(open("config.json"))
cams = list(fc.cameras().values())
lo, hi = np.array([-0.2, -0.2, 0.0]), np.array([2.3, 2.3, 1.0])
Hs = {}


def tick(t, boxes, pm):
    grays, robot_px = [], []
    for c in cams:
        g, _ = render(c, boxes)
        g = fc.draw_marker(g, c, cfg, fc.robot_at(t))
        grays.append(np.clip(g + np.random.default_rng(int(t * 10)).normal(0, 2, g.shape), 0, 255).astype(np.uint8))
        rp = np.zeros(g.shape, np.uint8)
        x, y, yaw = fc.robot_at(t)
        uv, z = c.project(robot_box_corners(cfg, np.array([x, y, 0]), yaw))
        cv2.fillConvexPoly(rp, cv2.convexHull(uv.astype(np.int32)), 255)
        robot_px.append(cv2.dilate(rp, np.ones((15, 15), np.uint8)))
    masks, floors = [], []
    for a, b in ((1, 0), (0, 1)):                       # mask in camera b, from a warped into b
        if (a, b) not in Hs:
            Hs[(a, b)], _ = refine_floor_homography(grays[a], grays[b], floor_homography(cams[a], cams[b]))
        m, over = parallax_mask(grays[a], grays[b], Hs[(a, b)])
        m[robot_px[b] > 0] = 0
        masks.append(cv2.dilate(m, np.ones((31, 31), np.uint8)))
        floors.append(over & (m == 0) & (robot_px[b] == 0))
    X, _, _ = match_corners(cams[0], grays[0], masks[0], cams[1], grays[1], masks[1], lo, hi)
    segs = [detect_segments(g, m) for g, m in zip(grays, masks)]
    lines = match_and_triangulate(cams[0], segs[0], cams[1], segs[1], lo, hi,
                                  side_colours(grays[0], segs[0]), side_colours(grays[1], segs[1]))
    pm.carve(cams, floors)
    pm.add(np.vstack([X, edge_points(lines)]), t)
    return len(X), len(lines)


def score(boxes, hulls, res=0.005):
    n = int(2.5 / res)
    to_px = lambda xy: np.int32(np.round((np.asarray(xy) + 0.2) / res))
    used = set()
    for (b0, b1) in boxes:
        truth = np.zeros((n, n), np.uint8)
        cv2.rectangle(truth, tuple(to_px(b0[:2])), tuple(to_px(b1[:2])), 1, -1)
        best = None
        for k, (v, f) in enumerate(hulls):
            est = np.zeros((n, n), np.uint8)
            cv2.fillConvexPoly(est, cv2.convexHull(to_px(v[:, :2]).reshape(-1, 1, 2)), 1)
            iou = (est & truth).sum() / max((est | truth).sum(), 1)
            if best is None or iou > best[0]:
                best = (iou, k, v[:, 2].max())
        if best and best[0] > 0:
            used.add(best[1])
            print(f"  box {np.round(b0[:2], 2)}-{np.round(b1[:2], 2)} h {b1[2]:.2f} m: footprint IoU "
                  f"{best[0]:.2f}, height {best[2]:.2f} m ({100 * (best[2] - b1[2]) / b1[2]:+.0f}%)")
        else:
            print(f"  box {np.round(b0[:2], 2)}-{np.round(b1[:2], 2)}: NOT FOUND")
    print(f"  {len(hulls)} obstacles in the map, {len(hulls) - len(used)} not matching a box")


pm = PointMap()
t0 = fc.T0
for k in range(24):                                     # 12 s at 2 Hz
    nc, nl = tick(t0 + 0.5 * k, fc.BOXES, pm)
    if k % 6 == 5:
        st = pm.stable(t0 + 0.5 * k)
        print(f"t={0.5 * k:4.1f} s: {nc} corners, {nl} edges this tick; map {len(pm.cells)} cells, {len(st)} stable")
hulls = supported_hulls(cluster(pm.stable(t0 + 12)))
print("both boxes present:")
score(fc.BOXES, hulls)

print("box 2 removed; 8 more ticks:")
for k in range(24, 32):
    tick(t0 + 0.5 * k, fc.BOXES[:1], pm)
hulls = supported_hulls(cluster(pm.stable(t0 + 16)))
score(fc.BOXES[:1], hulls)

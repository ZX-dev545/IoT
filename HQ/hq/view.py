"""Live view of every camera side by side: for aiming them, and for seeing what HQ makes of
what they see.

Each camera's picture shows (as in `hq run`'s camera windows, app.camera_view):
- every line segment (grey), and a number on each edge and corner HQ matched between the
  cameras, the same number and colour in both pictures (overlay.py): so a wrong match shows
  as one number on different things;
- the robot marker, the sheet's corners, the corners both cameras agree on;
- whether the camera is placed, and how sure (+- cm, deg), or why not yet;
- round the picture, once two cameras are placed: what the other camera sees, carried into
  this camera's view through the floor plane (overlay.extend_with_other), so the two can be
  compared where they overlap and beyond this camera's frame. Only the floor carries over
  correctly; it is blurred by the placements' uncertainty.

So it does what `hq run` does to get there: the cameras place themselves (livecal.py, with
the scene evidence of scene.py), and once two are placed, the floor check of the obstacle
map matches corners. No map memory, no planner, no browser viewer, no robot
commands. Once a region is known, a second window shows the 3D map (view3d.py) as `hq run`
draws it: the floor photo with fog, corners, obstacle hulls and matched edges; drag to orbit. Plus the aiming aids: a centre cross and the marker's size in pixels (under ~15
px it won't decode reliably). Q or ESC quits.
"""
import time

import cv2
import numpy as np

from .camstream import open_streams
from .markers import robot_detector, detect_robot


def view(cfg):
    from . import cornerfilters as cf
    from .app import (auto_region, camera_view, numbered_matches, other_views, robot_box_corners, _text,
                      floor_photo, topdown_map, scene_edges, _cam_info, plane_pairs, agreed_pair)
    from .view3d import View3D
    from .calibrate import load_cameras
    from .dynamic_obstacles import DynamicObstacles
    from .livecal import LiveCal
    from .scene import SceneEvidence

    streams = open_streams(cfg)
    cams = load_cameras(cfg, need_pose=False)           # intrinsics; poses come from livecal
    by_name = {c.name: c for c in cams}
    cams = [by_name[s.name] for s in streams]
    lc = LiveCal(cfg, cams)
    ev = SceneEvidence(cfg, cams)
    det = robot_detector(cfg)
    dyn, region, seen_version = None, (None, None), -1
    v3d, last3d, region1 = View3D(), 0.0, (None, None)
    shown_pts, shown_meshes = [], []           # the map's points and obstacle shapes, for the pictures
    print("Live view. Q or ESC to quit.")
    while True:
        got = [s.latest() for s in streams]
        tiles = []
        if all(f is not None for f, _ in got):
            frames, stamps = zip(*got)
            age = [time.time() - t for t in stamps]          # before the slow work below
            imgs = [c.undistort(f) if (f.shape[1], f.shape[0]) == tuple(c.size) else f.copy()
                    for c, f in zip(cams, frames)]
            grays = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in imgs]
            corners = [detect_robot(det, cfg, g) for g in grays]
            lsd = [cf.segments(g) for g in grays]
            lc.update(corners, stamps)
            for k in lc.moved:
                ev.reset(k)
            lc.moved = []
            ev.add(grays, time.time(), lc)
            if ev.result is not None and ev.version != getattr(ev, "taken", -1):
                ev.taken = ev.version
                lc.scene_update(ev.result, ev.result["gen"])
            placed = [k for k in range(len(cams)) if lc.registered[k] and lc.sigma[k] is not None]
            if lc.version != seen_version and len(placed) >= 2:
                seen_version = lc.version
                region = auto_region([cams[k] for k in placed], max_range=3.0, union=True)
                dyn = DynamicObstacles(*region)
            rp = lc.pose(corners)
            robot = None if rp is None else dict(pos=rp[0].tolist(), yaw=rp[1], views=rp[2])
            robot_px = [np.zeros(g.shape, np.uint8) for g in grays]
            if robot is not None:
                box = robot_box_corners(cfg, np.array(robot["pos"]), robot["yaw"])
                for c, m, ok in zip(cams, robot_px, lc.registered):
                    uv, z = c.project(box) if ok else (None, None)
                    if ok and np.all(z > 0):
                        cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.int32)), 255)
            # the floor check, for floor/object labels (first two placed cameras)
            fl = [None] * len(cams)
            nf = [None] * len(cams)
            matched = [np.zeros((0, 2))] * len(cams)
            if dyn is not None and len(placed) >= 2:
                i, j = placed[:2]
                lo, hi = region
                mid = np.r_[(lo[:2] + hi[:2]) / 2, 0.0]
                pose_px = [cams[k].K[0, 0] * (lc.sigma[k][1] + lc.sigma[k][0] /
                                              max(np.linalg.norm(cams[k].centre - mid), 0.3)) for k in (i, j)]
                dyn.update(*agreed_pair(lc, cams, i, j), grays[i], grays[j], time.time(),
                           robot_masks=(robot_px[i], robot_px[j]), version=lc.version, lo=lo, hi=hi,
                           pose_px=pose_px, segs=(lsd[i], lsd[j]), plane_pairs=plane_pairs(lc, i, j))
                for w, k in enumerate((i, j)):
                    fl[k], nf[k] = dyn.last["floors"][w], dyn.last["not_floor"][w]
                    matched[k] = dyn.last["matched"][w]
            # the 3D map, as hq run draws it (no map memory beyond the obstacle map's own)
            lo, hi = region
            if lo is None and placed:                   # one camera placed: its own region, for the 3D map
                if region1[0] != (lc.version, tuple(placed)):
                    region1 = ((lc.version, tuple(placed)),
                               auto_region([cams[k] for k in placed], max_range=3.0, union=True))
                lo, hi = region1[1]
            if lo is not None and time.time() - last3d > 0.5:
                last3d = now = time.time()
                points, meshes, space = [], [], None
                reg_k = [k for k, ok in enumerate(lc.registered) if ok]
                fp = floor_photo([cams[k] for k in reg_k], [imgs[k] for k in reg_k], lo, hi,
                                 [lc.pose_sigma(k) for k in reg_k]) if reg_k else None
                if dyn is not None and len(placed) >= 2:
                    P, conf = dyn.points_conf(now)
                    psig = np.zeros(len(P))
                    for k in placed[:2]:
                        p_, a_ = lc.pose_sigma(k)
                        if len(P):
                            psig = np.maximum(psig, p_ + np.linalg.norm(P - cams[k].centre, axis=1) * a_)
                    points = [[*q.tolist(), float(c_), float(e)] for q, c_, e in zip(P, conf, psig)]
                    meshes = dyn.obstacles(now)
                    shown_pts, shown_meshes = points, meshes
                    sp = dyn.space(z_top=min(hi[2], 1.0), t=now)
                    space = dict(lo=sp["lo"], cell=sp["cell"], nx=sp["nx"], ny=sp["ny"],
                                 h=sp["unknown_h"].ravel(), unseen=sp["unseen"].astype(int).ravel())
                top, _ = topdown_map(fp, lo, hi, space, points, robot, cfg, None)
                ext = max(hi[0] - lo[0], hi[1] - lo[1])
                v3d.show(v3d.render(lo, hi, ground=top, ground_res=ext / 400 / 2, points=points, meshes=meshes,
                                    robot=robot, body=tuple(v / 1000 for v in cfg["robot"]["body_mm"]),
                                    cams=_cam_info(lc.registered_cams()), lines=scene_edges(lc)))
            numbered = numbered_matches(cams, imgs, lsd, lc, dyn if len(placed) >= 2 else None,
                                        placed[:2], *region)
            clean = [im.copy() for im in imgs]                 # before the aiming cross is drawn
            for k, (c, im, s) in enumerate(zip(cams, imgs, streams)):
                h, w = im.shape[:2]
                cv2.drawMarker(im, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 40, 1)
                ok_k = lc.registered[k]
                t = camera_view(im, c, lc, k, corners[k], lsd[k], np.zeros((0, 2)), matched[k],
                                shown_pts if ok_k else None, shown_meshes if ok_k else (),
                                robot, cfg, *region, floor=fl[k], not_floor=nf[k], robot_mask=robot_px[k],
                                numbered=numbered[k], others=other_views(cams, clean, lc, k))
                info = f"{s.fps:.1f} fps"
                if corners[k] is not None:
                    side = np.mean(np.linalg.norm(corners[k] - np.roll(corners[k], 1, axis=0), axis=1))
                    info += f"   marker {side:.0f} px" + ("  (small: closer or larger)" if side < 15 else "")
                if age[k] > 2.0:
                    info += "   NO SIGNAL"
                _text(t, info, 86, col=(0, 255, 255))
                tiles.append(t)
        else:
            for s, (f, _) in zip(streams, got):
                f = np.zeros((450, 600, 3), np.uint8) if f is None else cv2.resize(f, (600, 450))
                _text(f, f"{s.name}: waiting for {s.host}", 225, col=(0, 0, 255))
                tiles.append(f)
        hmin = min(t.shape[0] for t in tiles)
        row = np.hstack([cv2.resize(t, (int(t.shape[1] * hmin / t.shape[0]), hmin)) for t in tiles])
        cv2.imshow("cameras", row)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27) or cv2.getWindowProperty("cameras", cv2.WND_PROP_VISIBLE) < 1:
            break
    for s in streams:
        s.stop()
    cv2.destroyAllWindows()

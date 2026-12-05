"""Camera extrinsics from the robot marker ("wand" calibration).

Drive the robot to ~10 spread-out stops where every camera sees the marker.
Unknowns: each camera's pose (6), each stop's (x, y, yaw) — the marker's height
is known and constant. Gauge: origin under the marker at stop 1, x axis toward
stop 2, z up — so put stops 1 and 2 far apart. Scale comes from the marker's
printed size, but on a 12-20 px marker blur pulls detected corners ~0.5 px
inward, inflating scale by ~5% (measured in simulation). So each camera's
tape-measured height above the floor enters as a prior (sigma 1 cm), which
pins scale independently of marker size.
"""
import json
import time

import cv2
import numpy as np
from scipy.optimize import least_squares

from .markers import robot_detector, detect_robot, ray_plane_z, marker_centre_px


def marker_local(s):
    return np.array([[-s / 2, s / 2], [s / 2, s / 2], [s / 2, -s / 2], [-s / 2, -s / 2]])


def stop_corners_world(xyyaw, s, h):
    x, y, yaw = xyyaw
    c, sn = np.cos(yaw), np.sin(yaw)
    L = marker_local(s)
    return np.c_[x + c * L[:, 0] - sn * L[:, 1], y + sn * L[:, 0] + c * L[:, 1], np.full(4, h)]


def solve(cams, stops, s, h, heights=None, height_sigma=0.01):
    """stops: list of [corners (4,2) per camera]; heights: measured camera heights (m) or None.
    Updates cams in place, returns stats."""
    obj = np.c_[marker_local(s), np.zeros(4)]
    # --- initialise each camera from stop 0 (marker frame == world frame shifted up by h) ---
    for k, cam in enumerate(cams):
        ok, rv, tv = cv2.solvePnP(obj, stops[0][k], cam.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        R, _ = cv2.Rodrigues(rv)
        cam.R, cam.t = R, tv.ravel() - R @ np.array([0, 0, h])
    # --- initialise other stops by ray-plane intersection from camera 0 ---
    init = [np.zeros(3)]
    for st in stops[1:]:
        P = ray_plane_z(cams[0], st[0], h)[:, :2]
        ctr = ray_plane_z(cams[0], marker_centre_px(st[0]), h)[0, :2]
        xa = (P[1] - P[0]) + (P[2] - P[3])
        init.append(np.array([ctr[0], ctr[1], np.arctan2(xa[1], xa[0])]))

    nc, ns = len(cams), len(stops)

    fit_bias = heights is not None and any(hh is not None for hh in heights)

    def unpack(p):
        poses = p[:6 * nc].reshape(nc, 6)
        xs = np.vstack([np.zeros(3), p[6 * nc:6 * nc + 3 * (ns - 1)].reshape(ns - 1, 3)])
        delta = p[-1] if fit_bias else 0.0
        return poses, xs, delta

    def residuals(p):
        poses, xs, delta = unpack(p)
        res = []
        for k, cam in enumerate(cams):
            for j, st in enumerate(stops):
                if st[k] is None:
                    continue
                Xw = stop_corners_world(xs[j], s, h)
                uv, _ = cv2.projectPoints(Xw, poses[k, :3], poses[k, 3:], cam.K, None)
                uv = uv.reshape(4, 2)
                if delta:
                    # detected corners sit delta px inward (toward the centre) of the true ones
                    v = uv - uv.mean(0)
                    uv = uv - delta * v / np.linalg.norm(v, axis=1, keepdims=True)
                res.append((uv - st[k]).ravel())
        if heights is not None:
            for k in range(nc):
                if heights[k] is not None:
                    R = cv2.Rodrigues(poses[k, :3])[0]
                    Cz = (-R.T @ poses[k, 3:])[2]
                    res.append([(Cz - heights[k]) / height_sigma])
        return np.concatenate(res)

    p0 = np.concatenate([np.r_[cv2.Rodrigues(c.R)[0].ravel(), c.t] for c in cams] +
                        [x for x in init[1:]] + ([np.zeros(1)] if fit_bias else []))
    r0 = np.sqrt(np.mean(residuals(p0) ** 2))
    sol = least_squares(residuals, p0, loss="huber", f_scale=2.0, x_scale="jac")
    poses, xs, delta = unpack(sol.x)
    # Re-anchor yaw: x axis from stop 1 toward stop 2 (a metre-scale baseline)
    # rather than stop 1's marker orientation (a 12-20 px baseline).
    a = np.arctan2(xs[1, 1], xs[1, 0])
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])  # new->old
    for k, cam in enumerate(cams):
        R = cv2.Rodrigues(poses[k, :3])[0]
        cam.R, cam.t = R @ Rz, poses[k, 3:]
    xs = np.c_[(xs[:, :2] @ Rz[:2, :2]), xs[:, 2] - a]
    n_px = sum(1 for k in range(nc) for st in stops if st[k] is not None) * 8
    rms = np.sqrt(np.mean(sol.fun[:n_px] ** 2))
    return dict(rms_before=r0, rms_after=rms, stops=xs, corner_bias_px=float(delta))


def _stops_path(cfg):
    import os
    return os.path.join(cfg["calib_dir"], "stops.npz")


def collect_and_solve(cfg, min_stops=8, marker_height_mm=None, resolve=False):
    """marker_height_mm overrides robot.marker_height_mm, e.g. 0 for the marker sheet lying on
    the floor. resolve: skip collection and re-solve the stops saved last time (after
    filling in height_m, say)."""
    import os
    from .calibrate import load_cameras, save_camera, calib_path
    from .camstream import CamStream, open_streams
    cams = load_cameras(cfg, need_pose=False)
    r = cfg["robot"]
    if resolve:
        if not os.path.exists(_stops_path(cfg)):
            raise SystemExit(f"No saved stops at {_stops_path(cfg)}: run `python -m hq extrinsics` first.")
        d = np.load(_stops_path(cfg))
        stops = [list(s) for s in d["stops"]]
        h_mm = float(d["marker_height_mm"]) if marker_height_mm is None else marker_height_mm
        print(f"re-solving {len(stops)} saved stops (marker {h_mm:.0f} mm above the floor)")
        return _solve_and_save(cfg, cams, stops, h_mm)
    h_mm = r["marker_height_mm"] if marker_height_mm is None else marker_height_mm
    streams = open_streams(cfg)
    det = robot_detector(cfg)
    stops = []
    print("Drive the robot to a spot every camera can see, STOP it, press SPACE.")
    print(f"Spread {min_stops}+ stops over the whole area, varying heading (the marker's rotation).")
    print("SPACE: record stop   U: undo last stop   ENTER: solve   Q: quit without saving")
    print("Stop 1 = world origin, stop 2 sets the +x direction: make them ~1 m+ apart.")
    while True:
        frames = [s.wait_frame()[0] for s in streams]
        imgs = [c.undistort(f) for c, f in zip(cams, frames)]
        corners = [detect_robot(det, cfg, cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)) for i in imgs]
        for c, img, cr in zip(cams, imgs, corners):
            vis = img.copy()
            if cr is not None:
                cv2.polylines(vis, [cr.astype(np.int32)], True, (0, 255, 0), 2)
            for st in stops:                       # previous stops, to show coverage
                k = cams.index(c)
                cv2.circle(vis, tuple(np.int32(marker_centre_px(st[k]))), 4, (0, 200, 255), -1)
            cv2.putText(vis, f"stops: {len(stops)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2)
            cv2.imshow(c.name, vis)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("u") and stops:
            stops.pop()
            print(f"removed the last stop; {len(stops)} left")
        elif key == ord(" "):
            ages = [time.time() - s.latest()[1] for s in streams]
            if max(ages) > 0.7:
                print("a camera's picture is lagging (" +
                      ", ".join(f"{s.name} {a:.1f} s" for s, a in zip(streams, ages)) +
                      "); wait for it to catch up and press SPACE again")
                continue
            if any(cr is None for cr in corners):
                print("marker not visible in every camera; move the robot")
                continue
            # average a few frames to beat pixel noise (robot must be stationary)
            acc = [[cr] for cr in corners]
            for _ in range(4):
                time.sleep(0.15)
                for k, (c, s) in enumerate(zip(cams, streams)):
                    g = cv2.cvtColor(c.undistort(s.latest()[0]), cv2.COLOR_BGR2GRAY)
                    cr = detect_robot(det, cfg, g)
                    if cr is not None:
                        acc[k].append(cr)
            stops.append([np.mean(a, axis=0) for a in acc])
            print(f"stop {len(stops)} recorded")
        elif key in (13, 10) and len(stops) >= min_stops:
            break
        elif key == ord("q"):
            return
    cv2.destroyAllWindows()
    for s in streams:
        s.stop()
    os.makedirs(cfg["calib_dir"], exist_ok=True)
    np.savez(_stops_path(cfg), stops=np.array(stops), marker_height_mm=h_mm)
    print(f"saved the stops to {_stops_path(cfg)}; `python -m hq extrinsics --resolve` re-solves them")
    _solve_and_save(cfg, cams, stops, h_mm)


def _solve_and_save(cfg, cams, stops, h_mm):
    from .calibrate import save_camera, calib_path
    r = cfg["robot"]
    heights = [next(c.get("height_m") for c in cfg["cameras"] if c["name"] == cam.name) for cam in cams]
    if any(hh is None for hh in heights):
        print("WARNING: no height_m for some cameras in config.json; scale will rely on marker "
              "size alone and may be ~5% off. Measure them later and run `extrinsics --resolve`.")
    out = solve(cams, stops, r["marker_mm"] / 1000, h_mm / 1000, heights)
    print(f"reprojection RMS: {out['rms_before']:.2f} px -> {out['rms_after']:.2f} px "
          f"(expect < 1 px; > 2 px means a stop moved or a size in config.json is wrong)")
    print(f"estimated corner bias: {out['corner_bias_px']:.2f} px inward")
    for c in cams:
        d = json.load(open(calib_path(cfg, c.name)))
        save_camera(cfg, c, {"rms_intrinsic": d.get("rms_intrinsic"), "rms_extrinsic": out["rms_after"]})
        print(f"{c.name}: centre {np.round(c.centre, 3)} m")
    print("World frame: origin under the marker at stop 1, x axis toward stop 2, z up.")

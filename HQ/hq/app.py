"""HQ main loop: streams -> undistort -> robot pose -> dynamic obstacle map -> viewer.

There is no extrinsics phase: camera poses come live from the robot marker (livecal.py)
and are refined every time the robot stands still somewhere new. Only intrinsics (one-off,
per lens) are loaded.

Obstacles (default): the dynamic obstacle map (dynamic_obstacles.py). No background
picture: corners both cameras agree on become 3D points that come and go as obstacles
appear, move and disappear, and every cell of the working volume is either known free
(a camera sees textured floor through it) or unknown. The viewer draws unknown space as
fog, so the map says where information is missing as well as where things are.
`--hull`: the older silhouette visual hull, which needs `hq background` pictures."""
import os
import time

import cv2
import numpy as np

from .camstream import CamStream, open_streams
from .dynamic_obstacles import DynamicObstacles
from .calibrate import load_cameras
from .livecal import LiveCal
from .edges import detect_segments, match_and_triangulate, side_colours
from .hull import visual_hull
from .markers import robot_detector, detect_robot, robot_pose
from .server import SceneServer


def foreground_mask(img, bg, thresh=22, open_px=5, close_px=15, grow_px=3):
    """Pixels differing from the empty-floor background.

    Carving is unforgiving: a pixel missed in ANY camera deletes real volume,
    while an extra pixel only bloats the hull slightly. So after denoising,
    the mask is closed hard, its outer contours filled, and grown a few px.
    Global gain is compensated first (auto-exposure shifts every pixel at once).
    """
    g, b = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32) for x in (img, bg))
    gain = np.median(b) / max(np.median(g), 1.0)
    diff = np.abs(img.astype(np.float32) * gain - bg.astype(np.float32)).max(axis=2)
    mask = (diff > thresh).astype(np.uint8) * 255
    ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ell(open_px))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ell(close_px))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return cv2.dilate(filled, ell(2 * grow_px + 1))


def robot_box_corners(cfg, pos, yaw):
    """8 world corners of the robot's bounding box, centred under the marker."""
    r = cfg["robot"]
    L, W, Hh = (v / 1000 for v in r["body_mm"])
    c, s = np.cos(yaw), np.sin(yaw)
    pts = []
    for dx in (-L / 2, L / 2):
        for dy in (-W / 2, W / 2):
            for z in (0.0, Hh):
                pts.append([pos[0] + c * dx - s * dy, pos[1] + s * dx + c * dy, z])
    return np.array(pts)


def filter_parts(meshes, floor_z, robot, cfg, floor_tol=0.03):
    """Physical priors that two-view ghosts violate:
    - obstacles rest on the floor; cone intersections that float are ghosts;
    - the robot's pixels were marked 'don't carve', so the hull keeps a bloated
      shell around it after its box is subtracted: drop parts centred on it."""
    out = []
    if robot is not None:
        L, W_, _ = (v / 1000 for v in cfg["robot"]["body_mm"])
        r_robot = 0.5 * np.hypot(L, W_) + 0.05
    for v, f in meshes:
        if v[:, 2].min() > floor_z + floor_tol:
            continue
        if robot is not None and np.linalg.norm(v[:, :2].mean(0) - robot["pos"][:2]) < r_robot:
            continue
        out.append((v, f))
    return out


def box_solid(corners):
    """Manifold for the robot's oriented bounding box (convex hull of its 8 corners)."""
    import manifold3d as m3d
    return m3d.Manifold.hull_points(np.asarray(corners, float))


def auto_region(cams, z_max=None, max_range=6.0):
    """Bounding box of the floor area visible to every camera."""
    import manifold3d as m3d
    region = None
    for cam in cams:
        w, h = cam.size
        uv = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
        rays = cam.ray(uv)
        pts = []
        for r in rays:
            C = cam.centre
            if r[2] < -1e-3:
                s = min(-C[2] / r[2], max_range)
            else:
                s = max_range
            p = C + s * r
            pts.append(p[:2])
        cs = m3d.CrossSection([np.array(pts)], m3d.FillRule.NonZero)
        region = cs if region is None else region ^ cs
    (x0, y0), (x1, y1) = region.bounds()[:2], region.bounds()[2:]
    z_top = z_max if z_max is not None else min(c.centre[2] for c in cams) * 0.9
    return np.array([x0, y0, 0.01]), np.array([x1, y1, z_top])


def _cam_info(cams):
    return [dict(name=c.name, centre=c.centre.tolist(), R=c.R.tolist(), K=c.K.tolist(),
                 size=list(c.size)) for c in cams]


def run(cfg, debug=False, fixed=False, record=False, hull=False):
    cams = load_cameras(cfg, need_pose=fixed)       # intrinsics only, unless using saved poses
    names = [c.name for c in cams]
    lc = LiveCal(cfg, cams)
    if fixed:
        lc.fix()
        print("using the camera poses saved by `hq extrinsics` (cameras must not have moved since)")
    # snapshots at the loop rate instead of full-rate streams: keeps the cameras cool
    streams = open_streams(cfg, snapshot_hz=cfg.get("snapshot_hz"))
    bgs = []
    for n in (names if hull else []):
        p = os.path.join(cfg["calib_dir"], f"{n}_background.png")
        if not os.path.exists(p):
            raise SystemExit(f"Missing {p}: run `python -m hq background` with the floor clear.")
        bgs.append(cv2.imread(p))

    rg = cfg.get("region")
    lo = hi = None
    dyn = None if hull else DynamicObstacles([-1.0, -1.0, 0.0], [1.0, 1.0, 1.0])

    det = robot_detector(cfg)
    tcfg = cfg.get("tof", {})
    tof_rx = free = None
    if tcfg.get("enabled"):
        from .tof import ToFReceiver, FreeSpace
        log_dir = os.path.join(cfg["root"], tcfg.get("log_dir", "logs"))
        tof_rx = ToFReceiver(tcfg.get("udp_port", 5005), log_dir).start()
        free = FreeSpace(cfg)
        print(f"time-of-flight: listening on UDP {tof_rx.port}, logging to {tof_rx.log_path}")
    server = SceneServer(cfg.get("viewer_port", 8000)).start()
    server.set_static(cameras=[], region=None, static_version=0,
                      robot_body_m=[v / 1000 for v in cfg["robot"]["body_mm"]])
    print(f"viewer: http://localhost:{server.port}")
    print("Cameras register themselves from the robot marker: just drive the robot where both cameras "
          "can see it; no stops needed. The map starts blurry and sharpens as the camera poses do. "
          "Where the robot is first seen is the map origin.")
    seen_version = seen_epoch = -1
    settled = []
    rec = None
    if record:
        from .record import Recorder, debug_overlay
        rec = Recorder(cfg["root"], cams)
        print(f"recording to {rec.dir}  (Ctrl+C to stop; then `python -m hq video`)")

    period = 1.0 / cfg.get("rate_hz", 2.0)
    for s in streams:
        s.wait_frame(timeout=40)
    try:
        _loop(**locals())
    except KeyboardInterrupt:
        pass
    finally:
        if rec is not None:
            rec.close()


def _loop(cfg, debug, cams, lc, streams, bgs, rg, lo, hi, dyn, det, tcfg, tof_rx, free, server,
          seen_version, seen_epoch, settled, rec, period, **_):
    if rec is not None:
        from .record import debug_overlay
    while True:
        t0 = time.time()
        frames, stamps = zip(*(s.latest() for s in streams))
        skew = max(stamps) - min(stamps)
        imgs = [c.undistort(f) for c, f in zip(cams, frames)]
        grays = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in imgs]

        # --- robot, and live camera registration ---
        corners = [detect_robot(det, cfg, g) for g in grays]
        lc.update(corners, stamps)
        if lc.epoch != seen_epoch:                     # the map restarted in a new frame
            seen_epoch = lc.epoch
            if free is not None:
                from .tof import FreeSpace
                free = FreeSpace(cfg)
            if dyn is not None:
                dyn.reset()
        if lc.version != seen_version:                 # camera poses changed: refresh geometry
            seen_version = lc.version
            settled = lc.settled()
            if len(settled) >= 2:
                lo, hi = (np.array(rg["min"]), np.array(rg["max"])) if rg else auto_region(settled)
            reg = lc.registered_cams()
            if reg:
                server.set_static(cameras=_cam_info(reg), static_version=lc.version,
                                  region=[lo.tolist(), hi.tolist()] if lo is not None else
                                  [[-1.0, -1.0, 0.0], [1.0, 1.0, 1.0]])
        rp = lc.pose(corners)
        robot = None if rp is None else dict(pos=rp[0].tolist(), yaw=rp[1], views=rp[2])

        # --- time-of-flight: pair readings taken around these frames with this pose ---
        tof = None
        if tof_rx is not None:
            t_recv, last = tof_rx.latest()
            tof = dict(age_s=round(time.time() - t_recv, 2) if last else None,
                       d_mm=last.get("d") if last else None, status=last.get("st") if last else None,
                       cones=len(free.cones), count=tof_rx.count)
            near = tof_rx.near(float(np.mean(stamps)), tcfg.get("pair_window_s", 0.1))
            if robot is not None and near:
                free.add(cfg, robot, float(np.median([r["d"] for r in near])))
                if free.last_beam is not None:
                    tof["beam"] = [np.round(free.last_beam[0], 4).tolist(),
                                   np.round(free.last_beam[1], 4).tolist()]

        # --- the robot's pixels: never mapped as an obstacle ---
        robot_px = [np.zeros(g.shape, np.uint8) for g in grays]
        robot_box = None
        if robot is not None:
            robot_box = robot_box_corners(cfg, np.array(robot["pos"]), robot["yaw"])
            for c, rp, ok in zip(cams, robot_px, lc.registered):
                if not ok:
                    continue
                uv, z = c.project(robot_box)
                if np.all(z > 0):
                    cv2.fillConvexPoly(rp, cv2.convexHull(uv.astype(np.int32)), 255)

        # --- 3D: only from cameras whose live registration has settled ---
        idx = [k for k, c in enumerate(cams) if c in settled]
        meshes, lines, segs, points, space = [], [], [[] for _ in cams], [], None
        masks = [np.zeros(g.shape, np.uint8) for g in grays]
        if len(idx) >= 2 and dyn is not None:
            i, j = idx[:2]
            now = time.time()
            # pose uncertainty -> pixels (how far a projection may be off) and metres (per point)
            sg = [lc.pose_sigma(k) for k in (i, j)]
            mid = np.r_[(lo[:2] + hi[:2]) / 2, 0.0]
            pose_px = [cams[k].K[0, 0] * (a + p / max(np.linalg.norm(cams[k].centre - mid), 0.3))
                       for k, (p, a) in zip((i, j), sg)]
            dyn.update(cams[i], cams[j], grays[i], grays[j], now, robot_masks=(robot_px[i], robot_px[j]),
                       version=lc.version, lo=lo, hi=hi, pose_px=pose_px)
            masks[i], masks[j] = dyn.last["masks"]
            P, conf = dyn.points_conf(now)
            psig = np.zeros(len(P))
            for k, (p, a) in zip((i, j), sg):
                psig = np.maximum(psig, p + np.linalg.norm(P - cams[k].centre, axis=1) * a) if len(P) else psig
            points = [[*np.round(q, 4).tolist(), round(float(c_), 2), round(float(e), 3)]
                      for q, c_, e in zip(P, conf, psig)]
            # the robot proves space empty too: its own body, and its time-of-flight beam.
            # Shrunk by the robot's position noise RELATIVE to the map: the cameras' absolute
            # pose error moves the robot and every map point together (all are computed from
            # the same camera poses), so it doesn't apply here; marker-corner noise (0.5 px,
            # as in livecal) does. Shrinking by the absolute error (~9 cm) erased every box
            # and cone (6 Dec 2026).
            if robot is not None:
                rpos = np.array([*robot["pos"][:2], lc.h])
                rsig = max(0.5 * np.linalg.norm(rpos - cams[k].centre) / cams[k].K[0, 0] for k in (i, j))
                dyn.add_robot_box(now, robot["pos"], robot["yaw"],
                                  [v / 1000 for v in cfg["robot"]["body_mm"]], rsig)
                if tof_rx is not None and near:
                    from .tof import sensor_ray
                    d = float(np.median([r["d"] for r in near])) / 1000 - tcfg["margin_mm"] / 1000
                    o, u = sensor_ray(cfg, robot["pos"], robot["yaw"])
                    dyn.add_tof_cone(now, o, u, d, np.radians(tcfg["model_half_angle_deg"]), rsig)
            meshes = dyn.obstacles(now)
            sp = dyn.space(z_top=min(hi[2], 1.0), t=now)
            space = dict(lo=sp["lo"], cell=sp["cell"], nx=sp["nx"], ny=sp["ny"],
                         h=np.round(sp["unknown_h"], 3).ravel().tolist(),
                         unseen=sp["unseen"].astype(int).ravel().tolist(),
                         free=round(sp["free_frac"], 3), unknown=round(sp["unknown_frac"], 3),
                         unseen_frac=round(sp["unseen_frac"], 3),
                         robot_only=round(sp["robot_only_frac"], 3), robot_marks=sp["robot_marks"])
        elif len(idx) >= 2:
            # older silhouette hull (--hull): pixels differing from the background pictures.
            # Robot pixels say nothing about what's behind it, so they must NOT carve: mark
            # them foreground, then subtract the robot's own box from the hull.
            masks = [foreground_mask(im, b) | rp for im, b, rp in zip(imgs, bgs, robot_px)]
            robot_solid = None if robot_box is None else box_solid(robot_box)
            carve = [x for x in (robot_solid, free.solid() if free else None) if x is not None]
            subtract = None if not carve else (carve[0] if len(carve) == 1 else carve[0] + carve[1])
            meshes = visual_hull([cams[k] for k in idx], [masks[k] for k in idx], lo, hi, subtract=subtract)
            meshes = filter_parts(meshes, lo[2], robot, cfg)
            kern = np.ones((9, 9), np.uint8)
            for k in idx:
                segs[k] = detect_segments(grays[k], cv2.dilate(masks[k] & ~robot_px[k], kern))
            i, j = idx[:2]
            lines = match_and_triangulate(cams[i], segs[i], cams[j], segs[j], lo, hi,
                                          side_colours(imgs[i], segs[i]), side_colours(imgs[j], segs[j]))

        dt = time.time() - t0
        scene = dict(
            t=time.time(), robot=robot, tof=tof, livecal={**lc.status(), "settled": len(idx)},
            meshes=[dict(v=np.round(v, 4).tolist(), f=f.tolist()) for v, f in meshes],
            lines=[[np.round(a, 4).tolist(), np.round(b, 4).tolist()] for a, b in lines],
            points=points, space=space,
            stats=dict(proc_ms=round(dt * 1000), frame_skew_ms=round(skew * 1000),
                       fps={s.name: round(s.fps, 1) for s in streams},
                       segments=[len(s) for s in segs]))
        server.set_scene(**scene)

        dbg = None
        if debug or rec is not None:
            from .record import debug_overlay
            dbg = [debug_overlay(img, m, sg) for img, m, sg in zip(imgs, masks, segs)]
        if rec is not None:
            rec.add(cams, imgs, dbg, dict(scene, frame_t=list(stamps), cameras=[
                dict(name=c.name, R=c.R.tolist(), t=c.t.tolist(), K=c.K.tolist())
                for c, ok in zip(cams, lc.registered) if ok]))
        if debug:
            for c, vis in zip(cams, dbg):
                cv2.imshow(c.name, vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        time.sleep(max(0.0, period - (time.time() - t0)))

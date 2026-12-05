"""Interactive calibration tools.

intrinsics: wave the printed ChArUco board in front of ONE camera.
extrinsics: lay the A3 floor board flat where ALL cameras can see it.
background: capture the empty floor for foreground segmentation.
"""
import json
import os
import time

import cv2
import numpy as np

from .camstream import CamStream, open_streams
from .geometry import Camera
from .markers import make_board, detect_board, BOARD_TO_WORLD


def calib_path(cfg, name):
    return os.path.join(cfg["calib_dir"], f"{name}.json")


def load_cameras(cfg, need_pose=True):
    cams = []
    for c in cfg["cameras"]:
        p = calib_path(cfg, c["name"])
        if not os.path.exists(p):
            raise SystemExit(f"Missing {p}: run `python -m hq intrinsics {c['name']}` first.")
        d = json.load(open(p))
        if need_pose and "R" not in d:
            raise SystemExit(f"{c['name']} has no pose: run `python -m hq extrinsics`.")
        cams.append(Camera.from_dict(d))
    return cams


def save_camera(cfg, cam, extra=None):
    os.makedirs(cfg["calib_dir"], exist_ok=True)
    d = cam.to_dict()
    d.update(extra or {})
    json.dump(d, open(calib_path(cfg, cam.name), "w"), indent=1)


def _views_path(cfg, name):
    return os.path.join(cfg["calib_dir"], f"{name}_views.npz")


def _save_views(cfg, name, objs, imgs, size):
    """Store every captured view, so a camera dropout or a quit doesn't lose them."""
    os.makedirs(cfg["calib_dir"], exist_ok=True)
    d = {"size": np.array(size)}
    for i, (o, m) in enumerate(zip(objs, imgs)):
        d[f"o{i}"], d[f"i{i}"] = o, m
    tmp = _views_path(cfg, name) + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, _views_path(cfg, name))


def _load_views(cfg, name):
    p = _views_path(cfg, name)
    if not os.path.exists(p):
        return [], [], None
    d = np.load(p)
    n = sum(1 for k in d.files if k.startswith("o"))
    return ([d[f"o{i}"] for i in range(n)], [d[f"i{i}"] for i in range(n)],
            tuple(int(v) for v in d["size"]))


def _solve_intrinsics(objs, imgs, size):
    """Calibrate, drop views that fit badly (motion blur, misdetected corners), calibrate again.
    k3 is fixed at 0: with the board seldom reaching the image corners it overfits wildly
    (cam1's first run gave k3 = -6.8) and gains nothing in RMS."""
    # Only clear failures go: tilted views near the image edge fit worse by nature, and
    # dropping them biases the result (cam1 run 2 lost 12 such views and cy moved 34 px).
    flags = cv2.CALIB_FIX_K3
    solve = lambda o, i: cv2.calibrateCameraExtended(o, i, size, None, None, flags=flags)
    rms, K, dist, _, _, sd, _, errs = solve(objs, imgs)
    errs = errs.ravel()
    bad = errs > max(3 * np.median(errs), 1.5)          # one pass only, no re-trimming
    if bad.any() and len(objs) - bad.sum() >= 10:
        print(f"dropping {bad.sum()} badly-fitting view(s): " +
              ", ".join(f"#{i + 1} ({e:.2f} px)" for i, e in enumerate(errs) if bad[i]))
        objs = [o for o, b in zip(objs, bad) if not b]
        imgs = [m for m, b in zip(imgs, bad) if not b]
        rms, K, dist, _, _, sd, _, _ = solve(objs, imgs)
    return rms, K, dist, sd.ravel()


def _pose_signature(img):
    """Centre, spread and shear of the detected corners, in pixels: two views closer than
    ~30 px in all of these show the board in nearly the same pose."""
    p = img.reshape(-1, 2)
    c = p.mean(0)
    cov = np.cov((p - c).T)
    return np.array([c[0], c[1], np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1]),
                     cov[0, 1] / max(np.sqrt(cov[0, 0] * cov[1, 1]), 1e-6) * 50])


def _coverage_hint(imgs, size):
    """Which parts of a 3x3 grid over the image never had a corner in them."""
    pts = np.vstack([m.reshape(-1, 2) for m in imgs])
    gx = np.clip((pts[:, 0] * 3 // size[0]).astype(int), 0, 2)
    gy = np.clip((pts[:, 1] * 3 // size[1]).astype(int), 0, 2)
    counts = np.zeros((3, 3), int)
    np.add.at(counts, (gy, gx), 1)
    names = [["top-left", "top", "top-right"], ["left", "centre", "right"],
             ["bottom-left", "bottom", "bottom-right"]]
    thin = [names[r][c] for r in range(3) for c in range(3) if counts[r, c] < 0.03 * len(pts)]
    if thin:
        print("few corners seen in the " + ", ".join(thin) + " of the image: add views there.")


def intrinsics(cfg, name, min_views=15):
    stream = open_streams(cfg, [name])[0]
    board = make_board(cfg)
    objs, imgs, saved_size = _load_views(cfg, name)
    size, last, t_last = None, None, 0.0
    sigs = [_pose_signature(m) for m in imgs]
    if objs:
        print(f"Resuming with {len(objs)} saved views from {_views_path(cfg, name)} (R clears them).")
    print("SPACE: capture view (or hold board still for auto-capture)   C: calibrate   "
          "R: clear views   Q: quit")
    print("Cover the whole image across views: corners, edges, tilted ~30-45 deg.")
    while True:
        frame, t_frame = stream.wait_frame()
        size = (frame.shape[1], frame.shape[0])
        if saved_size and saved_size != size:
            raise SystemExit(f"Saved views were taken at {saved_size[0]}x{saved_size[1]} but the stream "
                             f"is {size[0]}x{size[1]}. Fix the frame size, or delete {_views_path(cfg, name)}.")
        stale = time.time() - t_frame > 2.0             # camera dropped out: last frame is frozen
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        obj, img = (None, None) if stale else detect_board(board, gray)
        vis = frame.copy()
        if img is not None:
            for p in img:
                cv2.circle(vis, tuple(np.int32(p)), 3, (0, 255, 0), -1)
        cv2.putText(vis, f"views: {len(objs)}/{min_views}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if stale:
            cv2.putText(vis, "NO SIGNAL - reconnecting (views are saved)", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(f"intrinsics {name}", vis)
        k = cv2.waitKey(30) & 0xFF
        # Auto-capture only a pose unlike every view so far (position, size and shape of the
        # detected corners), and only once the board is held still: a moving board or camera
        # gives blur and rolling-shutter shear. (The old rule fired whenever the corner count
        # flickered, which filled cam1 with 46 near-copies of one shaky view.)
        auto = False
        if img is not None:
            sig = _pose_signature(img)
            still = last is not None and len(img) == len(last) and \
                np.abs(img.reshape(-1, 2) - last.reshape(-1, 2)).max() < 1.5
            new = all(np.abs(sig - s).max() > 30 for s in sigs)
            auto = still and new and time.time() - t_last > 1.0
            last = img
        else:
            last = None
        if img is not None and len(img) >= 10 and (k == ord(" ") or auto):
            objs.append(obj.astype(np.float32)); imgs.append(img.astype(np.float32))
            sigs.append(_pose_signature(img))
            t_last = time.time()
            _save_views(cfg, name, objs, imgs, size)
            print(f"captured view {len(objs)} ({len(img)} corners)")
        if k == ord("r"):
            objs, imgs, sigs, last = [], [], [], None
            if os.path.exists(_views_path(cfg, name)):
                os.remove(_views_path(cfg, name))
            print("cleared saved views")
        if k == ord("q"):
            break
        if k == ord("c") and len(objs) >= min_views:
            rms, K, dist, sd = _solve_intrinsics(objs, imgs, size)
            print(f"RMS reprojection error: {rms:.3f} px  (good: < 0.5, acceptable: < 1.0)")
            print(f"fx {K[0,0]:.1f} +- {sd[0]:.1f}  fy {K[1,1]:.1f} +- {sd[1]:.1f}  "
                  f"cx {K[0,2]:.1f} +- {sd[2]:.1f}  cy {K[1,2]:.1f} +- {sd[3]:.1f}  (want +- under ~1%)")
            _coverage_hint(imgs, size)
            save_camera(cfg, Camera(name, K, dist, size), {"rms_intrinsic": rms})
            print(f"saved {calib_path(cfg, name)}")
            break
    stream.stop()
    cv2.destroyAllWindows()


def extrinsics_board(cfg, n_frames=10):
    """Alternative to robot-stop calibration, for cameras within ~2 m of the floor board.
    Beyond that its markers are too small to decode reliably."""
    cams = load_cameras(cfg, need_pose=False)
    board = make_board(cfg, "floor_board")
    streams = open_streams(cfg)
    for cam, s in zip(cams, streams):
        rvecs, tvecs = [], []
        for _ in range(n_frames * 3):
            frame, _ = s.wait_frame()
            if (frame.shape[1], frame.shape[0]) != cam.size:
                raise SystemExit(f"{cam.name}: stream is {frame.shape[1]}x{frame.shape[0]} but "
                                 f"calibrated at {cam.size[0]}x{cam.size[1]}. Fix the frame size.")
            gray = cv2.cvtColor(cam.undistort(frame), cv2.COLOR_BGR2GRAY)
            obj, img = detect_board(board, gray)
            # >= 6 corners: with only 4 the planar pose can flip (seen in simulation)
            if obj is not None and len(obj) >= 6:
                ok, rv, tv = cv2.solvePnP(obj, img, cam.K, None)
                if ok:
                    rvecs.append(rv.ravel()); tvecs.append(tv.ravel())
            if len(rvecs) >= n_frames:
                break
            time.sleep(0.1)
        if not rvecs:
            raise SystemExit(f"{cam.name}: board not visible. Check it's flat, lit, and in view.")
        Rb, _ = cv2.Rodrigues(np.median(rvecs, axis=0))
        tb = np.median(tvecs, axis=0)
        cam.R, cam.t = Rb @ BOARD_TO_WORLD, tb
        # reprojection check on the last detection
        uv, _ = cam.project((BOARD_TO_WORLD @ obj.T).T)
        err = np.linalg.norm(uv - img, axis=1).mean()
        print(f"{cam.name}: {len(rvecs)} frames, reprojection {err:.2f} px, "
              f"camera at {np.round(cam.centre, 3)} m (z = height above floor)")
        d = json.load(open(calib_path(cfg, cam.name)))
        save_camera(cfg, cam, {"rms_intrinsic": d.get("rms_intrinsic")})
    for s in streams:
        s.stop()
    print("If the heights above look wrong, the printed square size in config.json "
          "doesn't match the print: measure it with a ruler.")


def background(cfg, n=25):
    cams = load_cameras(cfg, need_pose=False)          # undistortion only: no poses needed
    streams = open_streams(cfg)
    for cam, s in zip(cams, streams):
        frames = []
        while len(frames) < n:
            f, _ = s.wait_frame()
            frames.append(cam.undistort(f)); time.sleep(0.08)
        bg = np.median(np.stack(frames), axis=0).astype(np.uint8)
        path = os.path.join(cfg["calib_dir"], f"{cam.name}_background.png")
        cv2.imwrite(path, bg)
        print(f"saved {path}")
        s.stop()

"""Live camera registration: no extrinsics phase.

The cameras can be put anywhere and moved during a run. The only fixed inputs are each
camera's intrinsics (calib/<cam>.json, a one-off per lens) and the robot marker's size
and height. Camera poses are worked out continuously from the robot marker:

- Keyframes: whenever the robot is somewhere new (or at a new heading), every camera's
  view of the marker is stored. No stopping needed: a keyframe can be taken while the
  robot drives, if at least two cameras see it. The two cameras' frames are taken at
  slightly different times, so a moving marker is in a slightly different place in each;
  every observation carries its own noise level, sigma = sqrt(0.5^2 + (v * dt)^2) px, with
  v the marker's speed in that camera (px/s) and dt that frame's offset from the mean
  frame time. A stop is simply the case v = 0.
- The world frame is the robot's pose at the first keyframe: origin under the marker,
  x along the robot's forward direction, z up. So the map starts where the robot starts.
- A camera is registered from the first keyframe that it shares with an already-placed
  robot pose (single-view PnP), then refined by bundle adjustment over all keyframes:
  camera poses (6 each) and robot poses (x, y, yaw each), marker on the plane z = h.
- A camera that moves: its view of a new keyframe disagrees with the robot pose the
  other cameras give. After two such keyframes its old observations are dropped and it
  is registered again from scratch.

Accuracy grows with keyframes, and is reported rather than waited for: the bundle
adjustment's Jacobian gives each camera's position and angle uncertainty (sigma), which
the map uses to blur itself. The first placement is rough (cm and degrees); after ~10
well-spread keyframes it matches the old offline calibration.
"""
import copy
import threading
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .markers import marker_centre_px, robot_pose


def _marker_local(s):
    return np.array([[-s / 2, s / 2], [s / 2, s / 2], [s / 2, -s / 2], [-s / 2, -s / 2]])


def _corners_world(xyyaw, s, h, tilt=None):
    """The marker's corners in the world, for a robot pose (x, y, yaw). tilt: the marker's
    tilt on the robot (rotation vector about the robot's x and y axes, through the marker
    centre, rad), or None for level."""
    x, y, yaw = xyyaw
    L = np.c_[_marker_local(s), np.zeros(4)]
    if tilt is not None and np.any(tilt):
        L = L @ cv2.Rodrigues(np.array([tilt[0], tilt[1], 0.0]))[0].T
    return L @ _rz(yaw).T + np.array([x, y, h])


TILT_PRIOR = np.radians(30.0)     # the marker's tilt on the robot: weak prior around level
SHEET_FLAT = np.radians(3.0)      # the sheet lies flat (on the floor or a box top): its normal is vertical


def _rz(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


class LiveCal:
    def __init__(self, cfg, cams, still_px=1.0, still_frames=2, new_px=25.0, new_deg=20.0,
                 moved_px=8.0, max_stops=80, may_move=False, log=print):
        r = cfg["robot"]
        self.s = r["marker_mm"] / 1000
        self.h = r["marker_height_mm"] / 1000
        self.tilt = np.zeros(2)           # the marker's tilt on the robot, inferred by the fit (rad)
        self.tilt_sigma = None            # its uncertainty (rad), once the fit has seen it
        self.cfg = cfg
        self.cams = cams
        self.n = len(cams)
        self.registered = [False] * self.n
        self.stops = []                    # dict(obs=[(4,2) or None per cam], x=(3,) or None)
        self.still_px, self.still_frames = still_px, still_frames
        self.new_px, self.new_deg = new_px, new_deg
        self.moved_px, self.max_stops = moved_px, max_stops
        self.strikes = [0] * self.n
        self.prev = [None] * self.n
        self.prev_t = [None] * self.n
        self.still_n = [0] * len(cams)   # consecutive new frames per camera with the marker still
        self.still_since = [None] * len(cams)   # stamp of the first frame of that still run
        self.sigma = [None] * self.n        # per camera (position m, angle rad) from the fit
        self.capture_jitter_s = 0.06        # half a sensor frame at ~8 fps (measured stream rate)
        self.chi = None                     # residual RMS in units of each observation's sigma
        self.rms = None
        self.version = 0                   # bumped whenever camera poses change
        self.epoch = 0                     # bumped when the map restarts in a new world frame
        self.lock = threading.Lock()
        self.log = log
        # scene evidence (scene.py): the sheet's pose in the world (R, t: sheet -> world) once
        # known, the latest result, and a generation counter that invalidates results computed
        # before a camera moved or the map restarted
        self.scene = None
        self.sheet_pose = None
        self.sheet_flip = [False] * self.n           # per camera: use the sheet's 180-deg alternative
        # camera k -> the other orientation's pose, while the robot sightings can't tell the
        # two apart; the next scene pass searches both and what both cameras see decides
        self.flip_pending = {}
        self.scene_gen = 0
        self.moved = []                             # cameras forgotten since the app last looked
        # Can a camera move during the run? Off (the default): the cameras are taken to stay
        # where they are, so what the placement passes find is ADDED UP (a corner pair seen
        # again at the same pixels is the same evidence and counts once) and the poses settle.
        # On: each pass replaces the last, and a camera that disagrees is re-placed. With it on
        # and nothing moving, the poses wandered 0.8 deg a pass between the two cameras (8 Dec
        # 2026, robot off): each pass matched a different handful of corners, and matching with
        # a 2 px band lost half the true corner pairs (4.6 -> 8.7 per tick with poses held).
        self.may_move = bool(may_move)
        self.move_warning = None                    # still cameras that seem to disagree: said, not acted on
        self._vert_seen = [np.zeros((0, 3)) for _ in cams]   # every vertical-edge normal taken so far
        self._obj = np.c_[_marker_local(self.s), np.zeros(4)].astype(np.float64)

    def set_may_move(self, flag):
        """Switch the 'cameras may move' assumption (dashboard, or --cameras-may-move)."""
        with self.lock:
            flag = bool(flag)
            if flag != self.may_move:
                self.may_move = flag
                self.move_warning = None
                self.log("[livecal] cameras may move: " + ("ON - each placement pass replaces the last; "
                         "a disagreeing camera is re-placed" if flag else
                         "OFF - cameras taken as still: placement evidence adds up, poses settle"))

    def fix(self):
        """Use the poses already in the cameras (from `hq extrinsics`) and don't re-estimate."""
        self.fixed = True
        self.registered = [True] * self.n
        self.version += 1
        return self

    # ------------------------------------------------------------------ public
    def registered_cams(self):
        return [c for c, r in zip(self.cams, self.registered) if r]

    def usable(self):
        """Registered cameras with a pose uncertainty, however large. The map uses these
        straight away and blurs by their uncertainty; nothing waits for a fit to settle."""
        if getattr(self, "fixed", False):
            return list(self.cams)
        return [c for k, c in enumerate(self.cams) if self.registered[k] and self.sigma[k] is not None]

    def pose(self, corners):
        """Robot (pos, yaw, n_views) from the registered cameras, or None."""
        cs = [(c, cr) for c, cr, r in zip(self.cams, corners, self.registered) if r and cr is not None]
        if not cs:
            return None
        return robot_pose(self.cfg, [c for c, _ in cs], [cr for _, cr in cs])

    def update(self, corners, stamps=None, now=None, driven=False):
        """Feed one set of detections (one (4,2) array or None per camera). Returns True if
        it became a keyframe (and the camera poses may have changed). driven: HQ itself had
        the robot moving around when these frames were taken (autodrive.py); then only
        stopped keyframes are taken. The stamps say when HQ asked for each picture, not when
        the camera took it, and stop-and-go bursts are faster than the frame-to-frame speed
        suggests, so a moving keyframe could put the robot in two places at once while
        claiming half a pixel of noise (simulation, 6 Dec 2026: rms 0.4 -> 33 px). HQ's own
        driving stops after every burst anyway, so stopped views are never short."""
        if getattr(self, "fixed", False):
            return False
        now = time.time() if now is None else now
        seen = [k for k, c in enumerate(corners) if c is not None]
        ts = [now if stamps is None else stamps[k] for k in range(self.n)]
        fresh = stamps is None or all(now - stamps[k] < 1.0 for k in seen)
        # Stillness counts only frames a camera has newly delivered, so a frozen camera that
        # keeps returning its last frame can't fake a stop. Frame age doesn't matter when the
        # robot is still, so slow cameras (0.3 fps on a congested link, 6 Dec 2026) still give
        # stopped keyframes; `fresh` only gates moving ones.
        for k in range(self.n):
            if corners[k] is None or self.prev[k] is None:
                self.still_n[k] = 0
                self.still_since[k] = None if corners[k] is None else ts[k]
            elif stamps is None or self.prev_t[k] is None or ts[k] > self.prev_t[k]:
                if np.abs(corners[k] - self.prev[k]).max() >= self.still_px:
                    self.still_n[k], self.still_since[k] = 0, ts[k]
                else:
                    self.still_n[k] += 1
        # marker speed in each camera (px/s) and each frame's offset from the mean frame time
        speed = [None] * self.n
        for k in seen:
            if self.prev[k] is not None and self.prev_t[k] is not None and ts[k] > self.prev_t[k]:
                speed[k] = float(np.abs(corners[k] - self.prev[k]).max() / (ts[k] - self.prev_t[k]))
        t_ref = np.mean([ts[k] for k in seen]) if seen else now
        # timing error: the stamps' spread plus the camera's own frame-buffer age (up to one
        # sensor frame, ~1/8 s at the measured 8 fps; half of that on average)
        sig = [None if c is None or speed[k] is None
               else float(np.hypot(0.5, speed[k] * (abs(ts[k] - t_ref) + self.capture_jitter_s)))
               for k, c in enumerate(corners)]
        moving_ok = (fresh and not driven and len(seen) >= 2 and
                     all(speed[k] is not None for k in seen))
        self.prev = [None if c is None else np.asarray(c, float) for c in corners]
        self.prev_t = ts
        # A camera too slow to deliver two frames during a stop (one picture per 7-15 s on a
        # weak link, 6 Dec 2026) is vouched for by a faster one: its frame counts as stopped if
        # it was taken after another camera saw the robot come to rest, and that camera still
        # sees it there. (0.5 s margin: the camera may return a slightly older frame.)
        anchors = [j for j in seen if self.still_n[j] >= self.still_frames]
        stopped = bool(anchors) and all(
            self.still_n[k] >= self.still_frames or
            any(j != k and ts[k] >= self.still_since[j] + 0.5 for j in anchors)
            for k in seen)
        if not (stopped or moving_ok) or not self._is_new(corners):
            return False
        if stopped:
            sig = [None if c is None else 0.5 for c in corners]
        self._add_keyframe([None if c is None else np.asarray(c, float) for c in corners], sig,
                           ts=[ts[k] if corners[k] is not None else None for k in range(self.n)],
                           stopped=stopped)
        return True

    def settled(self, max_chi=3.0):
        """Registered cameras whose poses have been fitted with an uncertainty, and whose
        observations agree with the fit to within their own noise (residuals under max_chi
        sigma on average). No minimum number of keyframes: an early pose is used straight
        away, with its (large) uncertainty, and the map is blurred accordingly."""
        if getattr(self, "fixed", False):
            return list(self.cams)
        if self.chi is None or self.chi > max_chi:
            return []
        return [c for k, c in enumerate(self.cams) if self.registered[k] and self.sigma[k] is not None]

    def pose_sigma(self, k):
        """(position m, angle rad) uncertainty of camera k, or (0, 0) for fixed poses."""
        if getattr(self, "fixed", False):
            return getattr(self, "fixed_sigma", {}).get(k, (0.0, 0.0))
        return self.sigma[k]

    def status(self):
        return dict(registered=[c.name for c, r in zip(self.cams, self.registered) if r],
                    keyframes=len(self.stops), rms_px=None if self.rms is None else round(self.rms, 2),
                    moving_keyframes=sum(any(x is not None and x > 0.5 for x in st["sig"]) for st in self.stops),
                    sigma={c.name: None if sg is None else dict(pos_cm=round(100 * sg[0], 1),
                                                                angle_deg=round(float(np.degrees(sg[1])), 2))
                           for c, sg in zip(self.cams, self.sigma)},
                    views_per_cam={c.name: sum(st["obs"][k] is not None for st in self.stops)
                                   for k, c in enumerate(self.cams)},
                    scene=self.scene_status(), evidence=getattr(self, "evidence", None),
                    may_move=self.may_move, move_warning=self.move_warning)

    # ------------------------------------------------------------------ keyframes
    def _is_new(self, corners):
        """Somewhere (or at a heading) that no keyframe has covered yet, in some camera."""
        for k, c in enumerate(corners):
            if c is None:
                continue
            ctr, ang = marker_centre_px(c), np.arctan2(*(c[1] - c[0])[::-1])
            near = False
            for st in self.stops:
                o = st["obs"][k]
                if o is None:
                    continue
                d_ang = abs((np.arctan2(*(o[1] - o[0])[::-1]) - ang + np.pi) % (2 * np.pi) - np.pi)
                if np.linalg.norm(marker_centre_px(o) - ctr) < self.new_px and np.degrees(d_ang) < self.new_deg:
                    near = True
                    break
            if not near:
                return True
        return False

    def _add_keyframe(self, obs, sig=None, ts=None, stopped=None):
        with self.lock:
            st = dict(obs=obs, x=None, sig=sig if sig is not None else [None if o is None else 0.5 for o in obs],
                      ts=ts, stopped=stopped)
            if self.stops:
                self._check_moved(obs, st["sig"])           # may restart the map (empties stops)
            if not self.stops:
                st["x"] = np.zeros(3)                       # the robot's first pose = world origin
            else:
                rp = self.pose(obs)
                if rp is not None:
                    st["x"] = np.array([rp[0][0], rp[0][1], rp[1]])
            self.stops.append(st)
            if len(self.stops) > self.max_stops:            # keep the origin, drop the oldest after it
                del self.stops[1]
            # the state before any new camera is tried, to return to exactly if it is rejected
            snap = ([(c.R.copy(), c.t.copy()) for c in self.cams],
                    [None if x["x"] is None else x["x"].copy() for x in self.stops],
                    list(self.registered), list(self.sigma), self.chi, self.rms, self.sheet_pose)
            self._place_pending()
            self._register_new(st)
            self._place_pending()
            before = list(self.registered)
            self._bundle_adjust()
            new = [k for k in range(self.n) if self.registered[k] and not getattr(self, "_trusted", [False] * self.n)[k]]
            if self.chi is not None and self.chi > 3.0 and new and any(before):
                # the newest placement doesn't fit its own sightings (a mirror-image pose from
                # sightings too close together, typically): undo it and wait for more spread
                k = new[-1] if len(new) > 1 else new[0]
                if sum(self.registered) > 1 and k != self._first_cam():
                    chi = self.chi
                    # Back to exactly where things were: re-fitting from the failed attempt can
                    # leave the placed camera in a wrong solution (live, 6 Dec 2026: cam1 ended
                    # up 9 cm above the floor at 12 px after 24 rejected cam2 attempts).
                    poses, xs, reg, sig, self.chi, self.rms, self.sheet_pose = snap
                    for c, (R, t) in zip(self.cams, poses):
                        c.R, c.t = R, t
                    for x, x0 in zip(self.stops, xs):
                        x["x"] = x0 if x0 is not None else x["x"]
                    self.registered, self.sigma = reg, sig
                    self.registered[k], self.sigma[k] = False, None
                    # Its sightings don't agree with any one pose: most likely the camera was
                    # moved while it gathered them. Keep only its latest few and gather afresh.
                    mine = [x for x in self.stops if x["obs"][k] is not None]
                    for x in mine[:-2]:
                        x["obs"][k] = None
                        x["sig"][k] = None
                    if not hasattr(self, "why_not"):
                        self.why_not = {}
                    self.why_not[k] = f"sightings disagreed by {chi:.0f} sigma (moved?)"
                    self.log(f"[livecal] {self.cams[k].name}: placement doesn't fit the camera's sightings "
                             f"({chi:.1f} sigma): moved, or too few spread-out views; "
                             f"keeping the latest {min(2, len(mine))} sightings and gathering afresh")
            self._trusted = [r and (self.chi is not None and self.chi <= 3.0) or t
                             for r, t in zip(self.registered, getattr(self, "_trusted", [False] * self.n))]
            self.version += 1
        self.log(f"[livecal] keyframe {len(self.stops)}: " +
                 ", ".join(f"{c.name} {'ok' if r else '-'}" for c, r in zip(self.cams, self.registered)) +
                 ("" if self.rms is None else f"  rms {self.rms:.2f} px"))
        d = getattr(self, "fit_diag", None)
        if d:
            self.log("[livecal] marker tilt on the robot: %.1f deg +- %s deg" % (
                d["tilt_deg"], "?" if d["tilt_sigma_deg"] is None else d["tilt_sigma_deg"]) +
                ("" if d.get("sheet_tilt_deg") is None else "; sheet %.1f deg off flat" % d["sheet_tilt_deg"]))
            self.log("[livecal] misfit: chi %.2f; share marker %.0f%%, sheet %.0f%%, corners %.0f%%, verticals %.0f%%; " % (
                d["chi"], *(100 * d["share"][k] for k in ("marker", "sheet", "corners", "verticals"))) +
                "worst: " + ", ".join(f"{x['cam']} kf{x['kf']} {x['px']} px (sigma {x['sigma_px']}, "
                          f"{'stopped' if x['stopped'] else 'moving' if x['stopped'] is not None else '?'}"
                          + ("" if x["dt_s"] is None else ", dt %+.2f s" % x["dt_s"]) + ")"
                          for x in sorted(d["marker"], key=lambda x: -x["px"] / x["sigma_px"])[:3]))
            worst = sorted(d.get("detail", []), key=lambda x: -x["shape_px"] - np.hypot(*x["shift_px"]))[:3]
            for x in worst:                               # the three sightings that fit worst
                self.log(f"[livecal]   {x['cam']} kf{x['kf']}: marker {x['size_obs_px']} px seen, {x['size_pred_px']} px predicted; "
                         f"whole marker off by {x['shift_px']} px, remaining corner error {x['shape_px']} px")

    def _first_cam(self):
        st = self.stops[0] if self.stops else None
        return None if st is None else next((k for k, o in enumerate(st["obs"]) if o is not None), None)

    def _pnp_marker_to_cam(self, cam, c):
        """Marker->camera pose from one view; of IPPE's two planar solutions take the one
        that puts the camera above the marker and reprojects best."""
        n, rvs, tvs, errs = cv2.solvePnPGeneric(self._obj, c, cam.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        best = None
        for rv, tv, e in zip(rvs, tvs, np.ravel(errs)):
            R, _ = cv2.Rodrigues(rv)
            up = (-R.T @ tv.ravel())[2] > 0                 # camera on the printed side
            key = (not up, float(e))
            if best is None or key < best[0]:
                best = (key, R, tv.ravel())
        return best[1], best[2]

    def _pnp_marker_both(self, cam, c):
        """Both of IPPE's planar solutions (marker->camera) for one view."""
        n, rvs, tvs, errs = cv2.solvePnPGeneric(self._obj, c, cam.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        return [(cv2.Rodrigues(rv)[0], tv.ravel()) for rv, tv in zip(rvs, tvs)]

    def _place_from_shared(self, cam, shared, k, X, uv):
        """A camera's pose from its sightings of already-placed robot poses. All marker
        corners lie in one plane (z = marker height), and the robot often stays within a
        small patch, so a direct solve over all of them can collapse into a degenerate pose
        (camera in that plane, by the robot: live, 6 Dec 2026, cam2 "placed" 0.08 m up,
        rejected 30 times). Instead: every sighting gives two candidate poses from its own
        marker (as the first camera is placed); those with the camera above the marker are
        refined against all sightings, and the one that fits best is kept."""
        big = sorted(shared, key=lambda s: -cv2.contourArea(np.float32(s["obs"][k])))[:8]
        best = None
        for s in big:
            Rw, p = _rz(s["x"][2]), np.array([s["x"][0], s["x"][1], self.h])
            for Rcm, tcm in self._pnp_marker_both(cam, s["obs"][k]):
                R0 = Rcm @ Rw.T
                t0 = tcm - R0 @ p
                ok, rv, tv = cv2.solvePnP(X, uv, cam.K, None, cv2.Rodrigues(R0)[0], t0.reshape(3, 1),
                                          useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
                if not ok:
                    continue
                R, t = cv2.Rodrigues(rv)[0], tv.ravel()
                if (-R.T @ t)[2] <= self.h + 0.05:          # a camera below/at the marker: no
                    continue
                Xc = X @ R.T + t
                if (Xc[:, 2] <= 0).any():
                    continue
                e = np.sqrt(np.mean(np.sum(((Xc @ cam.K.T)[:, :2] / Xc[:, 2:] - uv) ** 2, axis=1)))
                if best is None or e < best[0]:
                    best = (e, R, t)
        return None if best is None else best[1:]

    def _register_new(self, st):
        """The first camera is placed from the origin keyframe alone (it defines the frame).
        Any other camera waits for 3 keyframes it shares with placed robot poses and is
        placed from all of them together: one ~25 px marker leaves two mirror-image
        solutions, corners spread over a metre leave one."""
        if st["x"] is None:
            return
        first = not any(self.registered)
        for k, cam in enumerate(self.cams):
            if self.registered[k] or st["obs"][k] is None:
                continue
            if first:
                Rw = _rz(st["x"][2]) @ cv2.Rodrigues(np.array([*self.tilt, 0.0]))[0]
                p = np.array([st["x"][0], st["x"][1], self.h])
                Rcm, tcm = self._pnp_marker_to_cam(cam, st["obs"][k])
                cam.R = Rcm @ Rw.T                          # Xm = Rw^T (Xw - p)
                cam.t = tcm - cam.R @ p
                first = False
            else:
                shared = [s for s in self.stops if s["x"] is not None and s["obs"][k] is not None]
                if len(shared) < getattr(self, "min_shared", 3):
                    continue
                X = np.vstack([_corners_world(s["x"], self.s, self.h, self.tilt) for s in shared])
                uv = np.vstack([s["obs"][k] for s in shared])
                best = self._place_from_shared(cam, shared, k, X, uv)
                if best is None:
                    continue
                cam.R, cam.t = best
            self.registered[k] = True
            self.strikes[k] = 0
            self.log(f"[livecal] {cam.name} registered at {np.round(cam.centre, 2)} m")

    def _place_pending(self):
        """Stops seen only by cameras that were unregistered at the time."""
        changed = True
        while changed:
            changed = False
            for st in self.stops:
                if st["x"] is None:
                    rp = self.pose(st["obs"])
                    if rp is not None:
                        st["x"] = np.array([rp[0][0], rp[0][1], rp[1]])
                        self._register_new(st)
                        changed = True

    def _views(self, k):
        return sum(st["obs"][k] is not None for st in self.stops)

    def _disagreement(self, k, obs, others):
        """Reprojection error (px) of camera k's view, given the robot pose from `others`."""
        rp = self.pose([obs[j] if j in others else None for j in range(self.n)])
        if rp is None:
            return None
        uv, z = self.cams[k].project(_corners_world([rp[0][0], rp[0][1], rp[1]], self.s, self.h, self.tilt))
        return float(np.sqrt(np.mean(np.sum((uv - obs[k]) ** 2, axis=1)))) if np.all(z > 0) else 1e9

    def _check_moved(self, obs, sig):
        """Has a camera moved? Only cameras with enough keyframes are judged: early on the
        poses are still rough and disagree for that reason alone.

        With 3+ cameras the odd one out is the one that moved. With 2, a disagreement
        can't say which one: each camera alone explains the marker equally well, because
        the robot's pose at each keyframe is unknown. Then the map restarts from the robot's
        current pose (relocalisation): the old frame can't be carried over reliably."""
        reg = [k for k in range(self.n) if self.registered[k] and obs[k] is not None
               and self._views(k) >= 5]
        if len(reg) < 2 or self.chi is None or self.chi > 3.0:
            return                     # an inconsistent fit is not evidence that a camera moved
        bad = []
        for k in reg:
            e = self._disagreement(k, obs, [j for j in reg if j != k])
            if e is not None and e > max(self.moved_px, 4 * max(x for x in sig if x is not None)):
                bad.append((k, e))
        if not bad:
            self.strikes = [0] * self.n
            self.move_warning = None
            return
        if not self.may_move:
            k, e = max(bad, key=lambda b_: b_[1])
            who = self.cams[k].name if len(reg) >= 3 and len(bad) == 1 else "the cameras"
            msg = (f"{who} disagree{'s' if who != 'the cameras' else ''} with the fit by {e:.0f} px. Cameras are "
                   f"taken as still, so no re-placement: after moving a camera, switch 'cameras may move' on")
            if msg.split(" by ")[0] != (self.move_warning or "").split(" by ")[0]:
                self.log("[livecal] " + msg)
            self.move_warning = msg
            return
        if len(reg) >= 3 and len(bad) == 1:
            k, e = bad[0]
            self.strikes[k] += 1
            self.log(f"[livecal] {self.cams[k].name} disagrees with the others by {e:.0f} px ({self.strikes[k]}/2)")
            if self.strikes[k] >= 2:
                self._forget(k)
            return
        self.strikes[0] += 1                                 # pair disagreement: count on slot 0
        self.log(f"[livecal] cameras disagree by {max(e for _, e in bad):.0f} px: one has moved "
                 f"({self.strikes[0]}/2)")
        if self.strikes[0] >= 2:
            self._restart()

    def _restart(self):
        self.log("[livecal] a camera moved, and two cameras can't identify the moved one: restarting the map "
                 "from the robot's current pose")
        self.stops = []
        self.registered = [False] * self.n
        self.strikes = [0] * self.n
        self.rms = None
        self.chi = None
        self.sigma = [None] * self.n
        self._trusted = [False] * self.n
        self.epoch += 1
        self.scene, self.sheet_pose, self.sheet_flip = None, None, [False] * self.n
        self.flip_pending = {}
        self.scene_gen += 1
        self.moved = list(range(self.n))

    def _forget(self, k):
        self.log(f"[livecal] {self.cams[k].name} has moved: re-registering")
        self.registered[k] = False
        self.scene = None
        self.scene_gen += 1
        self.moved.append(k)
        if not any(self.registered[j] for j in range(self.n) if j != k):
            self.sheet_pose = None
        self.strikes[k] = 0
        self.sigma[k] = None
        for st in self.stops:
            st["obs"][k] = None
            st["sig"][k] = None
        self.stops = [self.stops[0]] + [st for st in self.stops[1:] if any(o is not None for o in st["obs"])]

    # ------------------------------------------------------------------ scene evidence
    def scene_update(self, res, gen):
        """Take a scene.py result (computed for scene generation `gen`): fix the sheet's pose
        in the world from a placed camera that sees it, place any camera that sees the sheet
        too (no robot sighting needed), then refit everything together."""
        if getattr(self, "fixed", False) or res is None or gen != self.scene_gen:
            return False
        with self.lock:
            # The fit runs on its own thread, and the main loop reads the same camera objects
            # without waiting (robot position, the map, the dashboard). It used to try each
            # candidate placement on them directly, so every tick that landed mid-fit saw a pose
            # that was being tried and then thrown away: 9 Dec, cam2 jumped 2.8 m and 180 deg
            # (the sheet's two orientations, both rejected) and back, every few seconds, taking
            # the robot's position with it. Now the fit works on a private copy, and only the
            # result is handed over, all at once.
            w = self._work_copy()
            w._scene_update_locked(res)
            self._take(w)
        return True

    def _work_copy(self):
        """A private copy of the whole calibration state to fit on. Shares what the fit never
        changes: the lock, the log, and each camera's undistortion maps."""
        memo = {id(self.lock): self.lock, id(self.log): self.log}
        src = getattr(self, "scene_src", None)       # HQ's scene-evidence worker (threads, frames)
        if src is not None:
            memo[id(src)] = src
        for c in self.cams:
            memo[id(c._maps)] = c._maps
        return copy.deepcopy(self, memo)

    def _take(self, w):
        """Adopt a finished fit: poses go into the existing camera objects (the rest of HQ holds
        them), everything else is taken over as it stands."""
        for c, cw in zip(self.cams, w.cams):
            c.R, c.t = cw.R.copy(), cw.t.copy()
        d = dict(w.__dict__)
        d.pop("cams"); d.pop("lock"); d.pop("log")
        self.__dict__.update(d)

    def _scene_update_locked(self, res):
        if True:
            if not self.may_move and self.scene is not None:
                self.scene = self._merge_scene(self.scene, res)
            else:
                self.scene = dict(res, pair_ok=[np.ones(len(p[2]), bool) for p in res["pairs"]])
            before = ([c.R.copy() for c in self.cams], [c.centre.copy() for c in self.cams],
                      list(self.registered), list(self.sheet_flip), self.version)
            self._decide_flips(res.get("flip_check") or {})
            if any(self.registered):
                self._sheet_init()
                self._place_from_sheet()
                self._bundle_adjust()
                self._trusted = [r and (self.chi is not None and self.chi <= 3.0) or t
                                 for r, t in zip(self.registered, getattr(self, "_trusted", [False] * self.n))]
                # Still cameras: a refit on (nearly) the same evidence moves the poses by a hair.
                # Only a real change counts as new poses (each one rebuilds the floor mapping
                # between the cameras, 1.5-7 s).
                if self.may_move or self.version != before[4] or self._poses_moved(before):
                    self.version += 1

    def _poses_moved(self, before, deg=0.05, m=0.005):
        Rs, Cs, reg, flips, _ = before
        if reg != self.registered or flips != self.sheet_flip:
            return True
        for c, R0, C0 in zip(self.cams, Rs, Cs):
            a = np.degrees(np.arccos(np.clip((np.trace(R0.T @ c.R) - 1) / 2, -1, 1)))
            if a > deg or np.linalg.norm(c.centre - C0) > m:
                return True
        return False

    def _merge_scene(self, old, new, tol_px=1.5, max_pairs=600, max_vert=200, sheet_n=20):
        """Still cameras: add a placement pass's evidence to what is known instead of replacing
        it. The pictures don't move, so the same thing is found at the same pixels:
        - corner pairs: one seen again (both views within tol_px of a known pair) is the same
          evidence and isn't added again; a pair the fit has rejected stays rejected;
        - the sheet: its corners are averaged over passes (up to sheet_n), at the same noise
          (repeat looks at one picture aren't independent); kept if a pass misses it;
        - vertical edges: a normal not seen before is added; one seen before is either kept
          already or was rejected by the fit.
        Everything else (the placement search's own result, display) is the new pass's."""
        out = dict(new)
        # corner pairs, per camera pair
        old_by = {(p[0], p[1]): (p, ok) for p, ok in zip(old["pairs"], old["pair_ok"])}
        new_by = {(p[0], p[1]): p for p in new["pairs"]}
        pairs, oks = [], []
        for key in sorted(set(old_by) | set(new_by)):
            if key in old_by:
                (a, b, U1, U2, band), ok = old_by[key]
                U1, U2, ok = np.asarray(U1, float).reshape(-1, 2), np.asarray(U2, float).reshape(-1, 2), ok.copy()
            else:
                (a, b), U1, U2, ok, band = key, np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, bool), None
            if key in new_by:
                _, _, n1, n2, band = new_by[key]
                n1, n2 = np.asarray(n1, float).reshape(-1, 2), np.asarray(n2, float).reshape(-1, 2)
                if len(U1) and len(n1):
                    d = np.maximum(np.linalg.norm(n1[:, None] - U1[None], axis=2),
                                   np.linalg.norm(n2[:, None] - U2[None], axis=2))
                    fresh = d.min(1) >= tol_px
                else:
                    fresh = np.ones(len(n1), bool)
                U1, U2 = np.vstack([U1, n1[fresh]]), np.vstack([U2, n2[fresh]])
                ok = np.r_[ok, np.ones(int(fresh.sum()), bool)]
            if len(U1) > max_pairs:                       # oldest go first
                U1, U2, ok = U1[-max_pairs:], U2[-max_pairs:], ok[-max_pairs:]
            pairs.append((a, b, U1, U2, band))
            oks.append(ok)
        out["pairs"], out["pair_ok"] = pairs, oks
        # the sheet
        out["sheet"] = list(new["sheet"])
        for k in range(self.n):
            o, n_ = old["sheet"][k], new["sheet"][k]
            if n_ is None:
                out["sheet"][k] = o
            elif o is not None and np.shape(o["px"]) == np.shape(n_["px"]) and \
                    np.allclose(o["obj"], n_["obj"]) and np.abs(np.asarray(o["px"]) - n_["px"]).max() < 5.0:
                c = min(o.get("n_avg", 1), sheet_n - 1)
                s_ = dict(n_)
                s_["px"] = (np.asarray(o["px"], float) * c + np.asarray(n_["px"], float)) / (c + 1)
                if o.get("px_alt") is not None and n_.get("px_alt") is not None and \
                        np.shape(o["px_alt"]) == np.shape(n_["px_alt"]):
                    s_["px_alt"] = (np.asarray(o["px_alt"], float) * c + np.asarray(n_["px_alt"], float)) / (c + 1)
                s_["n_avg"] = c + 1
                out["sheet"][k] = s_
        # vertical edges
        out["vert"] = list(new["vert"])
        for k in range(self.n):
            o, n_ = old["vert"][k], new["vert"][k]
            N = np.zeros((0, 3)) if o is None else np.asarray(o[0]).reshape(-1, 3)
            S = np.zeros(0) if o is None else np.asarray(o[1]).ravel()
            if n_ is not None and len(n_[0]):
                nn, ns = np.asarray(n_[0]).reshape(-1, 3), np.asarray(n_[1]).ravel()
                seen = self._vert_seen[k]
                fresh = np.ones(len(nn), bool) if not len(seen) else \
                    (np.abs(nn @ seen.T).max(1) < np.cos(np.radians(0.3)))
                N, S = np.vstack([N, nn[fresh]])[-max_vert:], np.r_[S, ns[fresh]][-max_vert:]
                self._vert_seen[k] = np.vstack([seen, nn[fresh]])[-4 * max_vert:]
            out["vert"][k] = (N, S) if len(N) or o is not None else n_
        return out

    def _decide_flips(self, checks, margin=1.5, min_gap=4):
        """Settle a provisional sheet orientation (flip_pending) by the scene pass's placement
        search of both: the orientation whose placement explains clearly more (margin times
        as much, and min_gap more) wins; otherwise ask again next pass."""
        for k, (s_cur, s_alt) in checks.items():
            if k not in self.flip_pending or self.sheet_pose is None:
                continue
            name = self.cams[k].name
            if s_alt >= margin * s_cur and s_alt - s_cur >= min_gap:
                alt = self.flip_pending.pop(k)
                Rw, tw = self.sheet_pose
                self.sheet_flip[k] = alt["flip"]
                Rs, ts = self._sheet_to_cam(k)
                c = self.cams[k]
                c.R = Rs @ Rw.T
                c.t = ts - c.R @ tw
                self._bundle_adjust()
                self.version += 1
                self.log(f"[livecal] {name}: the sheet's other orientation explains more of both cameras' "
                         f"views ({s_alt} against {s_cur}): turned round, now at {np.round(c.centre, 2)} m")
            elif s_cur >= margin * s_alt and s_cur - s_alt >= min_gap:
                self.flip_pending.pop(k)
                self.log(f"[livecal] {name}: sheet orientation confirmed by both cameras' views "
                         f"({s_cur} against {s_alt} for the other)")
            else:
                self.log(f"[livecal] {name}: sheet orientation still undecided ({s_cur} against {s_alt})")

    def scene_status(self):
        sc = self.scene
        if sc is None:
            return None
        return dict(sheet=[None if r is None else r["n_squares"] for r in sc["sheet"]],
                    sheet_placed=self.sheet_pose is not None,
                    verticals=[0 if v is None else len(v[0]) for v in sc["vert"]],
                    corner_pairs=int(sum(ok.sum() for ok in sc["pair_ok"])),
                    band_px=[round(p[4], 1) for p in sc["pairs"]],
                    consensus={f"{self.cams[i].name}-{self.cams[j].name}": None if r is None else dict(
                        corners=r["n_points"], sheet=r["n_fixed_kept"], edges=r["n_lines"], vps=r["n_vps"],
                        rival=r["rival"], ambiguous=r["ambiguous"], moved_deg=round(r["moved_deg"], 2))
                        for (i, j), r in sc.get("consensus", {}).items()})

    def _sheet_obs(self, k):
        sh = None if self.scene is None else self.scene["sheet"][k]
        if sh is None:
            return None
        obj = np.c_[sh["obj"], np.zeros(len(sh["obj"]))]
        return obj, np.asarray(sh["px_alt"] if self.sheet_flip[k] else sh["px"], float), sh["sigma_px"]

    def _sheet_to_cam(self, k):
        obj, px, _ = self._sheet_obs(k)
        K = self.cams[k].K
        ok, rv, tv = cv2.solvePnP(obj, px, K, None, flags=cv2.SOLVEPNP_IPPE)
        ok, rv, tv = cv2.solvePnP(obj, px, K, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
        return cv2.Rodrigues(rv)[0], tv.ravel()

    def _sheet_init(self):
        if self.sheet_pose is not None:
            # Set once, from the first fit, it stayed: 9 Dec 17:23, cam1's first fit covered 10 of
            # the 18 squares and put the sheet 20 cm under the floor, and through it cam1 also
            # took the wrong one of the marker's two readings (placed +-70 cm, 26 deg); cam2 then
            # fitted nowhere. While no other camera hangs on the sheet, a later fit by the same
            # camera covering more squares replaces it, from the start.
            src = getattr(self, "sheet_src", None)
            sh = None if src is None or self.scene is None else self.scene["sheet"][src[0]]
            alone = src is not None and sum(self.registered) == 1 and self.registered[src[0]]
            if not (alone and sh is not None and sh["n_squares"] > src[1]):
                return
            self.log(f"[livecal] sheet refitted by {self.cams[src[0]].name}: {sh['n_squares']} squares "
                     f"against {src[1]}; placing the sheet again")
            self.sheet_pose = None
        ks = [k for k in range(self.n) if self.registered[k] and self._sheet_obs(k) is not None]
        if not ks:
            return
        k = max(ks, key=lambda k: len(self._sheet_obs(k)[0]))
        Rs, ts = self._sheet_to_cam(k)
        c = self.cams[k]
        self._settle_marker_reading(k, Rs[:, 2])
        self.sheet_pose = (c.R.T @ Rs, c.R.T @ (ts - c.t))
        self.sheet_src = (k, self.scene["sheet"][k]["n_squares"])
        self.log(f"[livecal] sheet found by {c.name} ({self.scene['sheet'][k]['n_squares']} squares) "
                 f"at {np.round(self.sheet_pose[1], 2)} m")

    def _settle_marker_reading(self, k, n_sheet, margin_deg=10.0):
        """A camera placed from one view of the marker alone has two readings of it to choose
        from (IPPE's pair), and from overhead they fit almost equally: 05:18, cam2 took the one
        41 deg off the sheet (0.20 px) over the one 7.6 deg off it (0.35 px), so the whole
        world came out tilted 41 deg (the sheet 0.31 m off the floor, cam1's marker "too big",
        the uncertainty up). In 45 of cam1's 46 frames its best reading had the marker level
        with the sheet. The fit can't get from one reading to the other by itself (they are
        separate minima), so here, once the sheet is seen by that camera, the reading whose
        marker lies closest to the sheet's plane is taken, if it is clearly closer (margin)."""
        if sum(self.registered) != 1 or not self.stops:
            return
        st = next((s for s in self.stops if s["x"] is not None and s["obs"][k] is not None), None)
        if st is None:
            return
        cam = self.cams[k]
        ang = lambda n: float(np.degrees(np.arccos(min(1.0, abs(n @ n_sheet) / np.linalg.norm(n)))))
        now = ang(cam.R[:, 2])                              # the world's up, in this camera
        (Rcm, tcm), a = min(((rt, ang(rt[0][:, 2])) for rt in self._pnp_marker_both(cam, st["obs"][k])),
                            key=lambda x: x[1])
        if a > now - margin_deg:
            return
        Rw = _rz(st["x"][2]) @ cv2.Rodrigues(np.array([*self.tilt, 0.0]))[0]
        p = np.array([st["x"][0], st["x"][1], self.h])
        cam.R = Rcm @ Rw.T
        cam.t = tcm - cam.R @ p
        for s in self.stops:                                # the robot poses follow the camera
            if s is not st and s["obs"][k] is not None:
                rp = self.pose(s["obs"])
                if rp is not None:
                    s["x"] = np.array([rp[0][0], rp[0][1], rp[1]])
        self.log(f"[livecal] {cam.name}: marker view reads two ways; the other reading has the "
                 f"marker level with the sheet ({a:.0f} deg off, against {now:.0f} deg): re-placed at "
                 f"{np.round(cam.centre, 2)} m")

    def _snapshot(self):
        return ([(c.R.copy(), c.t.copy()) for c in self.cams],
                [None if x["x"] is None else x["x"].copy() for x in self.stops],
                list(self.registered), list(self.sigma), self.chi, self.rms, self.sheet_pose,
                list(self.sheet_flip))

    def _restore(self, snap):
        poses, xs, self.registered, self.sigma, self.chi, self.rms, self.sheet_pose, self.sheet_flip = \
            snap[0], snap[1], list(snap[2]), list(snap[3]), snap[4], snap[5], snap[6], list(snap[7])
        for c, (R, t) in zip(self.cams, poses):
            c.R, c.t = R.copy(), t.copy()
        for x, x0 in zip(self.stops, xs):
            x["x"] = None if x0 is None else x0.copy()

    def _place_from_sheet(self):
        """A camera that sees the sheet, when a placed camera sees it too, is placed through
        it: camera <- sheet (its own view) <- world (the sheet's pose). Both of the sheet's
        orientations (as fitted, and turned 180 deg) are tried; the fitted one is kept unless
        only the other fits all the evidence (robot sightings, corners) within 3 sigma."""
        if self.sheet_pose is None:
            return
        Rw, tw = self.sheet_pose
        for k in range(self.n):
            if self.registered[k] or self._sheet_obs(k) is None:
                continue
            snap = self._snapshot()
            tried = []
            for flip in (False, True):
                self.sheet_flip[k] = flip
                Rs, ts = self._sheet_to_cam(k)
                c = self.cams[k]
                c.R = Rs @ Rw.T
                c.t = ts - c.R @ tw
                self.registered[k] = True
                self._bundle_adjust()
                tried.append((self.chi, flip, self._snapshot()))
                self._restore(snap)
            ok = [t for t in tried if t[0] is not None and t[0] <= 3.0]
            if not ok:
                if not hasattr(self, "why_not"):
                    self.why_not = {}
                self.why_not[k] = (f"sees the sheet, but neither orientation fits the other evidence "
                                   f"({', '.join('-' if t[0] is None else f'{t[0]:.1f}' for t in tried)} sigma)")
                self.log(f"[livecal] {self.cams[k].name}: {self.why_not[k]}")
                continue
            chi, flip, best = ok[0]
            self._restore(best)
            other = tried[1 - int(flip)][0]
            self.log(f"[livecal] {self.cams[k].name} registered from the sheet at "
                     f"{np.round(self.cams[k].centre, 2)} m (fit {chi:.2f} sigma; sheet turned 180 deg: "
                     f"{'-' if other is None else f'{other:.1f}'} sigma)")
            if len(ok) == 2:
                # both orientations fit the robot sightings: provisional. The scene pass
                # searches both placements; the one that explains more of what both cameras
                # see (the skirting, box edges, corners; not the sheet, which fits either) wins.
                alt = ok[1]
                R_alt, t_alt = alt[2][0][k]
                self.flip_pending[k] = dict(flip=alt[1], R=R_alt.copy(), t=t_alt.copy(), chi=(chi, alt[0]))
                self.log(f"[livecal] {self.cams[k].name}: both sheet orientations fit the robot sightings; "
                         f"the next scene pass decides from both cameras' views")
            if hasattr(self, "why_not"):
                self.why_not.pop(k, None)

    # ------------------------------------------------------------------ bundle adjustment
    def _bundle_adjust(self, _again=6):
        """One fit over everything the placed cameras have seen: robot marker sightings (camera
        poses and robot poses), the sheet (its pose, if two placed cameras see it), corners
        both cameras agree on (their 3D positions), and vertical edges (each camera's tilt).
        Corners that still disagree by over 3 sigma after the fit are dropped and it refits."""
        ks = [k for k in range(self.n) if self.registered[k]]
        sts = [st for st in self.stops if st["x"] is not None]
        obs = [(i, j, st["obs"][k], st["sig"][k]) for j, st in enumerate(sts) for i, k in enumerate(ks)
               if st["obs"][k] is not None]
        if not sts or not ks:
            return
        sc = self.scene
        sheet = []
        if sc is not None and self.sheet_pose is not None:
            sheet = [(i, *self._sheet_obs(k)) for i, k in enumerate(ks) if self._sheet_obs(k) is not None]
            if len(sheet) < 2:
                sheet = []
        pts = []                                             # (i, j, u1, u2, X0)
        if sc is not None:
            for (a, b, u1, u2, band), ok in zip(sc["pairs"], sc["pair_ok"]):
                if a in ks and b in ks and ok.any():
                    from .geometry import triangulate_points
                    X = triangulate_points(self.cams[a], u1[ok], self.cams[b], u2[ok])
                    for m in range(len(X)):
                        pts.append((ks.index(a), ks.index(b), u1[ok][m], u2[ok][m], X[m]))
        verts = []                                           # (i, normals, sigmas, camera k)
        if sc is not None:
            for i, k in enumerate(ks):
                v = sc["vert"][k]
                if v is not None and len(v[0]):
                    verts.append((i, v[0], v[1], k))
        if len(sts) < 2 and not (sheet or pts or verts):
            return
        if not obs and not sheet:
            return
        from .scene import CORNER_PX
        nc, ns, nsh, npt = len(ks), len(sts), 6 if sheet else 0, len(pts)
        o_st, o_sh = 6 * nc, 6 * nc + 3 * (ns - 1)
        o_pt = o_sh + nsh
        o_tl = o_pt + 3 * npt                                # the marker's tilt on the robot (2)
        npar = o_tl + 2

        def unpack(p):
            return p[:6 * nc].reshape(nc, 6), np.vstack([sts[0]["x"], p[o_st:o_sh].reshape(ns - 1, 3)])

        def proj(pose, K, X):
            R = cv2.Rodrigues(pose[:3])[0]
            Xc = X @ R.T + pose[3:]
            return (Xc @ K.T)[:, :2] / Xc[:, 2:]

        n_v = sum(len(v[1]) for v in verts)
        n_res = 8 * len(obs) + 2 + sum(2 * len(o[1]) for o in sheet) + (2 if sheet else 0) + 4 * npt + n_v

        def residuals(p):
            poses, xs = unpack(p)
            out = np.empty(n_res)
            m = 0
            for i, j, o, sg in obs:
                uv = proj(poses[i], self.cams[ks[i]].K, _corners_world(xs[j], self.s, self.h, p[o_tl:o_tl + 2]))
                out[m:m + 8] = (uv - o).ravel() / sg
                m += 8
            # The marker's tilt on the robot: one fixed tilt for every sighting, inferred like
            # the robot poses. Weak prior around level (TILT_PRIOR), so that with only
            # overhead views (which can hardly tell tilt) it stays level rather than wanders.
            out[m:m + 2] = p[o_tl:o_tl + 2] / TILT_PRIOR
            m += 2
            if sheet:
                Rs, ts = cv2.Rodrigues(p[o_sh:o_sh + 3])[0], p[o_sh + 3:o_sh + 6]
                for i, obj, px, sg in sheet:
                    uv = proj(poses[i], self.cams[ks[i]].K, obj @ Rs.T + ts)
                    out[m:m + 2 * len(px)] = (uv - px).ravel() / sg
                    m += 2 * len(px)
                # The sheet lies flat, so its normal is the world's vertical (to SHEET_FLAT).
                # This is what tells the marker's tilt apart from the cameras' own: on 05:18
                # the card sat ~38 deg off level, and with the level card taken as the floor's
                # orientation the sheet came out 0.31 m off the floor. Without it the two
                # can only be told apart once the robot has turned (the tilt then sweeps a
                # cone around the vertical), and the cameras stayed at +-65-98 cm until then.
                out[m:m + 2] = Rs[:2, 2] / SHEET_FLAT
                m += 2
            if npt:
                X = p[o_pt:o_tl].reshape(npt, 3)
                for q, (i, j, u1, u2, _) in enumerate(pts):
                    out[m:m + 2] = (proj(poses[i], self.cams[ks[i]].K, X[q:q + 1])[0] - u1) / CORNER_PX
                    out[m + 2:m + 4] = (proj(poses[j], self.cams[ks[j]].K, X[q:q + 1])[0] - u2) / CORNER_PX
                    m += 4
            for i, nrm, sg, _ in verts:
                up = cv2.Rodrigues(poses[i][:3])[0][:, 2]     # world vertical in camera coordinates
                out[m:m + len(sg)] = (nrm @ up) / sg
                m += len(sg)
            return out

        A = lil_matrix((n_res, npar), dtype=int)
        m = 0
        for i, j, _, _ in obs:
            A[m:m + 8, 6 * i:6 * i + 6] = 1
            if j > 0:
                A[m:m + 8, o_st + 3 * (j - 1):o_st + 3 * j] = 1
            A[m:m + 8, o_tl:o_tl + 2] = 1
            m += 8
        A[m, o_tl] = A[m + 1, o_tl + 1] = 1
        m += 2
        for i, obj, px, sg in sheet:
            A[m:m + 2 * len(px), 6 * i:6 * i + 6] = 1
            A[m:m + 2 * len(px), o_sh:o_sh + 6] = 1
            m += 2 * len(px)
        if sheet:
            A[m:m + 2, o_sh:o_sh + 3] = 1
            m += 2
        for q, (i, j, *_ ) in enumerate(pts):
            A[m:m + 2, 6 * i:6 * i + 6] = 1
            A[m + 2:m + 4, 6 * j:6 * j + 6] = 1
            A[m:m + 4, o_pt + 3 * q:o_pt + 3 * q + 3] = 1
            m += 4
        for i, nrm, sg, _ in verts:
            A[m:m + len(sg), 6 * i:6 * i + 3] = 1
            m += len(sg)
        blocks = [np.r_[cv2.Rodrigues(self.cams[k].R)[0].ravel(), self.cams[k].t] for k in ks]
        blocks += [st["x"] for st in sts[1:]]
        if sheet:
            blocks.append(np.r_[cv2.Rodrigues(self.sheet_pose[0])[0].ravel(), self.sheet_pose[1]])
        blocks += [q[4] for q in pts]
        blocks.append(self.tilt.copy())
        p0 = np.concatenate(blocks)
        sol = least_squares(residuals, p0, jac_sparsity=A, loss="huber", f_scale=4.0,
                            x_scale="jac", max_nfev=80)
        # corners and vertical edges that still disagree with everything else by over 3 sigma
        # are dropped, the worst first: only those within half of the largest disagreement go
        # each round, then it refits (up to 6 rounds). Dropping all over 3 sigma at once drops
        # good ones that the bad ones have pulled the fit away from (6 Dec 2026: cam1's 4
        # wrong verticals stayed, cam2's good ones went). Verticals need this as much as
        # corners: a camera whose tilt is unsure (7 deg) takes edges 6-17 deg off vertical as
        # vertical; they disagree with the sheet and the corners, which raises the
        # uncertainty, which lets in more of them.
        if _again and (npt or n_v):
            rc = np.abs(sol.fun[n_res - 4 * npt - n_v:n_res - n_v].reshape(npt, 4)).max(1) if npt else np.zeros(0)
            rv = np.abs(sol.fun[n_res - n_v:]) if n_v else np.zeros(0)
            worst = max(rc.max(initial=0), rv.max(initial=0))
            if worst > 3.0:
                cut = max(3.0, worst / 2)
                bad = rc > cut
                q = 0
                for (a, b, u1, u2, band), ok in zip(sc["pairs"], sc["pair_ok"]):
                    if a in ks and b in ks:
                        idx = np.nonzero(ok)[0]
                        ok[idx[bad[q:q + len(idx)]]] = False
                        q += len(idx)
                m = 0
                for i, nrm, sg, k in verts:
                    keep = rv[m:m + len(sg)] <= cut
                    m += len(sg)
                    if not keep.all():
                        sc["vert"][k] = (nrm[keep], sg[keep])
                        if sc.get("segs") is not None and sc["segs"][k] is not None and len(sc["segs"][k]) == len(keep):
                            sc["segs"][k] = sc["segs"][k][keep]
                return self._bundle_adjust(_again=_again - 1)
        poses, xs = unpack(sol.x)
        for i, k in enumerate(ks):
            self.cams[k].R = cv2.Rodrigues(poses[i, :3])[0]
            self.cams[k].t = poses[i, 3:].copy()
        for st, x in zip(sts, xs):
            st["x"] = x
        if sheet:
            self.sheet_pose = (cv2.Rodrigues(sol.x[o_sh:o_sh + 3])[0], sol.x[o_sh + 3:o_sh + 6].copy())
        if obs:
            w = np.repeat([sg for _, _, _, sg in obs], 8)
            self.rms = float(np.sqrt(np.mean((sol.fun[:8 * len(obs)] * w) ** 2)))   # px, marker corners
        dof = max(len(sol.fun) - npar, 1)
        self.chi = float(np.sqrt(np.sum(sol.fun ** 2) / dof))          # in units of sigma
        self.tilt = sol.x[o_tl:o_tl + 2].copy()
        try:
            J_ = sol.jac.toarray() if hasattr(sol.jac, "toarray") else np.asarray(sol.jac)
            Ct = np.linalg.pinv(J_.T @ J_)[o_tl:o_tl + 2, o_tl:o_tl + 2] * max(1.0, self.chi ** 2)
            self.tilt_sigma = float(np.sqrt(max(np.trace(Ct), 0)))
        except np.linalg.LinAlgError:
            self.tilt_sigma = None
        # Where the misfit is: each marker sighting's error in px (per camera and keyframe),
        # and each kind of evidence's share of the total squared misfit, so a rise in chi
        # (which scales the uncertainty up) can be traced to what disagrees.
        diag, m = dict(marker=[], share={}), 0
        tot = float(np.sum(sol.fun ** 2)) or 1.0
        for i, j, o, sg in obs:
            r = sol.fun[m:m + 8]
            st_ = sts[j]
            rv = (r * sg).reshape(4, 2)                       # predicted - observed, px, per corner
            ctr = o.mean(0)
            size_o = float(np.linalg.norm(np.roll(o, 1, 0) - o, axis=1).mean())
            pred = o + rv
            size_p = float(np.linalg.norm(np.roll(pred, 1, 0) - pred, axis=1).mean())
            diag.setdefault("detail", []).append(dict(cam=self.cams[ks[i]].name, kf=j + 1,
                shift_px=np.round(rv.mean(0), 2).tolist(), size_obs_px=round(size_o, 1),
                size_pred_px=round(size_p, 1), shape_px=round(float(np.sqrt(np.mean((rv - rv.mean(0)) ** 2))), 2)))
            diag["marker"].append(dict(cam=self.cams[ks[i]].name, kf=j + 1,
                                       px=round(float(np.sqrt(np.mean((r * sg) ** 2))), 2), sigma_px=round(float(sg), 2),
                                       stopped=st_.get("stopped"),
                                       dt_s=None if not st_.get("ts") or st_["ts"][ks[i]] is None else
                                       round(float(st_["ts"][ks[i]] - np.mean([t_ for t_ in st_["ts"] if t_ is not None])), 2)))
            m += 8
        diag["share"]["marker"] = round(float(np.sum(sol.fun[:m] ** 2)) / tot, 3)
        m += 2                                              # the tilt prior
        diag["tilt_deg"] = round(float(np.degrees(np.linalg.norm(self.tilt))), 1)
        diag["tilt_sigma_deg"] = None if self.tilt_sigma is None else round(float(np.degrees(self.tilt_sigma)), 1)
        k0 = m
        m += sum(2 * len(o[1]) for o in sheet)
        diag["share"]["sheet"] = round(float(np.sum(sol.fun[k0:m] ** 2)) / tot, 3)
        if sheet:                                           # the sheet-lies-flat prior
            diag["sheet_tilt_deg"] = round(float(np.degrees(np.arcsin(min(1.0, np.linalg.norm(sol.fun[m:m + 2]) * SHEET_FLAT)))), 1)
            m += 2
        diag["share"]["corners"] = round(float(np.sum(sol.fun[m:m + 4 * npt] ** 2)) / tot, 3)
        diag["share"]["verticals"] = round(float(np.sum(sol.fun[m + 4 * npt:] ** 2)) / tot, 3)
        diag["chi"] = round(self.chi, 2)
        self.fit_diag = diag
        self.evidence = dict(marker=len(obs), sheet=sum(len(o[1]) for o in sheet), corners=npt,
                             verticals=n_v)
        self._covariance(sol, ks, nc)
        self.sheet_sigma = None
        if sheet:
            J = sol.jac.toarray() if hasattr(sol.jac, "toarray") else np.asarray(sol.jac)
            C = np.linalg.pinv(J.T @ J)[o_sh:o_sh + 6, o_sh:o_sh + 6] * max(1.0, self.chi ** 2)
            self.sheet_sigma = (float(np.sqrt(max(np.trace(C[3:, 3:]), 0))),
                                float(np.sqrt(max(np.trace(C[:3, :3]), 0))))

    def _covariance(self, sol, ks, nc):
        """Each camera's position and angle uncertainty from the fit: covariance =
        (J^T J)^-1, scaled up (never down) by how badly the residuals exceed their sigmas.
        Relative to the world frame, which the first keyframe fixes."""
        J = sol.jac.toarray() if hasattr(sol.jac, "toarray") else np.asarray(sol.jac)
        try:
            cov = np.linalg.pinv(J.T @ J) * max(1.0, self.chi ** 2)
        except np.linalg.LinAlgError:
            return
        for i, k in enumerate(ks):
            C6 = cov[6 * i:6 * i + 6, 6 * i:6 * i + 6]
            p = np.r_[cv2.Rodrigues(self.cams[k].R)[0].ravel(), self.cams[k].t]

            def centre(q):
                R = cv2.Rodrigues(q[:3])[0]
                return -R.T @ q[3:]
            Jc = np.zeros((3, 6))
            for a in range(6):
                d = np.zeros(6); d[a] = 1e-6
                Jc[:, a] = (centre(p + d) - centre(p - d)) / 2e-6
            pos = float(np.sqrt(max(np.trace(Jc @ C6 @ Jc.T), 0)))
            ang = float(np.sqrt(max(np.trace(C6[:3, :3]), 0)))
            # Systematic part that more keyframes can't average away: blur pulls a small
            # marker's corners ~0.5 px inward (measured, see CLAUDE.md), so the marker reads
            # small by 0.5 px / its side and every distance from the origin scales with it.
            sides = [np.linalg.norm(np.roll(st["obs"][k], 1, 0) - st["obs"][k], axis=1).mean()
                     for st in self.stops if st["obs"][k] is not None]
            scale = 0.5 / max(np.median(sides), 1.0) if sides else 0.0
            pos = float(np.hypot(pos, scale * np.linalg.norm(self.cams[k].centre)))
            self.sigma[k] = (pos, ang)

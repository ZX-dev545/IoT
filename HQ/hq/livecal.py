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
import threading
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .markers import marker_centre_px, robot_pose


def _marker_local(s):
    return np.array([[-s / 2, s / 2], [s / 2, s / 2], [s / 2, -s / 2], [-s / 2, -s / 2]])


def _corners_world(xyyaw, s, h):
    x, y, yaw = xyyaw
    c, sn = np.cos(yaw), np.sin(yaw)
    L = _marker_local(s)
    return np.c_[x + c * L[:, 0] - sn * L[:, 1], y + sn * L[:, 0] + c * L[:, 1], np.full(4, h)]


def _rz(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


class LiveCal:
    def __init__(self, cfg, cams, still_px=1.0, still_frames=2, new_px=25.0, new_deg=20.0,
                 moved_px=8.0, max_stops=80, log=print):
        r = cfg["robot"]
        self.s = r["marker_mm"] / 1000
        self.h = r["marker_height_mm"] / 1000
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
        self._obj = np.c_[_marker_local(self.s), np.zeros(4)].astype(np.float64)

    def fix(self):
        """Use the poses already in the cameras (from `hq extrinsics`) and don't re-estimate."""
        self.fixed = True
        self.registered = [True] * self.n
        self.version += 1
        return self

    # ------------------------------------------------------------------ public
    def registered_cams(self):
        return [c for c, r in zip(self.cams, self.registered) if r]

    def pose(self, corners):
        """Robot (pos, yaw, n_views) from the registered cameras, or None."""
        cs = [(c, cr) for c, cr, r in zip(self.cams, corners, self.registered) if r and cr is not None]
        if not cs:
            return None
        return robot_pose(self.cfg, [c for c, _ in cs], [cr for _, cr in cs])

    def update(self, corners, stamps=None, now=None):
        """Feed one set of detections (one (4,2) array or None per camera). Returns True if
        it became a keyframe (and the camera poses may have changed)."""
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
        moving_ok = fresh and len(seen) >= 2 and all(speed[k] is not None for k in seen)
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
        self._add_keyframe([None if c is None else np.asarray(c, float) for c in corners], sig)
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
            return 0.0, 0.0
        return self.sigma[k]

    def status(self):
        return dict(registered=[c.name for c, r in zip(self.cams, self.registered) if r],
                    keyframes=len(self.stops), rms_px=None if self.rms is None else round(self.rms, 2),
                    moving_keyframes=sum(any(x is not None and x > 0.5 for x in st["sig"]) for st in self.stops),
                    sigma={c.name: None if sg is None else dict(pos_cm=round(100 * sg[0], 1),
                                                                angle_deg=round(float(np.degrees(sg[1])), 2))
                           for c, sg in zip(self.cams, self.sigma)},
                    views_per_cam={c.name: sum(st["obs"][k] is not None for st in self.stops)
                                   for k, c in enumerate(self.cams)})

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

    def _add_keyframe(self, obs, sig=None):
        with self.lock:
            st = dict(obs=obs, x=None, sig=sig if sig is not None else [None if o is None else 0.5 for o in obs])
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
                    self.registered[k] = False
                    self.sigma[k] = None
                    self.log(f"[livecal] {self.cams[k].name}: placement doesn't fit its sightings "
                             f"({self.chi:.1f} sigma); waiting for more spread-out views")
                    self._bundle_adjust()
            self._trusted = [r and (self.chi is not None and self.chi <= 3.0) or t
                             for r, t in zip(self.registered, getattr(self, "_trusted", [False] * self.n))]
            self.version += 1
        self.log(f"[livecal] keyframe {len(self.stops)}: " +
                 ", ".join(f"{c.name} {'ok' if r else '-'}" for c, r in zip(self.cams, self.registered)) +
                 ("" if self.rms is None else f"  rms {self.rms:.2f} px"))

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
                Rw = _rz(st["x"][2])
                p = np.array([st["x"][0], st["x"][1], self.h])
                Rcm, tcm = self._pnp_marker_to_cam(cam, st["obs"][k])
                cam.R = Rcm @ Rw.T                          # Xm = Rw^T (Xw - p)
                cam.t = tcm - cam.R @ p
                first = False
            else:
                shared = [s for s in self.stops if s["x"] is not None and s["obs"][k] is not None]
                if len(shared) < 3:
                    continue
                X = np.vstack([_corners_world(s["x"], self.s, self.h) for s in shared])
                uv = np.vstack([s["obs"][k] for s in shared])
                ok, rv, tv = cv2.solvePnP(X, uv, cam.K, None, flags=cv2.SOLVEPNP_SQPNP)
                if not ok:
                    continue
                cam.R, cam.t = cv2.Rodrigues(rv)[0], tv.ravel()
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
        uv, z = self.cams[k].project(_corners_world([rp[0][0], rp[0][1], rp[1]], self.s, self.h))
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
        self.log("[livecal] a camera moved and two can't tell which: restarting the map "
                 "from the robot's current pose")
        self.stops = []
        self.registered = [False] * self.n
        self.strikes = [0] * self.n
        self.rms = None
        self.chi = None
        self.sigma = [None] * self.n
        self._trusted = [False] * self.n
        self.epoch += 1

    def _forget(self, k):
        self.log(f"[livecal] {self.cams[k].name} has moved: re-registering it")
        self.registered[k] = False
        self.strikes[k] = 0
        self.sigma[k] = None
        for st in self.stops:
            st["obs"][k] = None
            st["sig"][k] = None
        self.stops = [self.stops[0]] + [st for st in self.stops[1:] if any(o is not None for o in st["obs"])]

    # ------------------------------------------------------------------ bundle adjustment
    def _bundle_adjust(self):
        ks = [k for k in range(self.n) if self.registered[k]]
        sts = [st for st in self.stops if st["x"] is not None]
        obs = [(i, j, st["obs"][k], st["sig"][k]) for j, st in enumerate(sts) for i, k in enumerate(ks)
               if st["obs"][k] is not None]
        if len(sts) < 2 or not obs:
            return
        nc, ns = len(ks), len(sts)
        npar = 6 * nc + 3 * (ns - 1)                         # stop 0 is the gauge: fixed at 0

        def unpack(p):
            return p[:6 * nc].reshape(nc, 6), np.vstack([sts[0]["x"], p[6 * nc:].reshape(ns - 1, 3)])

        def residuals(p):
            poses, xs = unpack(p)
            out = np.empty(8 * len(obs))
            for m, (i, j, o, sg) in enumerate(obs):
                uv, _ = cv2.projectPoints(_corners_world(xs[j], self.s, self.h), poses[i, :3], poses[i, 3:],
                                          self.cams[ks[i]].K, None)
                out[8 * m:8 * m + 8] = (uv.reshape(4, 2) - o).ravel() / sg
            return out

        A = lil_matrix((8 * len(obs), npar), dtype=int)
        for m, (i, j, _, _) in enumerate(obs):
            A[8 * m:8 * m + 8, 6 * i:6 * i + 6] = 1
            if j > 0:
                A[8 * m:8 * m + 8, 6 * nc + 3 * (j - 1):6 * nc + 3 * j] = 1
        p0 = np.concatenate([np.r_[cv2.Rodrigues(self.cams[k].R)[0].ravel(), self.cams[k].t] for k in ks] +
                            [st["x"] for st in sts[1:]])
        sol = least_squares(residuals, p0, jac_sparsity=A, loss="huber", f_scale=4.0,
                            x_scale="jac", max_nfev=60)
        poses, xs = unpack(sol.x)
        for i, k in enumerate(ks):
            self.cams[k].R = cv2.Rodrigues(poses[i, :3])[0]
            self.cams[k].t = poses[i, 3:].copy()
        for st, x in zip(sts, xs):
            st["x"] = x
        w = np.repeat([sg for _, _, _, sg in obs], 8)
        self.rms = float(np.sqrt(np.mean((sol.fun * w) ** 2)))        # px
        dof = max(len(sol.fun) - npar, 1)
        self.chi = float(np.sqrt(np.sum(sol.fun ** 2) / dof))          # in units of sigma
        self._covariance(sol, ks, nc)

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

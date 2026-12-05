"""Live camera registration: no extrinsics phase.

The cameras can be put anywhere and moved during a run. The only fixed inputs are each
camera's intrinsics (calib/<cam>.json, a one-off per lens) and the robot marker's size
and height. Camera poses are worked out continuously from the robot marker:

- Keyframes: whenever the robot stands still (its marker hasn't moved in any camera for
  ~1 s) somewhere new, every camera's view of the marker is stored.
- The world frame is the robot's pose at the first keyframe: origin under the marker,
  x along the robot's forward direction, z up. So the map starts where the robot starts.
- A camera is registered from the first keyframe that it shares with an already-placed
  robot pose (single-view PnP), then refined by bundle adjustment over all keyframes:
  camera poses (6 each) and robot poses (x, y, yaw each), marker on the plane z = h.
- A camera that moves: its view of a new keyframe disagrees with the robot pose the
  other cameras give. After two such keyframes its old observations are dropped and it
  is registered again from scratch.

Accuracy grows with keyframes: the first single-view placement is rough (cm and
degrees); after ~10 well-spread keyframes it matches the old offline calibration.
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
        self.still_count = 0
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
        seen =[k for k, c in enumerate(corners) if c is not None]
        fresh = stamps is None or all(now - stamps[k] < 1.0 for k in seen)
        still = bool(seen) and fresh and all(
            self.prev[k] is not None and np.abs(corners[k] - self.prev[k]).max() < self.still_px
            for k in seen)
        self.prev = [None if c is None else np.asarray(c, float) for c in corners]
        self.still_count = self.still_count + 1 if still else 0
        if self.still_count < self.still_frames or not self._is_new(corners):
            return False
        self._add_keyframe([None if c is None else np.asarray(c, float) for c in corners])
        return True

    def settled(self, min_keyframes=6, max_rms=1.0):
        """Registered cameras whose poses are trustworthy enough to carve with."""
        if getattr(self, "fixed", False):
            return list(self.cams)
        if self.rms is None or self.rms > max_rms:
            return []
        return [c for k, c in enumerate(self.cams) if self.registered[k] and self._views(k) >= min_keyframes]

    def status(self):
        return dict(registered=[c.name for c, r in zip(self.cams, self.registered) if r],
                    keyframes=len(self.stops), rms_px=None if self.rms is None else round(self.rms, 2),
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

    def _add_keyframe(self, obs):
        with self.lock:
            st = dict(obs=obs, x=None)
            if self.stops:
                self._check_moved(obs)                      # may restart the map (empties stops)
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
            self._bundle_adjust()
            self.version += 1
        self.log(f"[livecal] keyframe {len(self.stops)}: " +
                 ", ".join(f"{c.name} {'ok' if r else '-'}" for c, r in zip(self.cams, self.registered)) +
                 ("" if self.rms is None else f"  rms {self.rms:.2f} px"))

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

    def _check_moved(self, obs):
        """Has a camera moved? Only cameras with enough keyframes are judged: early on the
        poses are still rough and disagree for that reason alone.

        With 3+ cameras the odd one out is the one that moved. With 2, a disagreement
        can't say which one: each camera alone explains the marker equally well, because
        the robot's pose at each keyframe is unknown. Then the map restarts from the robot's
        current pose (relocalisation): the old frame can't be carried over reliably."""
        reg = [k for k in range(self.n) if self.registered[k] and obs[k] is not None
               and self._views(k) >= 5]
        if len(reg) < 2:
            return
        bad = []
        for k in reg:
            e = self._disagreement(k, obs, [j for j in reg if j != k])
            if e is not None and e > self.moved_px:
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
        self.epoch += 1

    def _forget(self, k):
        self.log(f"[livecal] {self.cams[k].name} has moved: re-registering it")
        self.registered[k] = False
        self.strikes[k] = 0
        for st in self.stops:
            st["obs"][k] = None
        self.stops = [self.stops[0]] + [st for st in self.stops[1:] if any(o is not None for o in st["obs"])]

    # ------------------------------------------------------------------ bundle adjustment
    def _bundle_adjust(self):
        ks = [k for k in range(self.n) if self.registered[k]]
        sts = [st for st in self.stops if st["x"] is not None]
        obs = [(i, j, st["obs"][k]) for j, st in enumerate(sts) for i, k in enumerate(ks)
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
            for m, (i, j, o) in enumerate(obs):
                uv, _ = cv2.projectPoints(_corners_world(xs[j], self.s, self.h), poses[i, :3], poses[i, 3:],
                                          self.cams[ks[i]].K, None)
                out[8 * m:8 * m + 8] = (uv.reshape(4, 2) - o).ravel()
            return out

        A = lil_matrix((8 * len(obs), npar), dtype=int)
        for m, (i, j, _) in enumerate(obs):
            A[8 * m:8 * m + 8, 6 * i:6 * i + 6] = 1
            if j > 0:
                A[8 * m:8 * m + 8, 6 * nc + 3 * (j - 1):6 * nc + 3 * j] = 1
        p0 = np.concatenate([np.r_[cv2.Rodrigues(self.cams[k].R)[0].ravel(), self.cams[k].t] for k in ks] +
                            [st["x"] for st in sts[1:]])
        sol = least_squares(residuals, p0, jac_sparsity=A, loss="huber", f_scale=2.0,
                            x_scale="jac", max_nfev=60)
        poses, xs = unpack(sol.x)
        for i, k in enumerate(ks):
            self.cams[k].R = cv2.Rodrigues(poses[i, :3])[0]
            self.cams[k].t = poses[i, 3:].copy()
        for st, x in zip(sts, xs):
            st["x"] = x
        self.rms = float(np.sqrt(np.mean(sol.fun ** 2)))

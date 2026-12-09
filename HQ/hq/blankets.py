"""Blankets fired from the robot, as obstacles for HQ's planner (`hq run --blankets`, `hq replay --blankets`).

Two halves, at two speeds:
- The edge map: 3D edges matched between the two fixed cameras
  (recordings/edge_checks_20261208/chain_edges.py). It takes about 50-80 s a frame, so it runs in a
  background process, at a lower priority than HQ, on the latest frames. A new one starts as soon as
  the last one finishes (no sooner than every PERIOD_S). While the robot stands still, the frames of
  up to 8 ticks are averaged (less sensor noise, as the scripts were tuned on); once it moves, the
  average restarts.
- The blankets (blanket_robot.py): fired from wherever the robot is now, on the latest edge map,
  re-fired whenever it has moved REFIRE_M or turned 20 degrees, or a new edge map arrives (about 1 s).
  Each object's solid part (what the blanket wraps, clipped by both cameras) and its fog part (hidden
  from both cameras, in front of the blanket) and each spike become planner objects:
    solid: chance real 1;   fog: chance 0.5 (even odds for space nothing has seen, the planner's rule);
    spikes in the robot's height band: thin objects, chance 1.
  Only the part between 2 cm and the robot's top + 2 cm counts (the band used throughout).
Spikes stick (once a spike from an end touching nothing, always a spike). Edge numbers change with each
new edge map, so sticky spikes are carried over by place: a new segment within 2 cm of an old sticky one
and within 20 degrees of its direction stays a spike.
"""
import os, sys, json, time, subprocess, threading
import numpy as np
import cv2

HQ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(HQ, "recordings", "edge_checks_20261208")
LIVE_REL = "recordings/_live_edges"            # the scripts read a recording-style folder, relative to HQ
PERIOD_S = 30.0
REFIRE_M, REFIRE_RAD = 0.10, np.radians(20)
STILL_M = 0.01                                  # the robot counts as still if it moved less than this
STEP = 0.02                                     # footprint sample spacing (m)
P_SOLID, P_FOG = 1.0, 0.5
FINE_CELL = 0.02        # planner grid with blankets: at 5 cm the gaps the robot really fits through
                        # closed (live, 9 Dec: even the goal read as occupied); 2-3 cm found the path


def fine_space(sp, cell=FINE_CELL):
    """The map's space (dynamic_obstacles.space, 5 cm columns) resampled onto a finer grid over the
    same area (each fine column takes the coarse column its centre falls in)."""
    lo, c0 = np.asarray(sp["lo"], float), sp["cell"]
    nx, ny = int(np.ceil(sp["nx"] * c0 / cell)), int(np.ceil(sp["ny"] * c0 / cell))
    i = np.minimum(((np.arange(nx) + .5) * cell / c0).astype(int), sp["nx"] - 1)
    j = np.minimum(((np.arange(ny) + .5) * cell / c0).astype(int), sp["ny"] - 1)
    pick = lambda a: np.asarray(a).reshape(sp["nx"], sp["ny"])[np.ix_(i, j)]
    return dict(sp, cell=cell, nx=nx, ny=ny, nz=int(round(sp["nz"] * c0 / cell)),
                unknown_h=pick(sp["unknown_h"]), unseen=pick(sp["unseen"]), src=pick(sp["src"]))


class BlanketMap:
    def __init__(self, cfg, period=PERIOD_S, once=True):
        # once: one edge map, made at the start while the robot is switched off and still, then
        # kept for the run. Remade while it drove (9 Dec), each map had the robot in its pictures
        # wherever it had stopped, and lost whatever stood right against it.
        self.cfg, self.period, self.once = cfg, period, once
        self.dir = os.path.join(HQ, *LIVE_REL.split("/"))
        os.makedirs(self.dir, exist_ok=True)
        self.json = os.path.join(self.dir, "edges.json")
        self.buf, self.still_at = [], None
        self.proc, self.started, self.job_t = None, 0.0, None
        self.first_posed = None
        self.err_last, self.small_steps = None, 0   # placement updates (see _settled)
        self.last_job_s = None
        self.ns, self.version, self.map_t, self.loading = None, 0, None, False
        self.cache = None
        self.sticky = np.zeros((0, 6))         # (midpoint, unit direction) of sticky spike segments
        self.status = "waiting for both cameras' poses and frames"
        self.lock = threading.Lock()
        body = np.array(cfg["robot"]["body_mm"]) / 1000
        # Height band that can touch the robot: from what it drives over (robot.drive_over_mm:
        # a flat sheet of paper or card, a rug's edge) to just above its top. Below it: nothing.
        self.drive_over = cfg["robot"].get("drive_over_mm", 10) / 1000
        self.band = (self.drive_over, float(body[2]) + 0.02)
        # Up to sure_h a height can't be told from one the robot drives over: a flat thing's
        # edges come out up to about 2 sd of the edges' height spread above where it really is
        # (the top of many noisy heights; the marker sheet's reached 2.5 cm with sd 1.3 cm,
        # 9 Dec, and blocked the floor round it). There a blanket's solid counts as unsure (even
        # odds, like fog); above it, solid. Set from each edge map's own spread (_load).
        self.sure_h = self.drive_over + 2 * 0.013

    # ---------- the edge map, in the background ----------
    def feed(self, cams, imgs, robot, now=None, sigma=None):
        """Every tick: keep the frames, start or collect the background edge map. sigma: per camera,
        its placement uncertainty (position m, angle rad), or None if not known."""
        now = time.time() if now is None else now
        pos = None if robot is None else np.asarray(robot["pos"][:2], float)
        if pos is None or self.still_at is None or np.linalg.norm(pos - self.still_at) > STILL_M:
            self.buf = []
            self.still_at = pos
        if not (self.once and (self.version >= 1 or self.loading)):
            self.buf = (self.buf + [[im.copy() for im in imgs]])[-8:]
        if self.proc is not None and self.proc.poll() is not None:
            ok = self.proc.returncode == 0 and os.path.exists(self.json + ".next")
            self.proc = None
            if ok:
                os.replace(self.json + ".next", self.json)
                self.last_job_s = round(now - self.started)
                self.status = f"edge map done in {now - self.started:.0f} s; loading"
                self.loading = True
                threading.Thread(target=self._load, args=(self.job_t,), daemon=True).start()
            else:
                self.status = f"edge map failed (see {LIVE_REL}/edge_map.log)"
        if self.once and (self.version >= 1 or self.loading):
            self.buf = []                        # the map is made: no more frames to keep
            return
        posed = len(cams) >= 2 and all(getattr(c, "R", None) is not None for c in cams[:2])
        if posed and self.first_posed is None:
            self.first_posed = now
        # wait for 8 still frames to average, unless the robot keeps moving (then any frame, after 2
        # periods). Counted from the last job, or for the first one from when both cameras were
        # placed: counted from 0 the first map always started at once, on one frame (9 Dec)
        since = max(self.started, self.first_posed or now)
        ready = len(self.buf) >= 8 or now - since >= 2 * self.period + 10
        if self.version == 0 and not self._settled(cams, robot, sigma, now):
            return
        if self.proc is None and not self.loading and posed and ready and now - self.started >= self.period:
            self._start(cams, robot, now)

    def _settled(self, cams, robot, sigma, now):
        """Whether the cameras' placement has stopped tightening, for the first edge map.

        Started as soon as both cameras were placed (8 still frames later), the map was built on the
        first rough placement, about 15 cm and 6 deg from one marker sighting: edges came out lifted
        off the floor, boxes half found (9 Dec, 19:35-20:07 runs: 2-10% of edges at floor height,
        against 31% at 18:40). With the robot still, the placement tightens by itself over a minute
        or two (corner pairs, the sheet: 15 cm / 5.8 deg to 4.6 cm / 1.3 deg at 05:24), but in steps:
        it updates every 20 s to 5 min, flat in between (a 30 s window without improvement read a flat
        stretch as settled). So the map waits until two updates in a row each make how far the worst
        camera may put an edge (position + distance to the robot x angle) better by under the edges'
        own spread (1.3 cm median): the next update is not expected to change the map. On the day's
        recordings that is 3 to 20 minutes after both cameras are placed, at 4-7 cm and 1-3 deg."""
        if sigma is None or any(sg is None for sg in sigma[:2]):
            self.status = "edge map waiting: camera placement not yet known"
            return False
        at = None if robot is None else np.asarray(robot["pos"][:3], float)
        err = max(float(sg[0]) + float(sg[1]) * (np.linalg.norm(np.asarray(c.centre) - at) if at is not None
                                                  else float(np.asarray(c.centre)[2]))
                  for c, sg in zip(cams[:2], sigma[:2]))
        if self.err_last is None:
            self.err_last = err
        elif abs(err - self.err_last) >= 0.001:            # an update (under 1 mm: the same placement)
            self.small_steps = self.small_steps + 1 if self.err_last - err < 0.013 else 0
            self.err_last = err
        if self.small_steps < 2:
            self.status = (f"edge map waiting for the camera placement to settle: edges may be off by "
                           f"{100 * err:.0f} cm; small placement updates in a row: {self.small_steps} of 2")
            return False
        return True

    def _start(self, cams, robot, now):
        for c in ("cam1", "cam2"):              # clear the last job's frames (files, not the folder:
            d = os.path.join(self.dir, c)       # OneDrive can hold a folder open on Windows)
            os.makedirs(d, exist_ok=True)
            for f in os.listdir(d):
                try:
                    os.remove(os.path.join(d, f))
                except OSError:
                    pass
        for i, frame in enumerate(self.buf):
            for c, im in zip(("cam1", "cam2"), frame[:2]):
                cv2.imwrite(os.path.join(self.dir, c, f"raw_{i:06d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        row = dict(t=now, cameras=[dict(name=c.name, K=c.K.tolist(), R=np.asarray(c.R).tolist(),
                                        t=np.asarray(c.t).ravel().tolist()) for c in cams[:2]])
        if robot is not None:
            row["robot"] = dict(pos=list(robot["pos"]), yaw=robot["yaw"],
                                centre=list(robot.get("centre", robot["pos"])))
        with open(os.path.join(self.dir, "scene.jsonl"), "w") as f:
            f.write(json.dumps(row) + "\n")
        env = dict(os.environ, EDGE_RUN=LIVE_REL, EDGE_TICK="0", EDGE_JSON=self.json + ".next", EDGE_NOPICS="1",
                   TMPJPG=os.path.join(self.dir, "outline.jpg"), JOIN_R="9")
        # Below normal so a remade map never slows the live loop while the robot drives. The
        # first map is different: nothing drives until it is in, so it runs at normal priority.
        # 9 Dec 17:45: at below normal it got 103 s of CPU in 11 minutes (HQ's loop, the
        # browser and other programs took the rest), against ~1 s of CPU per second at normal.
        flags = 0 if self.version == 0 else getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        self.proc = subprocess.Popen([sys.executable, os.path.join(SCRIPTS, "chain_edges.py")], cwd=HQ, env=env,
                                     stdout=open(os.path.join(self.dir, "edge_map.log"), "w"),
                                     stderr=subprocess.STDOUT, creationflags=flags)
        self.started, self.job_t = now, now
        self.status = f"edge map running on {len(self.buf)} averaged frame(s)"

    def _load(self, t):
        """Build the blanket machinery (blanket_robot.py, up to its demo drive) on the new edge map."""
        try:
            src = open(os.path.join(SCRIPTS, "blanket_robot.py")).read().split("# robot positions:")[0]
            g = {"__file__": os.path.join(SCRIPTS, "blanket_robot.py"), "__name__": "hq_blankets",
                 "print": lambda *a, **k: None}
            os.environ["EDGE_JSON"] = self.json
            sys.modules.pop("blanket_common", None)
            exec(compile(src, "blanket_robot.py", "exec"), g)
            self._carry_sticky(g)
            sd = float(np.median(g["SD"])) if len(g["SD"]) else 0.013     # the edges' height spread
            with self.lock:
                self.ns, self.map_t, self.cache = g, t, None
                self.sure_h = self.drive_over + 2 * sd
                self.version += 1
            self._keep()
            self.status = f"edge map {self.version}: {len(g['P3'])} edges, {len(set(g['OBJ']))} objects ({g.get('N_CUT_ROBOT', 0)} cut by the robot's body)"
        except Exception as e:                  # keep the last good map
            self.status = f"edge map load failed: {e!r}"
        finally:
            self.loading = False

    def _keep(self):
        """Copy the edge map just loaded (its still frames, edges, outline and log) into the run's
        recording, under edge_map/<version>: the live folder is cleared for every new map, so
        until 9 Dec each run's edge map was lost when the next run started."""
        dst = getattr(self, "keep_dir", None)
        if not dst:
            return
        try:
            import shutil
            shutil.copytree(self.dir, os.path.join(dst, str(self.version)), dirs_exist_ok=True)
        except OSError as e:
            print(f"blankets: edge map not copied into the recording: {e!r}")

    # ---------- sticky spikes, carried across edge maps by place ----------
    @staticmethod
    def _segs(g, keys):
        out = []
        for i, k in keys:
            a, b = g["P3"][i][k], g["P3"][i][k + 1]
            d = b - a
            out.append(np.r_[(a + b) / 2, d / (np.linalg.norm(d) + 1e-12)])
        return np.array(out).reshape(-1, 6)

    def _carry_sticky(self, g):
        if not len(self.sticky):
            return
        keys = [(i, k) for i, P in enumerate(g["P3"]) for k in range(len(P) - 1)]
        S = self._segs(g, keys)
        for (i, k), s in zip(keys, S):
            near = np.linalg.norm(self.sticky[:, :3] - s[:3], axis=1) < 0.02
            if near.any() and (np.abs(self.sticky[near, 3:] @ s[3:]) > np.cos(np.radians(20))).any():
                g["SPIKES_SEEN"].add((i, k))

    # ---------- blankets from where the robot is ----------
    def outside(self, g, sp):
        """Planner objects over the floor columns of the planner's grid: blocking where outside either
        camera's picture; fog (even odds) where outside the outline of floor-height edges (skirting
        bottom, door threshold, the bed's floor line). The floor plane carries on past walls and under
        the bed, whose faces have no edges, so nothing shows whether that floor is there."""
        key = (self.version, tuple(np.round(sp["lo"][:2], 3)), sp["nx"], sp["ny"], sp["cell"])
        if getattr(self, "_out_key", None) == key:
            return self._out
        nx, ny, cell, lo = sp["nx"], sp["ny"], sp["cell"], np.asarray(sp["lo"], float)
        gx, gy = np.meshgrid(lo[0] + (np.arange(nx) + .5) * cell, lo[1] + (np.arange(ny) + .5) * cell, indexing="ij")
        X = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
        ok = np.ones(len(X), bool)
        for cam in g["CAMS"]:
            uv, z = cam.project(X)
            ok &= (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < 800) & (uv[:, 1] >= 0) & (uv[:, 1] < 600)
        fl = np.concatenate([g["dense"](P, 0.02) for P in g["P3"]] or [np.zeros((0, 3))])
        fl = fl[fl[:, 2] <= 0.02][:, :2]
        room = np.ones(len(X), bool)
        if len(fl) >= 3:
            hull = cv2.convexHull(fl.astype(np.float32)).reshape(-1, 2)
            mask = np.zeros((ny, nx), np.uint8)       # cell centres inside the outline
            cv2.fillPoly(mask, [np.round(((hull - lo[:2]) / cell - 0.5) * 16).astype(np.int32)], 1, shift=4)
            room = mask.T.ravel().astype(bool)
        # Outside a camera's picture: blocked, as no camera could see the robot there to steer it.
        # Outside the outline of floor-height edges: fog. Nothing was seen there, floor or wall;
        # the outline is only where floor lines happened to be found (it stopped short of the
        # camera side of the room and boxed the robot in, 9 Dec 18:40 run), so it is no evidence
        # of a wall. Solid until 9 Dec.
        self._out = [dict(xy=xy, h=self.band[1], p=p, sigma=0.0, kind=k, o=-1, **f)
                     for xy, p, k, f in ((X[~ok, :2], 1.0, "outside", {}),
                                         (X[ok & ~room, :2], P_FOG, "outside_room", {"fog": "room outline"}))
                     if len(xy)]
        self._out_key = key
        return self._out

    def job(self):
        """Progress for the dashboard: seconds the edge map has been running (None if idle),
        how long the last one took, and the still frames gathered for the next."""
        return dict(job_s=round(time.time() - self.started) if self.proc is not None else None,
                    last_job_s=self.last_job_s, loading=bool(self.loading),
                    frames=None if self.once and self.version >= 1 else len(self.buf))

    def objects(self, robot, sp=None):
        """Planner objects (planner.object_hit) from blankets fired at the robot's pose, and a summary.
        With the planner's grid `sp`, also the floor outside the cameras' pictures / the room (outside)."""
        with self.lock:
            g, version = self.ns, self.version
        if g is None or robot is None:
            return [], dict(status=self.status, **self.job())
        out_obj = [] if sp is None else self.outside(g, sp)
        O2 = np.asarray((robot["centre"] if "centre" in robot else robot["pos"])[:2], float)
        yaw = float(robot["yaw"])
        c = self.cache
        if c is not None and c["version"] == version and np.linalg.norm(O2 - c["O2"]) < REFIRE_M \
                and abs((yaw - c["yaw"] + np.pi) % (2 * np.pi) - np.pi) < REFIRE_RAD:
            return c["objs"] + out_obj, dict(c["summary"], status=self.status, **self.job(), map_age_s=round(time.time() - self.map_t),
                                             fired_s_ago=round(time.time() - c["t"], 1))
        t0 = time.time()
        lines, objs = g["blankets"](O2, yaw)
        self.sticky = self._segs(g, sorted(g["SPIKES_SEEN"]))
        out, solid_l, fog_l = [], 0.0, 0.0
        for o in objs:
            # sigma 0: the blanket already carries what is unsure as fog, and the edges' own spread
            # (median 1.3 cm) is under one 2 cm cell. With each object's height spread as a rigid
            # shift, the planner tried every shift with the robot's footprint drawn round it: 85 000
            # drawings, 30 s a tick (live, 9 Dec); 0.8 s without.
            # solid above sure_h; solid lower down (drive_over..sure_h) as unsure as fog; fog
            for key, p, band, kind in (("s", P_SOLID, (self.sure_h, self.band[1]), "solid"),
                                       ("s", P_FOG, (self.band[0], self.sure_h), "low"),
                                       ("f", P_FOG, self.band, "fog")):
                try:
                    xy, h = self._footprint(g, o[key + "v"], o[key + "f"], band)
                except Exception as e:          # one bad mesh must not drop every blanket this tick
                    print(f"blankets: object {o['o']} {kind}: {e!r}; skipped")
                    continue
                if len(xy):
                    out.append(dict(xy=xy, h=h, p=p, sigma=0.0, kind=kind, o=o["o"], **({"fog": "blankets"} if p < 1 else {})))
            solid_l += o["solid"]; fog_l += o["fog"]
        n_spike = 0
        for l in lines:
            P = np.array(l["p"])
            if l["k"] == "spike" and P[:, 2].max() >= self.band[0] and P[:, 2].min() <= self.band[1]:
                n_spike += 1
                out.append(dict(xy=g["dense"](P, STEP / 4)[:, :2], h=float(min(P[:, 2].max(), self.band[1])),
                                p=P_SOLID if P[:, 2].max() >= self.sure_h else P_FOG, sigma=0.0, kind="spike", o=l["o"],
                                **({} if P[:, 2].max() >= self.sure_h else {"fog": "blankets"})))
        summary = dict(edge_map=version, map_age_s=round(time.time() - self.map_t, 0), objects=len(objs),
                       solid_l=round(solid_l, 1), fog_l=round(fog_l, 1), spikes=n_spike,
                       fire_ms=round(1000 * (time.time() - t0)),
                       lines=[dict(p=l["p"], k=l["k"]) for l in lines if l["k"] != "robot"],
                       # the blankets themselves, for the viewer: each object's solid and fog parts
                       meshes=[dict(k=k, v=o[k[0] + "v"], f=o[k[0] + "f"]) for o in objs for k in ("solid", "fog") if o[k[0] + "v"]])
        self.cache = dict(version=version, O2=O2, yaw=yaw, objs=out, summary=summary, t=time.time())
        return out + out_obj, dict(summary, status=self.status, **self.job(), fired_s_ago=0.0)

    def _footprint(self, g, v, f, band=None):
        """Floor points under the part of a mesh in a height band (default the robot's), and its
        top: the outline itself, a point every STEP / 4, and the STEP grid points inside it.

        The outline was drawn as STEP pixels (cv2.polylines): the pixels the line crosses, up to
        1.6 cm outside the shape (9 Dec: 20-40% of each solid's points outside it; box 1 by 1.6 cm,
        the coffee jar by 0.9 cm, a quarter of the 20 cm gap between them). Points along the
        outline at 5 mm let a body corner reach at most 2.5 mm between two of them."""
        band = self.band if band is None else band
        if not v or band[1] <= band[0]:
            return np.zeros((0, 2)), 0.0
        m3d = g["m3d"]
        slab = m3d.Manifold.cube((40, 40, band[1] - band[0])).translate((-20, -20, band[0]))
        M = m3d.Manifold(m3d.Mesh(vert_properties=np.array(v, np.float32), tri_verts=np.array(f, np.uint32))) ^ slab
        if M.is_empty():
            return np.zeros((0, 2)), 0.0
        polys = [np.array(p) for p in M.project().to_polygons() if len(p) >= 3]
        if not polys:                           # too thin in the band to have an outline
            return np.zeros((0, 2)), 0.0
        allp = np.concatenate(polys)
        lo = np.floor(allp.min(0) / STEP) * STEP - STEP
        n = np.ceil((allp.max(0) - lo) / STEP).astype(int) + 2
        mask = np.zeros((n[1], n[0]), np.uint8)
        cv2.fillPoly(mask, [np.round((p - lo) / STEP * 8).astype(np.int32) for p in polys], 1, shift=3)
        for p in polys:                         # thin parts: keep their outline too
            cv2.polylines(mask, [np.round((p - lo) / STEP * 8).astype(np.int32)], True, 1, 1, shift=3)
        ys, xs = np.nonzero(mask)
        grid = np.c_[lo[0] + xs * STEP, lo[1] + ys * STEP]
        # inside: within an odd number of the outlines (holes are outlines inside outlines)
        n_in = sum(np.array([cv2.pointPolygonTest(p.astype(np.float32).reshape(-1, 1, 2), (float(x), float(y)), False) >= 0
                             for x, y in grid], int) for p in polys) if len(grid) else np.zeros(0, int)
        edge = []
        for p in polys:
            q = np.vstack([p, p[:1]])
            for a, b in zip(q[:-1], q[1:]):
                m = max(1, int(np.ceil(np.linalg.norm(b - a) / (STEP / 4))))
                edge.append(a + (b - a) * (np.arange(m) / m)[:, None])
        top = float(min(np.asarray(M.to_mesh().vert_properties)[:, 2].max(), band[1]))
        return np.vstack([np.concatenate(edge), grid[np.asarray(n_in) % 2 == 1]]), top

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()

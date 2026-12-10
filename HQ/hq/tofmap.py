"""The time-of-flight sensor's own map: what its readings say about the floor around the
robot, kept apart from the cameras' corner map so each can be seen (and judged) on its own.

Each reading, taken where the cameras place the robot, says two things:

- HIT: something stands at the measured range, somewhere across the beam. The sensor
  reports the nearest return within its whole field of view (VL53L0X: about 25 deg across,
  config `sensor_half_angle_deg`), so every floor cell on that arc gets a hit. The arc is
  as thick as the sensor's range accuracy (about 3% of the range) plus the robot's
  position noise, and never thinner than a cell.
- MISS: nothing stood between the sensor and (just short of) that range in the beam's core
  (the narrow cone, `model_half_angle_deg`, that also clears camera points), so every cell
  it passed wholly over gets a miss. The robot's body proves its own cells empty the same way.

One reading is ONE thing somewhere on its arc, not a thing at every cell of it (8 Dec
2026: each arc cell went in as its own 2/3-likely obstacle, so one 465 mm reading made a
12-cell band that, widened by the robot's radius, blocked half a metre of open floor). So
each counted reading is kept as an object (reading_objects): its chance of being real, by
Laplace's rule after the one return the sensor reported (2/3), and where on its arc it may
be, spread evenly over the arc's cells and taken away from cells later beams passed through.
A cell a beam passed through m times keeps (h + 2) / (h + m + 2) of its share, which is
Laplace's rule for that cell relative to no misses; if little of the arc survives, the
reading's thing is less likely still there (Bayes, as for the cameras' objects in
planner.object_hit). A cell's own chance (cells_with_hits) is then that some reading's thing
is in it: 1 - product over readings of (1 - chance real x share in this cell).
No tuned prior or weights. Each distinct robot pose counts once: readings repeated from
the same pose say the same thing again, so a wall firms up with every move, not with
waiting. "The same pose" is decided by whether the robot was told to move, not by where
the cameras put it: standing still for 8 minutes while the cameras re-placed themselves,
its estimated position drifted over half a cell again and again, and one box 46 cm ahead
went in as 5 independent readings, so 1 - (1/3)^5 = 99.6% sure (8 Dec 2026). A reading is
a repeat if no drive burst was sent since an earlier reading of the same range (within
its own accuracy) from within half the body's width of here (more than that: carried by
hand). Nothing fades with time: walls don't move, and things that do are cleared by
the beams that pass through them.

2D (floor cells): the beam rises 5 deg from 17 cm up, so it sees what stands taller than
that and passes over anything lower (which the cameras must find). A cell keeps the
height the beam was at when it hit. Sparse (a dict of cells), so the mapped region may
grow or move freely.

Every change is noted by the method that made it (take_changes), for the map views.

Readings and bodies are placed where the cameras put the robot at the time, and that can be
wrong: a camera placed roughly at first can put the robot on the far side of the room (9 Dec
2026: cam2 did, a reading made a wall there, and it stayed after the robot was put right).
So each one keeps what placed it (the marker's corners in each picture, `src`), and when the
cameras are re-placed, `replace` works out every robot pose again from those corners with the
new cameras and, if any moved, rebuilds the map from the readings in their new places.
"""
import time

import numpy as np

RANGE_REL_SD = 0.03          # VL53L0X ranging accuracy: about 3% of the range (datasheet)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class ToFMap:
    def __init__(self, cfg, cell=0.02):
        t = cfg["tof"]
        self.cell = cell
        self.tan_hit = np.tan(np.radians(t.get("sensor_half_angle_deg", 12.5)))
        self.tan_free = np.tan(np.radians(t["model_half_angle_deg"]))
        self.margin = t["margin_mm"] / 1000
        self.still_r = cfg["robot"]["body_mm"][1] / 2000      # half the body's width (m)
        self.reset()

    def reset(self):
        self.log = []            # every counted reading / body, with what placed it (replace)
        self._clear()

    def _clear(self):
        self.cells = {}          # (i, j) -> [hits, misses, z_sum, sigma_max, t_last_hit, d_mm_last_hit]
        self._last_obs = None    # (x, y, heading, d) of the last reading counted
        self._last_body = None
        self._body_motion = None # (motion count, x, y) of the last body counted
        self.readings = []       # counted readings: dict(cells [(i, j)], z, t, d_mm, sigma)
        self.n_obs = 0           # readings counted (distinct poses)
        self.n_repeat = 0        # readings skipped as repeats from the same pose
        self.changes = {}        # since take_changes: method -> list of (x, y, z)
        self.counts = {}         # since take_changes: method -> count (for changes without positions)
        self.empty = set()       # cells proven empty: the robot stood or drove there, or a beam passed
                                 # through to a reading beyond (clear_objects); a later hit takes a cell back

    def take_changes(self):
        ch, n = self.changes, self.counts
        self.changes, self.counts = {}, {}
        return ch, n

    def _note(self, kind, pts):
        if len(pts):
            self.changes.setdefault(kind, []).extend(pts)

    def _same(self, last, x, y, a, reach, d=None):
        """Whether a pose repeats the last one counted: moved under half a cell, turned less
        than moves the far end (reach m away) by half a cell, and (for a reading) the same
        range within half a cell."""
        if last is None:
            return False
        h = self.cell / 2
        same = np.hypot(x - last[0], y - last[1]) < h and abs(_wrap(a - last[2])) < h / max(reach, 0.1)
        return bool(same and (d is None or abs(d - last[3]) < h))

    def _grid(self, x0, x1, y0, y1):
        c = self.cell
        i = np.arange(int(np.floor(x0 / c)), int(np.floor(x1 / c)) + 1)
        j = np.arange(int(np.floor(y0 / c)), int(np.floor(y1 / c)) + 1)
        I, J = np.meshgrid(i, j, indexing="ij")
        return I.ravel(), J.ravel(), (I.ravel() + 0.5) * c, (J.ravel() + 0.5) * c

    def _repeat(self, motion, x, y, d, band):
        """An earlier reading from this same stand (no burst sent since, within still_r)
        of the same range within band."""
        return any(r.get("motion") == motion and np.hypot(x - r["origin"][0], y - r["origin"][1]) < self.still_r
                   and abs(d - r["d_mm"] / 1000) <= band for r in reversed(self.readings))

    def observe(self, origin, direction, d, sigma=0.0, motion=None, src=None, pose=None):
        """One reading: sensor origin (world, m), unit beam direction, range d (m), robot
        position noise sigma (m), motion: drive bursts sent so far (AutoDrive.n_bursts; None
        without a drive: then repeats are judged by pose alone). src: what placed the robot
        (marker corners per camera) and pose its (xy, yaw) then, so `replace` can move it.
        Returns False if it repeats a reading already counted from this pose."""
        o = np.asarray(origin, float)
        u = np.asarray(direction, float)
        heading = float(np.arctan2(u[1], u[0]))
        pitch = float(np.arctan2(u[2], np.hypot(u[0], u[1])))
        band0 = max(RANGE_REL_SD * d + sigma, self.cell / np.sqrt(2))
        if (motion is not None and self._repeat(motion, o[0], o[1], d, band0)) or \
                self._same(self._last_obs, o[0], o[1], heading, d, d):
            self.n_repeat += 1
            return False
        self._last_obs = (o[0], o[1], heading, d)
        self.n_obs += 1
        self.log.append(("obs", dict(d=d, sigma=sigma, motion=motion), src, pose))
        now = time.time()
        r_hit = d * np.cos(pitch)                                   # horizontal range
        band = max(RANGE_REL_SD * d + sigma, self.cell / np.sqrt(2))
        r_free = r_hit - max(self.margin, band) - self.cell / 2     # wholly short of it
        reach = r_hit + band + self.cell
        I, J, X, Y = self._grid(o[0] - reach, o[0] + reach, o[1] - reach, o[1] + reach)
        dx, dy = X - o[0], Y - o[1]
        ch, sh = np.cos(heading), np.sin(heading)
        along, across = dx * ch + dy * sh, -dx * sh + dy * ch
        rr = np.hypot(dx, dy)
        hit = (along > 0) & (np.abs(rr - r_hit) <= band) & (np.abs(across) <= along * self.tan_hit + sigma)
        miss = (along > 0) & (rr <= r_free) & \
               (np.abs(across) <= along * self.tan_free - sigma - self.cell / 2)
        z = o[2] + rr * np.tan(pitch)                               # beam height there
        hits_pts, weaker, n_free = [], [], 0
        hk = np.nonzero(hit)[0]
        if len(hk):
            self.readings.append(dict(cells=[(int(I[k]), int(J[k])) for k in hk], z=z[hk].astype(float),
                                      t=now, d_mm=int(round(1000 * d)), sigma=float(sigma),
                                      origin=(float(o[0]), float(o[1])), heading=heading, motion=motion))
        for k in hk:
            self.empty.discard((int(I[k]), int(J[k])))
            c = self.cells.setdefault((I[k], J[k]), [0, 0, 0.0, 0.0, None, None])
            c[0] += 1
            c[2] += z[k]
            c[3] = max(c[3], sigma)
            c[4], c[5] = now, int(round(1000 * d))
            hits_pts.append((X[k], Y[k], z[k]))
        # proven empty for the planner (clear_objects): the first return is the nearest thing
        # anywhere in the sensor's whole field, so everything nearer in the full 25 deg cone
        # is clear, not only the 6 deg core the misses count over (that cleared a 3 cm strip
        # down a 20 cm gap, 10 Dec)
        wide = (along > 0) & (rr <= r_free) & (np.abs(across) <= along * self.tan_hit - sigma - self.cell / 2)
        self.empty.update(zip(I[wide].tolist(), J[wide].tolist()))
        for k in np.nonzero(miss)[0]:
            c = self.cells.setdefault((I[k], J[k]), [0, 0, 0.0, 0.0, None, None])
            c[1] += 1
            if c[0] > 0:
                weaker.append((X[k], Y[k], c[2] / c[0]))
            else:
                n_free += 1
        self._note("tof_hit", hits_pts)
        self._note("tof_miss", weaker)
        self.counts["tof_free"] = self.counts.get("tof_free", 0) + n_free
        return True

    def _body_cells(self, xy, yaw, size_m, sigma):
        L, W = size_m[:2]
        hl, hw = L / 2 - sigma - self.cell / 2, W / 2 - sigma - self.cell / 2
        if hl <= 0 or hw <= 0:
            return np.zeros(0, int), np.zeros(0, int)
        r = np.hypot(hl, hw)
        I, J, X, Y = self._grid(xy[0] - r, xy[0] + r, xy[1] - r, xy[1] + r)
        dx, dy = X - xy[0], Y - xy[1]
        c_, s_ = np.cos(yaw), np.sin(yaw)
        inside = (np.abs(dx * c_ + dy * s_) <= hl) & (np.abs(-dx * s_ + dy * c_) <= hw)
        return I[inside], J[inside]

    def occupied(self, xy, yaw, size_m, sigma=0.0):
        """The robot is here now, driving or not: the cells under its body are empty of
        anything else (shrunk by its position noise). Every tick; only marks cells empty."""
        I, J = self._body_cells(xy, yaw, size_m, sigma)
        self.empty.update(zip(I.tolist(), J.tolist()))

    def clear_objects(self, objs):
        """Planner objects with every point in a proven-empty cell removed (objects left with
        no points dropped). Where the robot has been, or a beam passed on to a wall beyond,
        nothing stands, whatever the cameras' map says: new evidence overrides old (10 Dec:
        the box 1 / coffee jar gap closed up as the robot reached it, with a ToF wall at its
        far end proving the passage empty)."""
        if not self.empty:
            return objs, 0
        out, n = [], 0
        for o in objs:
            xy = np.asarray(o["xy"], float).reshape(-1, 2)
            if not len(xy):
                out.append(o); continue
            ij = np.floor(xy / self.cell).astype(int)
            keep = np.array([(a, b) not in self.empty for a, b in ij.tolist()], bool)
            n += int((~keep).sum())
            if keep.all():
                out.append(o)
            elif keep.any():
                out.append(dict(o, xy=xy[keep]))
        return out, n

    def body(self, xy, yaw, size_m, sigma=0.0, motion=None, src=None):
        """The robot's body at this pose (length, width): its cells hold nothing else.
        Counted once per distinct pose, like a reading (motion: as for observe)."""
        L, W = size_m[:2]
        b = self._body_motion
        if motion is not None and b is not None and b[0] == motion and np.hypot(xy[0] - b[1], xy[1] - b[2]) < self.still_r:
            return False
        if self._same(self._last_body, xy[0], xy[1], yaw, L / 2):
            return False
        self._body_motion = (motion, float(xy[0]), float(xy[1]))
        self._last_body = (xy[0], xy[1], yaw)
        self.log.append(("body", dict(size_m=list(size_m), sigma=sigma, motion=motion), src,
                         (np.asarray(xy[:2], float), float(yaw))))
        hl, hw = L / 2 - sigma - self.cell / 2, W / 2 - sigma - self.cell / 2
        if hl <= 0 or hw <= 0:
            return False
        r = np.hypot(hl, hw)
        I, J, X, Y = self._grid(xy[0] - r, xy[0] + r, xy[1] - r, xy[1] + r)
        dx, dy = X - xy[0], Y - xy[1]
        c_, s_ = np.cos(yaw), np.sin(yaw)
        inside = (np.abs(dx * c_ + dy * s_) <= hl) & (np.abs(-dx * s_ + dy * c_) <= hw)
        weaker = []
        for k in np.nonzero(inside)[0]:
            self.empty.add((int(I[k]), int(J[k])))
            c = self.cells.setdefault((I[k], J[k]), [0, 0, 0.0, 0.0, None, None])
            c[1] += 1
            if c[0] > 0:
                weaker.append((X[k], Y[k], c[2] / c[0]))
        self._note("tof_body", weaker)
        return True

    def replace(self, place, ray, centre):
        """Put every reading and body where the cameras now put the robot. place(src) -> (xy,
        yaw) of the marker from its corners with the current cameras, or None (a camera that
        saw it is no longer placed: kept where it was); ray(xy, yaw) -> sensor origin and
        direction; centre(xy, yaw) -> the body's middle. If nothing moved by half a cell or
        turned by a degree, nothing changes. Returns how many moved."""
        new, moved = [], 0
        for kind, a, src, pose in self.log:
            q = place(src) if src is not None else None
            if q is None or pose is None:
                new.append((kind, a, src, pose)); continue
            xy, yaw = np.asarray(q[0][:2], float), float(q[1])
            if kind == "body":
                xy = np.asarray(centre(xy, yaw)[:2], float)
            if np.hypot(*(xy - pose[0])) >= self.cell / 2 or abs(_wrap(yaw - pose[1])) >= np.radians(1):
                moved += 1
            new.append((kind, a, src, (xy, yaw)))
        if not moved:
            return 0
        log, changes, counts = new, self.changes, self.counts
        self.reset()
        self.changes, self.counts = changes, counts
        for kind, a, src, (xy, yaw) in log:
            if kind == "obs":
                o, u = ray(xy, yaw)
                self.observe(o, u, a["d"], a["sigma"], a["motion"], src=src, pose=(xy, yaw))
            else:
                self.body(xy, yaw, a["size_m"], a["sigma"], a["motion"], src=src)
        self.counts["tof_replaced"] = self.counts.get("tof_replaced", 0) + moved
        return moved

    PRIOR_REAL = 2 / 3          # Laplace's rule after one return: the sensor saw something

    def reading_objects(self):
        """Each counted reading as one object: dict(xy (k, 2) its arc's cell centres, share
        (k,) where on the arc it may be (sums to 1), p chance it is real and still there,
        sigma position noise (m), z (k,) beam height, t, d_mm, cells). Shares and p follow
        the misses since (module docstring)."""
        out = []
        for r in self.readings:
            cs = [self.cells[c] for c in r["cells"]]
            keep = np.array([(c[0] + 2) / (c[0] + c[1] + 2) for c in cs])   # 1 with no misses
            mass = float(keep.mean())
            if mass <= 0:
                continue
            c0 = self.PRIOR_REAL
            p = c0 * mass / (c0 * mass + 1 - c0)
            xy = (np.array(r["cells"], float) + 0.5) * self.cell
            out.append(dict(xy=xy, share=keep / keep.sum(), p=p, sigma=r["sigma"] + self.cell / 2, z=r["z"],
                            t=r["t"], d_mm=r["d_mm"], cells=r["cells"]))
        return out

    def cells_with_hits(self):
        """Cells any reading ended in: centres (n, 3) at the beam's height there, the chance
        some reading's thing is in each (module docstring), hits, misses, position noise (m)."""
        ks = [(k, c) for k, c in self.cells.items() if c[0] > 0]
        if not ks:
            z = np.zeros(0)
            return np.zeros((0, 3)), z, z, z, z
        index = {k: n for n, (k, _) in enumerate(ks)}
        log_clear = np.zeros(len(ks))
        for o in self.reading_objects():
            for c, w in zip(o["cells"], o["share"]):
                log_clear[index[c]] += np.log1p(-min(o["p"] * w, 1 - 1e-12))
        K = np.array([k for k, _ in ks], float)
        C = np.array([c[:4] for _, c in ks], float)
        P = np.c_[(K + 0.5) * self.cell, C[:, 2] / C[:, 0]]
        return P, 1.0 - np.exp(log_clear), C[:, 0], C[:, 1], C[:, 3]

    def near(self, xy, r):
        """Readings whose arc comes within r of xy, nearest first, with the evidence for
        each: for the planner's re-plan record."""
        out = []
        for o in self.reading_objects():
            d = np.hypot(o["xy"][:, 0] - xy[0], o["xy"][:, 1] - xy[1])
            if d.min() > r:
                continue
            cs = [self.cells[c] for c in o["cells"]]
            out.append(dict(xy=np.round(o["xy"].T @ o["share"], 3).tolist(), dist_m=round(float(d.min()), 3),
                            p=round(float(o["p"]), 2), within=round(float(o["share"][d <= r].sum()), 2),
                            cells=len(o["cells"]), misses=int(sum(c[1] for c in cs)), d_mm=o["d_mm"],
                            age_s=round(time.time() - o["t"], 1)))
        out.sort(key=lambda e: e["dist_m"])
        return out[:5]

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

A cell's chance of holding something is Laplace's rule of succession,
(hits + 1) / (hits + misses + 2): even odds before any reading, 2/3 after one hit, 6/7
after five hits and no misses; it falls when later beams pass through (the thing moved).
No tuned prior or weights. Each distinct robot pose counts once: readings repeated from
the same pose say the same thing again, so a wall firms up with every move, not with
waiting. Nothing fades with time: walls don't move, and things that do are cleared by
the beams that pass through them.

2D (floor cells): the beam rises 5 deg from 17 cm up, so it sees what stands taller than
that and passes over anything lower (which the cameras must find). A cell keeps the
height the beam was at when it hit. Sparse (a dict of cells), so the mapped region may
grow or move freely.

Every change is noted by the method that made it (take_changes), for the map views.
"""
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
        self.reset()

    def reset(self):
        self.cells = {}          # (i, j) -> [hits, misses, z_sum, sigma_max]
        self._last_obs = None    # (x, y, heading, d) of the last reading counted
        self._last_body = None
        self.n_obs = 0           # readings counted (distinct poses)
        self.n_repeat = 0        # readings skipped as repeats from the same pose
        self.changes = {}        # since take_changes: method -> list of (x, y, z)
        self.counts = {}         # since take_changes: method -> count (for changes without positions)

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

    def observe(self, origin, direction, d, sigma=0.0):
        """One reading: sensor origin (world, m), unit beam direction, range d (m), robot
        position noise sigma (m). Returns False if it repeats the last pose's reading."""
        o = np.asarray(origin, float)
        u = np.asarray(direction, float)
        heading = float(np.arctan2(u[1], u[0]))
        pitch = float(np.arctan2(u[2], np.hypot(u[0], u[1])))
        if self._same(self._last_obs, o[0], o[1], heading, d, d):
            self.n_repeat += 1
            return False
        self._last_obs = (o[0], o[1], heading, d)
        self.n_obs += 1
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
        for k in np.nonzero(hit)[0]:
            c = self.cells.setdefault((I[k], J[k]), [0, 0, 0.0, 0.0])
            c[0] += 1
            c[2] += z[k]
            c[3] = max(c[3], sigma)
            hits_pts.append((X[k], Y[k], z[k]))
        for k in np.nonzero(miss)[0]:
            c = self.cells.setdefault((I[k], J[k]), [0, 0, 0.0, 0.0])
            c[1] += 1
            if c[0] > 0:
                weaker.append((X[k], Y[k], c[2] / c[0]))
            else:
                n_free += 1
        self._note("tof_hit", hits_pts)
        self._note("tof_miss", weaker)
        self.counts["tof_free"] = self.counts.get("tof_free", 0) + n_free
        return True

    def body(self, xy, yaw, size_m, sigma=0.0):
        """The robot's body at this pose (length, width): its cells hold nothing else.
        Counted once per distinct pose, like a reading."""
        L, W = size_m[:2]
        if self._same(self._last_body, xy[0], xy[1], yaw, L / 2):
            return False
        self._last_body = (xy[0], xy[1], yaw)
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
            c = self.cells.setdefault((I[k], J[k]), [0, 0, 0.0, 0.0])
            c[1] += 1
            if c[0] > 0:
                weaker.append((X[k], Y[k], c[2] / c[0]))
        self._note("tof_body", weaker)
        return True

    def cells_with_hits(self):
        """Cells any reading ended in: centres (n, 3) at the beam's height there, chance
        each holds something, hits, misses, position noise (m)."""
        ks = [(k, c) for k, c in self.cells.items() if c[0] > 0]
        if not ks:
            z = np.zeros(0)
            return np.zeros((0, 3)), z, z, z, z
        K = np.array([k for k, _ in ks], float)
        C = np.array([c for _, c in ks], float)
        P = np.c_[(K + 0.5) * self.cell, C[:, 2] / C[:, 0]]
        return P, (C[:, 0] + 1) / (C[:, 0] + C[:, 1] + 2), C[:, 0], C[:, 1], C[:, 3]

    def occupied(self, cell=None, min_p=0.5):
        """For the planner: cells more likely occupied than not, as points with that chance
        and a position uncertainty (half a cell plus the robot's noise when hit). With
        `cell`, merged into cells that size (the planner's): the likeliest one stands for each."""
        P, p, _, _, s = self.cells_with_hits()
        keep = p > min_p
        P, p, s = P[keep], p[keep], s[keep] + self.cell / 2
        if cell is None or not len(P):
            return P, p, s
        best = {}
        for q, pq, sq in zip(P, p, s):
            k = (int(q[0] // cell), int(q[1] // cell))
            if k not in best or pq > best[k][1]:
                best[k] = (q, pq, sq)
        q, pq, sq = zip(*best.values())
        return np.array(q), np.array(pq), np.array(sq)

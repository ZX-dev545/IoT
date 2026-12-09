"""Path planning on the dynamic obstacle map (dynamic_obstacles.py).

The map gives, per 5 cm floor column, whether the space above it is known free, unknown
(fog), or unseen, plus 3D obstacle points with a confidence and a position uncertainty.
The planner turns that into one number per column, the chance the robot would hit
something if its centre were there, and searches for the cheapest path (A*).

- An obstacle point blocks the columns within the robot's radius of it. Its position is
  uncertain (sigma from the camera poses), so the chance falls off with distance beyond
  that radius as a Gaussian of that sigma, scaled by the chance the point is real (the
  measured precision of accepted corners, fading as it goes unseen).
- Unknown and unseen columns: as likely to hold something as the columns the map can see
  (the fraction of those holding an obstacle point; even odds before anything is seen).
- Known free columns: 0.
- A column is blocked when map points make hitting something there more likely than not
  (> 0.5), the same majority rule the map uses for floor evidence. Unknown space is never
  blocked by itself (at the start of a run nearly everything is unknown, and the robot
  must still move): it only costs more, and the robot's time-of-flight sensor guards it.
  Otherwise moving through a column costs
  its length divided by the chance it is clear: unknown space costs more than known free
  space by exactly how likely it is to hold something, so the robot prefers paths it can
  see, and crosses fog (with its time-of-flight sensor watching) when that is cheaper.

Obstacles as objects (7 Dec 2026). An obstacle the cameras found is one rigid thing: its
footprint, its height, the chance it is real and how far its position may be off (sigma).
Its uncertainty is clipped by space proven empty: it cannot stand where it would overlap a
column proven empty below its own height (floor the cameras see, the robot's own body,
time-of-flight beams). Of its Gaussian spread of positions only the possible ones remain,
renormalised; and if little remains, the object itself is less likely real (Bayes: the
empty space it would have had to stand in counts against it). Before this, each obstacle
went in as its corner points plus dozens of footprint samples, each blurred by +-15 cm in
every direction (over the robot's own body too) and combined as if independent, so one
small post blocked a 60 cm circle and the robot's own spot read 0.81.

The robot's real shape (8 Dec 2026). The search plans where the robot's marker goes, and
the marker sits near the back port corner of a 230 x 168 mm body (body.py). Until now
anything within half the body's diagonal of the marker (0.147 m, as if the marker were in
the middle) blocked it, in every direction: patches 15 cm wider than the obstacle all
round, and too small towards the front starboard corner, 0.195 m from the marker. Now the
footprint is the rectangle, at each of the 8 headings the search moves in (Footprint):
every chance is worked out per heading, and the search's states are (column, heading).
The point planned for is the robot's turning point (between the wheels, learnt from its
own turns: AutoDrive.pivot), not the marker: turning on the spot leaves it where it is, so
a turn on a column is clear if what the body sweeps about it, through every 45 deg of
the turn, is (Footprint shapes 8..15, each the union of the rectangle at every angle
between two headings). So an obstacle inside the circumradius but outside the rectangle
blocks nothing: the robot drives straight past it, or turns away from it. The map shows
the best heading's chance: red is where the turning point cannot be whichever way the
robot faces.
"""
import heapq

import cv2
import numpy as np

from .spans import span


def relative_sigma(cams, sig, pair, P, robot_xyz, robot_w, n=256, seed=0, samples=False):
    """(len(P),) per point, per axis (m): how far its floor position may be off RELATIVE TO
    THE ROBOT, given how far the cameras' poses may be off.

    The robot and every map point are computed from the same camera poses, so most of a
    pose error moves them together; the planner only needs where obstacles are relative to
    the robot, and that part cancels. Monte Carlo: each camera's pose is jittered by its
    uncertainty (sig[k] = (centre m, angle rad), both RMS over three axes, as livecal gives
    them), the SAME jitter for a camera wherever it is used; the robot is re-placed from the
    same pixels (ray through the marker centre meets the plane z = marker height, views
    weighted by robot_w as markers.robot_pose weights them), each point re-triangulated
    from the same pixels in the camera pair, and the spread of point-minus-robot is taken.
    The pixel noise of the marker and of the corners (0.5 px each, as livecal assumes) is
    added in quadrature.
    samples=True also returns the Monte Carlo itself, for robot_clip: dict(e=(n, m, 3) each
    point's offset from where the map has it, relative to the robot, per pose sample;
    dC={camera: (n, 3) centre offsets}, dA={camera: (n,) angle offsets, rad}, prior sig)."""
    from scipy.spatial.transform import Rotation
    P = np.asarray(P, float).reshape(-1, 3)
    if not len(P):
        return np.zeros(0)
    rng = np.random.default_rng(seed)
    rw = np.asarray(robot_w, float)
    ks = sorted(set(pair) | {k for k in range(len(cams)) if rw[k] > 0})
    jit = {}
    for k in ks:
        p, a = sig[k]
        rv = rng.normal(0.0, a / np.sqrt(3), (n, 3))
        Rk = Rotation.from_rotvec(rv).as_matrix()
        jit[k] = (Rk, cams[k].centre + rng.normal(0.0, p / np.sqrt(3), (n, 3)), rv)

    def rays(k, X):                      # the pixel's ray under each jittered pose: (n, m, 3), (n, 3)
        d = X - cams[k].centre
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        Rk, Ck, _ = jit[k]
        return np.einsum("nij,mj->nmi", Rk, d), Ck

    h = float(robot_xyz[2])
    R0 = np.asarray(robot_xyz, float)[None, :]
    rob = np.zeros((n, 2))
    for k in ks:
        if rw[k] > 0:
            d, C = rays(k, R0)
            s = (h - C[:, 2]) / d[:, 0, 2]
            rob += rw[k] * (C[:, :2] + s[:, None] * d[:, 0, :2])
    rob /= rw.sum()
    (d1, C1), (d2, C2) = rays(pair[0], P), rays(pair[1], P)
    w0 = (C1 - C2)[:, None, :]
    b = (d1 * d2).sum(-1)
    dd, ee = (d1 * w0).sum(-1), (d2 * w0).sum(-1)
    den = np.maximum(1.0 - b ** 2, 1e-9)
    s, t = (b * ee - dd) / den, (ee - b * dd) / den
    X = 0.5 * (C1[:, None, :] + s[..., None] * d1 + C2[:, None, :] + t[..., None] * d2)
    e = (X[..., :2] - rob[:, None, :]) - (P[None, :, :2] - R0[:, :2])
    mc = np.sqrt((e ** 2).sum(-1).mean(0) / 2)
    f = min(cams[k].K[0, 0] for k in ks)
    pix_r = max(0.5 * np.linalg.norm(R0[0] - cams[k].centre) / cams[k].K[0, 0] for k in ks if rw[k] > 0)
    pix_p = 0.5 * np.linalg.norm(P - cams[pair[0]].centre, axis=1) / f
    out = np.sqrt(mc ** 2 + pix_r ** 2 + pix_p ** 2)
    if not samples:
        return out
    e3 = np.concatenate([e, (X[..., 2] - P[None, :, 2])[..., None]], -1)
    return out, dict(e=e3, dC={k: jit[k][1] - cams[k].centre for k in ks},
                     dA={k: np.linalg.norm(jit[k][2], axis=1) for k in ks}, sig={k: sig[k] for k in ks})


def robot_clip(P, prob, mc, shapes):
    """The robot's own proof of empty space (its body where it stood, its time-of-flight
    beam up to each reading: shapes = [("box" | "cone", params)] as DynamicObstacles keeps
    them) cutting through each map corner's uncertainty, and what that says about the
    camera poses. Uses relative_sigma's Monte Carlo (mc), whose samples are camera-pose
    hypotheses: in each, every corner sits at its map position plus that sample's offset
    relative to the robot (the shapes were measured from the robot, so they move with it).

    In a sample where a corner falls in proven-empty space, either the corner isn't real or
    the sample's poses are wrong. Joint posterior over (sample s, corner q real):
        w_s  ~ prod_q (1 - p_q cut_sq)                 camera-pose hypotheses
        p_q' = sum_s w_s p_q (1 - cut_sq) / (1 - p_q cut_sq)
    and, given a corner is real, where it is: the samples weighted by w_s (1 - cut_sq),
    which is the uncertainty sphere with the cut part taken out.
    Returns dict(p=p', cut=prior mass cut per corner, shift=(m, 3) mean offset, sigma=(m,)
    per-axis spread after the cut, cams={k: (pos m, angle rad) after}, ess=effective number
    of pose samples left out of n)."""
    from .dynamic_obstacles import in_box, in_cone
    P = np.asarray(P, float).reshape(-1, 3)
    e = mc["e"]
    n, m = e.shape[:2]
    prob = np.asarray(prob, float)
    cut = np.zeros((n, m), bool)
    if m and shapes:
        Q = (P[None] + e).reshape(-1, 3)
        for kind, p in shapes:
            cut |= (in_box(Q, *p) if kind == "box" else in_cone(Q, *p[:4])).reshape(n, m)
    lw = np.log(np.clip(1.0 - prob[None, :] * cut, 1e-12, 1.0)).sum(1) if m else np.zeros(n)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    keep = 1.0 - prob[None, :] * cut                    # (n, m)
    p_new = (w[:, None] * prob[None, :] * (1 - cut) / np.maximum(keep, 1e-12)).sum(0) if m else prob
    wq = w[:, None] * (1 - cut)                         # given the corner is real
    wq_sum = wq.sum(0)
    wq = wq / np.where(wq_sum > 0, wq_sum, 1.0)
    shift = np.einsum("nm,nmi->mi", wq, e) if m else np.zeros((0, 3))
    spread = np.sqrt(np.einsum("nm,nmi->m", wq, (e - shift[None]) ** 2) / 3) if m else np.zeros(0)
    # before and after from the same samples (uniform vs weighted), so the difference is the
    # evidence alone, not 256 samples' scatter about the nominal sigma
    spread_cam = lambda ww: {k: (float(np.sqrt((ww * (dc ** 2).sum(1)).sum())), float(np.sqrt((ww * mc["dA"][k] ** 2).sum())))
                             for k, dc in mc["dC"].items()}
    cams_after, cams_before = spread_cam(w), spread_cam(np.full(n, 1.0 / n))
    spread0 = np.sqrt(((e - e.mean(0, keepdims=True)) ** 2).sum(-1).mean(0) / 3) if m else np.zeros(0)
    return dict(p=p_new, cut=cut.mean(0), shift=shift, sigma=spread, sigma0=spread0, cams=cams_after, cams0=cams_before,
                ess=float(1.0 / (w ** 2).sum()), n=n)


def free_low(sp, extra=None):
    """(nx, ny): per floor column, the lowest height proven empty there (m); inf where nothing
    is. From the map's space (the unknown stack standing on the floor ends where the first
    proven-empty cell begins) and `extra` (e.g. the ToF map's longer memory)."""
    nx, ny, cell = sp["nx"], sp["ny"], sp["cell"]
    uh = np.asarray(sp["unknown_h"], float).reshape(nx, ny)
    top = sp.get("nz", int(round(uh.max() / cell))) * cell
    fl = np.where(uh < top - 1e-6, uh, np.inf)
    fl[np.asarray(sp["unseen"], bool).reshape(nx, ny)] = np.inf
    return fl if extra is None else np.minimum(fl, extra)


NB = 8                                   # headings: the 8 directions the search steps in
STEPS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]    # step b: b x 45 deg


def heading_bin(a):
    """The 45 deg heading bin (0 = +x, 2 = +y) nearest angle a (rad)."""
    return int(np.round(a / (np.pi / 4))) % NB


def turn_bins(b0, b1):
    """The bins a turn on the spot from bin b0 to b1 passes through (both ends included),
    the shorter way round; both ways for a half turn."""
    d = (b1 - b0) % NB
    if d == 0:
        return [[b0]]
    cw, ccw = [(b0 - k) % NB for k in range(NB - d + 1)], [(b0 + k) % NB for k in range(d + 1)]
    return [ccw] if d < NB / 2 else [cw] if d > NB / 2 else [ccw, cw]


class Footprint:
    """The robot's floor rectangle relative to the point the search plans for (the turning
    point between the wheels, ref: robot-frame offset from the marker, AutoDrive.pivot):
    how far it reaches ahead, behind, to port and to starboard of that point (m).

    Shapes k = 0..7: the rectangle facing heading bin k. Shapes k = 8..15: what it sweeps
    turning on the spot from bin k-8 to bin k-7 (45 deg anticlockwise, or back): the union of
    the rectangle at every angle between. The turning point stays put while the robot turns,
    so a turn on a column is clear if the sweeps between its two headings are."""
    nb = NB
    ns = 2 * NB
    SUB = 4                     # rectangles per 45 deg in a sweep: corners arc <= 1 mm past them

    def __init__(self, front, back, left, right, ref=(0.0, 0.0)):
        self.front, self.back, self.left, self.right = map(float, (front, back, left, right))
        self.ref = tuple(float(v) for v in ref)
        self.r_max = float(max(np.hypot(a, b) for a in (front, back) for b in (left, right)))
        self._k = {}

    @classmethod
    def from_cfg(cls, cfg, ref=None):
        """ref: the turning point's robot-frame offset from the marker (m); None: the body
        centre."""
        from .body import geometry
        g = geometry(cfg)
        cx, cy = g["off"] if ref is None else ref
        return cls(g["front"] - cx, g["back"] + cx, g["left"] - cy, g["right"] + cy, ref=(cx, cy))

    def _rect(self, dx, dy, t):
        c, s = np.cos(t), np.sin(t)
        u, v = c * dx + s * dy, -s * dx + c * dy
        ex = np.maximum(np.maximum(-self.back - u, u - self.front), 0.0)
        ey = np.maximum(np.maximum(-self.right - v, v - self.left), 0.0)
        return np.hypot(ex, ey)

    def dists(self, dx, dy):
        """For points at (dx, dy) from the reference point (world axes): how far each lies
        outside each shape (0 inside), a list of ns arrays."""
        n = NB * self.SUB
        D = [self._rect(dx, dy, 2 * np.pi * a / n) for a in range(n)]
        out = [D[b * self.SUB] for b in range(NB)]
        for b in range(NB):
            m = D[b * self.SUB]
            for a in range(1, self.SUB + 1):
                m = np.minimum(m, D[(b * self.SUB + a) % n])
            out.append(m)
        return out

    def dist(self, dx, dy, k):
        if k < NB:
            return self._rect(dx, dy, k * np.pi / 4)
        return self.dists(dx, dy)[k]

    def kernel(self, cell, k):
        """uint8 (2r+1, 2r+1): the offsets (rows x, columns y, centre = the reference
        point's column) of the columns shape k reaches into at all: within half a cell's
        diagonal of the shape. An obstacle is filed under its column but may be anywhere in
        it; counting only columns whose centre the shape covers let the body run up to 1.5 cm
        into a box (9 Dec 17:44 run: routes clipping blanket solids by under 1.5 cm)."""
        key = (cell, k)
        if key not in self._k:
            r = int(np.ceil((self.r_max + cell) / cell))
            d = np.arange(-r, r + 1) * cell
            DX, DY = np.meshgrid(d, d, indexing="ij")
            self._k[key] = (self.dist(DX, DY, k) <= cell / np.sqrt(2) + 1e-9).astype(np.uint8)
        return self._k[key]


def sweep_shape(x, y):
    """The Footprint shape swept turning from bin x to the next bin y (either way round)."""
    return NB + (x if y == (x + 1) % NB else y)


class Disc:
    """The older footprint: a circle of radius r about the marker, the same at any heading."""
    nb = ns = 1
    ref = (0.0, 0.0)

    def __init__(self, r):
        self.r = self.r_max = float(r)

    def dists(self, dx, dy):
        return [np.maximum(np.hypot(dx, dy) - self.r, 0.0)]

    def dist(self, dx, dy, k):
        return self.dists(dx, dy)[0]

    def kernel(self, cell, k):
        return _disk(self.r, cell)


def _disk(r, cell):
    k = int(np.ceil(r / cell))
    d = np.arange(-k, k + 1)
    return ((d[:, None] ** 2 + d[None, :] ** 2) * cell ** 2 <= r ** 2 + 1e-12).astype(np.uint8)


def object_hit(sp, obj, foot, fl):
    """For one obstacle (dict: xy (n, 2) footprint samples, h height m, p chance it is real,
    sigma position uncertainty m): ((ns, nx, ny) chance the robot, its reference point on
    each column, in each Footprint shape (facing each heading, or sweeping each 45 deg turn;
    foot may be a radius for the older Disc), touches it,
    its chance of being real after the empty space is counted against it).

    Its possible positions: shifted rigidly by delta ~ N(0, sigma^2), and at each position
    clipped to the columns not proven empty below the object's height (fl, half a cell of
    slack). The footprint is the visual hull's, which is never smaller than the object (two
    views bloat it), so where part of it lands on proven-empty floor the object can still
    be in the rest; a position is ruled out only when all of it does. The surviving
    positions are renormalised. Touching: the robot's footprint over what is left of the
    obstacle's. Positions that keep all of it are summed as one convolution of the dilated
    footprint with their weights (a shifted copy each, before)."""
    if not hasattr(foot, "kernel"):
        foot = Disc(foot)
    nx, ny, cell = sp["nx"], sp["ny"], sp["cell"]
    lo = np.asarray(sp["lo"], float)
    ij = np.unique(np.floor((np.asarray(obj["xy"], float).reshape(-1, 2) - lo[:2]) / cell).astype(int), axis=0)
    ij = ij[(ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny)]
    if not len(ij):
        return np.zeros((foot.ns, nx, ny)), 0.0
    sg, c = float(obj.get("sigma", 0.0)), float(obj["p"])
    k = int(np.ceil(3 * sg / cell)) if sg > cell / 2 else 0
    # At most 41 x 41 trial shifts, spaced wider for a wide sigma: one per cell over +-3 sigma
    # was 14239 x 14239 (1.5 GB) when an unsure camera put an object's sigma at metres
    # (7 Dec 2026). Equal spacing keeps the weights' ratios, so nothing else changes.
    s = max(1, int(np.ceil(k / 20)))
    d = s * np.arange(-(k // s), k // s + 1)
    DI, DJ = np.meshgrid(d, d, indexing="ij")
    N = np.exp(-0.5 * (DI ** 2 + DJ ** 2) * cell ** 2 / sg ** 2) if k else np.ones((1, 1))
    blocked = fl < float(obj["h"]) - cell / 2
    I, J = ij[:, 0][None, None, :] + DI[..., None], ij[:, 1][None, None, :] + DJ[..., None]
    ok = (I >= 0) & (I < nx) & (J >= 0) & (J < ny)
    on_free = np.zeros(I.shape, bool)
    on_free[ok] = blocked[I[ok], J[ok]]
    keep = ok & ~on_free                      # columns the object may fill at each position
    w = N * (~on_free).any(-1)                # ruled out only if every column is proven empty
    if w.sum() <= 0:
        return np.zeros((foot.ns, nx, ny)), 0.0
    mass = w.sum() / N.sum()
    c2 = c * mass / (c * mass + 1.0 - c) if c < 1 else 1.0
    ks = [foot.kernel(cell, b) for b in range(foot.ns)]
    acc = np.zeros((foot.ns, nx, ny), np.float32)
    full = (w > 0) & keep.all(-1)
    part = (w > 0) & ~full & keep.any(-1)
    if full.any():
        # sum over shifts d of w(d) * dilated footprint moved by d = a convolution
        kk = int(np.abs(d).max())
        Wk = np.zeros((2 * kk + 1, 2 * kk + 1), np.float32)
        Wk[DI[full] + kk, DJ[full] + kk] = w[full]
        Wk = np.ascontiguousarray(Wk[::-1, ::-1])           # filter2D correlates
        F = np.zeros((nx, ny), np.float32)
        F[ij[:, 0], ij[:, 1]] = 1.0
        for b, K in enumerate(ks):
            whole = cv2.dilate(F, K, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            acc[b] += cv2.filter2D(whole, -1, Wk, borderType=cv2.BORDER_CONSTANT)
    for a, b_ in zip(*np.nonzero(part)):
        F = np.zeros((nx, ny), np.float32)
        F[I[a, b_][keep[a, b_]], J[a, b_][keep[a, b_]]] = 1.0
        for b, K in enumerate(ks):
            acc[b] += w[a, b_] * cv2.dilate(F, K, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    Hm = acc / w.sum()
    return c2 * np.clip(Hm, 0.0, 1.0), c2


def hit_chance(sp, P, prob, psig, r_robot, objects=(), fl=None, readings=(), foot=None):
    """(ns, nx, ny) chance the robot, its reference point (Footprint.ref) on each column and
    in each Footprint shape (0..7 facing each heading, 8..15 turning on the spot through each
    45 deg; foot None = the older circle of radius r_robot, ns = 1), would touch
    something; the same from the map's obstacles alone; and the chance assumed for
    unknown space. P, prob, psig:
    single points (the ToF map's cells: measured from the robot, so placed within a cell or
    so of it), each blurred by its own psig; objects: the cameras' obstacles (object_hit),
    their uncertainty clipped by space proven empty (fl, free_low); readings: the ToF
    sensor's readings, each one thing somewhere on its arc (tofmap.reading_objects): the
    chance the robot centred on a column touches it is its chance of being real times the
    share of its arc within the robot's radius of the column (blurred by its position noise).
    Sources are taken as independent: the chance of touching nothing is the product of each
    one's."""
    foot = Disc(r_robot) if foot is None else foot
    nb = foot.ns                                       # shapes: headings, then turn sweeps
    nx, ny, cell = sp["nx"], sp["ny"], sp["cell"]
    lo = np.asarray(sp["lo"], float)
    unknown = (np.asarray(sp["unknown_h"]).reshape(nx, ny) > 0) | np.asarray(sp["unseen"]).reshape(nx, ny)
    # Unknown space: as likely to hold something as the space the cameras CAN see. Of the
    # columns they know free or hold an obstacle of theirs in, the fraction holding one
    # (Laplace's rule, so it is even odds before anything is seen, and shifts as the map
    # fills in). The cameras' survey only: the time-of-flight sensor reports where things
    # ARE (it is aimed by the drive and returns the nearest hit), so its hits are a biased
    # sample of the floor. Counted in, they took unknown space from 18% to 80% likely
    # occupied in one drive while the cameras mapped 0-2 points (8 Dec 2026), and every
    # route through fog cost 5x.
    n_free = int((~unknown).sum())
    occ = set()
    for o in objects:
        for px, py in np.asarray(o["xy"], float).reshape(-1, 2):
            i, j = int((px - lo[0]) // cell), int((py - lo[1]) // cell)
            if 0 <= i < nx and 0 <= j < ny:
                occ.add((i, j))
    prior = (len(occ) + 1) / (len(occ) + n_free + 2)
    if sp.get("unknown_prior") is not None:
        # set by the caller when another model already carries what nothing has seen (blankets.py:
        # fog objects at even odds, floor outside the cameras' pictures as a blocking object)
        prior = float(sp["unknown_prior"])
    fog_clear = np.where(unknown, 1.0 - prior, 1.0)
    clear_tof = np.ones((nb, nx, ny))                  # chance of missing every ToF reading's thing
    # A reading's arc never moves once taken, so what it covers for each column and shape
    # (before its chance of being real, which misses change) is kept with the footprint
    # (rebuilt whenever the turning point moves). Recomputed every tick it cost 250 ms a
    # reading: 10 s a tick by 40 readings (8 Dec 2026).
    cache = foot.__dict__.setdefault("_tof_cache", {}) if hasattr(foot, "__dict__") else {}
    if len(cache) > 4000:
        cache.clear()
    grid_key = (round(float(lo[0]), 6), round(float(lo[1]), 6), float(cell), nx, ny)
    with span("ToF readings (one thing on each arc)", n=len(readings)):
        for r in readings:
            s = max(float(r["sigma"]), cell / 2)
            xy, w = np.asarray(r["xy"], float), np.asarray(r["share"], float)
            key = (grid_key, xy.round(5).tobytes(), w.round(4).tobytes(), round(s, 5))
            hit = cache.get(key)
            if hit is None:
                reach = foot.r_max + 3 * s
                i0 = max(0, int((xy[:, 0].min() - reach - lo[0]) // cell))
                i1 = min(nx, int((xy[:, 0].max() + reach - lo[0]) // cell) + 1)
                j0 = max(0, int((xy[:, 1].min() - reach - lo[1]) // cell))
                j1 = min(ny, int((xy[:, 1].max() + reach - lo[1]) // cell) + 1)
                if i0 >= i1 or j0 >= j1:
                    cache[key] = hit = (None, 0, 0, 0, 0)
                else:
                    xs = lo[0] + (np.arange(i0, i1) + 0.5) * cell
                    ys = lo[1] + (np.arange(j0, j1) + 0.5) * cell
                    DX = xy[None, None, :, 0] - xs[:, None, None]       # the arc, from each marker column
                    DY = xy[None, None, :, 1] - ys[None, :, None]
                    G = np.stack([np.exp(-0.5 * (d / s) ** 2) @ w for d in foot.dists(DX, DY)])
                    cache[key] = hit = (G, i0, i1, j0, j1)
            G, i0, i1, j0, j1 = hit
            if G is not None:
                clear_tof[:, i0:i1, j0:j1] *= 1.0 - float(r["p"]) * G
    with span("ToF wall cells (older: each its own point)", n=len(P)):
        if len(P):
            xs = lo[0] + (np.arange(nx) + 0.5) * cell
            ys = lo[1] + (np.arange(ny) + 0.5) * cell
            X, Y = np.meshgrid(xs, ys, indexing="ij")
            for (px, py, _), c, s in zip(P, prob, psig):
                s = max(float(s), cell / 2)
                for b, d in enumerate(foot.dists(px - X, py - Y)):
                    clear_tof[b] *= 1.0 - c * np.exp(-0.5 * (d / s) ** 2)
    clear_obj = np.ones((nb, nx, ny))                  # ... and every camera object
    with span("camera objects (object_hit)", n=len(objects)):
        if len(objects):
            if fl is None:
                fl = free_low(sp)
            # Fog (an object with "fog": the method that predicts it, at even odds: nothing has
            # seen whether that space is empty) is not independent evidence: two methods both
            # saying "unseen" about the same floor say it once. Each method's fog at a column is
            # its largest there; the methods that predict fog at a column are averaged. Multiplied
            # as independent, two 50% fogs made 75% and blocked (30% of the room floor, 9 Dec).
            fog_by = {}
            for o in objects:
                Hm, o["p_clipped"] = object_hit(sp, o, foot, fl)
                o["hit"] = Hm                            # for the re-plan record (PlanLog)
                m = o.get("fog")
                if m:
                    fog_by[m] = Hm if m not in fog_by else np.maximum(fog_by[m], Hm)
                else:
                    clear_obj *= 1.0 - Hm
            if fog_by:
                F = np.stack(list(fog_by.values()))
                n = (F > 0).sum(0)
                clear_obj *= 1.0 - F.sum(0) / np.maximum(n, 1)
    clear = clear_tof * clear_obj
    # each source's own chance, so a re-plan can say which one changed (PlanLog)
    parts = dict(tof=1.0 - clear_tof, objects=1.0 - clear_obj,
                 fog=np.broadcast_to(1.0 - fog_clear, (nb, nx, ny)))
    return 1.0 - clear * fog_clear[None], 1.0 - clear, prior, parts


def _cell(sp, xy):
    i = int(np.floor((xy[0] - sp["lo"][0]) / sp["cell"]))
    j = int(np.floor((xy[1] - sp["lo"][1]) / sp["cell"]))
    return i, j


def turn_cost(yaw, heading, turn_m, free_rad=0.0):
    """What turning on the spot from yaw to heading costs, in metres of clear floor: the
    angle beyond what steering absorbs while driving (free_rad, AutoDrive's turn_deg),
    times turn_m, the floor one forward burst covers per radian one turning burst turns
    (AutoDrive.turn_m_per_rad: both are one stop-and-go cycle). 0 without a yaw."""
    if yaw is None or turn_m <= 0:
        return 0.0
    a = abs((heading - yaw + np.pi) % (2 * np.pi) - np.pi)
    return turn_m * max(0.0, a - free_rad)


def plan(sp, P, prob, psig, start, goal, r_robot, objects=(), fl=None, pre=None, yaw=None, turn_m=0.0,
         free_rad=0.0, readings=(), look_m=0.12, foot=None):
    """Cheapest path from start to goal (world xy of the Footprint's reference point: the
    robot's turning point). Returns dict(path=[[x, y], ...] or None, status=str, p=hit
    chance grid (ns, nx, ny), cost, turn_deg). objects, fl,
    foot: see hit_chance; pre: hit_chance's result for these same inputs, if already worked
    out. yaw, turn_m, free_rad: the robot's heading and what turning costs (turn_cost),
    charged on the heading at which the path first gets look_m from the start: AutoDrive
    turns to face the path point that far ahead (its lookahead), so that is the turn the
    robot will make. (Charged on the first 5 cm step instead, the search stepped once
    straight ahead and turned after, for free.) Of two near-equal ways the one the robot
    already faces wins, and a new speck on the map must outweigh the turn before the robot
    swings round.

    With a Footprint a state is (column, heading of the step that reached it): a step costs
    and is blocked by the chance at its own heading, and changing heading on a column means
    turning on the spot there, about the turning point, so what the body sweeps through
    every 45 deg of the turn must be clear (Footprint shapes 8..15; the cost there is the
    dearest of them). Within the circumradius but outside the rectangle and what it sweeps
    is no obstacle: driving straight past a box beside it, or turning away from one."""
    nx, ny, cell = sp["nx"], sp["ny"], sp["cell"]
    p, p_pts, prior = (pre if pre is not None else
                       hit_chance(sp, P, prob, psig, r_robot, objects, fl, readings, foot=foot))[:3]
    nb = NB if p.shape[0] == 2 * NB else 1           # headings; the rest are turn sweeps
    s, g = _cell(sp, start), _cell(sp, goal)
    inside = lambda c: 0 <= c[0] < nx and 0 <= c[1] < ny
    if not inside(g):
        return dict(path=None, status="goal is outside the mapped area", p=p, prior=prior)
    if not inside(s):
        return dict(path=None, status="robot is outside the mapped area", p=p, prior=prior)
    unknown = (np.asarray(sp["unknown_h"]).reshape(nx, ny) > 0) | np.asarray(sp["unseen"]).reshape(nx, ny)
    # Blocked only on evidence: a map point more likely real than not within reach. Unknown
    # space is never blocked by itself, only dearer; the time-of-flight guard covers it.
    blocked = p_pts > 0.5
    if blocked[:, s[0], s[1]].any():
        # The robot is where the map says it can't be (a point within its footprint: the
        # map blurred an obstacle onto it, or it came up against one). It is there, so that
        # is wrong by at least the robot's size; let it leave through the blocked patch it
        # stands in, at a high cost, rather than freeze. Only within the robot's own reach
        # (r_robot) of where it stands: being there proves the map wrong by that much and no
        # more. The whole connected patch was let through before, and on 9 Dec (17:44 run)
        # that patch ran on into box 1's blanket; the path went through box 1 (cost 427,000
        # against ~1.3 for a clear one) and the robot drove into the box.
        from scipy.ndimage import label
        blocked = blocked.copy()
        ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        near = np.hypot(ii - s[0], jj - s[1]) * cell <= r_robot
        for b in range(p.shape[0]):
            if blocked[b][s]:
                lab, _ = label(blocked[b] & near, structure=np.ones((3, 3)))
                blocked[b] &= lab != lab[s]
    if blocked[:nb, g[0], g[1]].all():
        return dict(path=None, status="goal is (probably) occupied", p=p, prior=prior)
    # length (m) / chance it is clear; turns in metres too (turn_cost). Before 8 Dec 2026
    # the search counted in cells and the turn in metres, so turning was 20x too cheap.
    costL = (cell / np.maximum(1.0 - p, 1e-6)).tolist()      # nested lists: fast to index
    blkL = blocked.tolist()
    h = lambda c: cell * np.hypot(c[0] - g[0], c[1] - g[1])   # admissible: >= 1 per metre
    bi = (lambda b: b) if nb == NB else (lambda b: 0)
    # turning from heading b0 to b1: the sweeps of each 45 deg it passes through, each way round
    turns = {(b0, b1): [[sweep_shape(x, y) for x, y in zip(r, r[1:])] for r in turn_bins(b0, b1)]
             for b0 in range(NB) for b1 in range(NB)} if nb == NB else {}
    # the start in cell units, exactly (not its cell's centre), and the lookahead in cells
    s0 = ((start[0] - sp["lo"][0]) / cell - 0.5, (start[1] - sp["lo"][1]) / cell - 0.5)
    look_c = look_m / cell
    S = (s[0], s[1], -1)                                     # -1: no step taken yet
    best, came = {S: 0.0}, {}
    heap = [(h(s), 0.0, S)]
    end = None
    while heap:
        _, gc, st = heapq.heappop(heap)
        ci, cj, cb = st
        if (ci, cj) == g:
            end = st
            break
        if gc > best.get(st, np.inf):
            continue
        for db, (di, dj) in enumerate(STEPS):
            ni, nj = ci + di, cj + dj
            if not (0 <= ni < nx and 0 <= nj < ny):
                continue
            ab = bi(db)
            Bb = blkL[ab]
            if Bb[ni][nj]:
                continue
            if di and dj and (Bb[ci + di][cj] or Bb[ci][cj + dj]):
                continue                                  # don't cut a blocked corner
            if cb < 0 or cb == db or nb == 1:
                here = costL[ab][ci][cj]
            else:                                         # turning on this column first
                here = np.inf
                for r in turns[(cb, db)]:
                    if not any(blkL[x][ci][cj] for x in r):
                        here = min(here, max(costL[x][ci][cj] for x in r))
                if here == np.inf:
                    continue
            nc = gc + (1.4142135623730951 if di and dj else 1.0) * 0.5 * (here + costL[ab][ni][nj])
            if yaw is not None and turn_m > 0 and                     np.hypot(ci - s0[0], cj - s0[1]) < look_c <= np.hypot(ni - s0[0], nj - s0[1]):
                # leaving the lookahead circle: the robot turns to face this way first
                nc += turn_cost(yaw, np.arctan2(nj - s0[1], ni - s0[0]), turn_m, free_rad)
            ns = (ni, nj, db)
            if nc < best.get(ns, np.inf):
                best[ns] = nc
                came[ns] = st
                heapq.heappush(heap, (nc + h((ni, nj)), nc, ns))
    if end is None:
        return dict(path=None, status="no way through: every route is blocked", p=p, prior=prior)
    states = [end]
    while states[-1] != S:
        states.append(came[states[-1]])
    states.reverse()
    cells = [(a, b) for a, b, _ in states]
    lo = sp["lo"]
    path = [[lo[0] + (i + 0.5) * cell, lo[1] + (j + 0.5) * cell] for i, j in cells]
    path[0], path[-1] = list(start[:2]), list(goal[:2])
    unk = float(np.mean([bool(unknown[c]) for c in cells]))
    length = float(sum(np.hypot(*np.subtract(b, a)) for a, b in zip(path, path[1:])))
    Pc = np.asarray(path, float)
    far = np.linalg.norm(Pc - Pc[0], axis=1) >= look_m
    q = Pc[int(np.argmax(far))] if far.any() else Pc[-1]
    turn = abs((np.arctan2(q[1] - Pc[0][1], q[0] - Pc[0][0]) - yaw + np.pi) % (2 * np.pi) - np.pi)         if yaw is not None and len(cells) > 1 else 0.0
    return dict(path=path, p=p, length=length, prior=prior, cost=float(best[end]), turn_deg=float(np.degrees(turn)),
                expanded=len(best),
                status=f"path {length:.2f} m, {100 * unk:.0f}% through unknown space "
                       f"(taken as {100 * prior:.0f}% likely occupied)")


def path_cost(sp, p, path, yaw=None, turn_m=0.0, free_rad=0.0, p_pts=None, look_m=0.12, reach=np.inf):
    """A path's cost on a hit-chance grid (nb, nx, ny), the way plan() counts it: each
    piece's length over the chance it is clear at the piece's heading (sampled every half
    cell), plus the turn at the start. Where the path bends, the robot turns on the spot:
    what the body sweeps through each 45 deg of the turn is sampled there too (no length:
    it counts for blocked_at, not the cost). Returns dict(cost, length, turn_deg, max_p, blocked_at (xy
    where p_pts > 0.5, or None), xy (m, 2) samples, ij their cells, b their heading bins,
    ds their lengths)."""
    nx, ny, cell = sp["nx"], sp["ny"], sp["cell"]
    lo = np.asarray(sp["lo"], float)
    p = p if p.ndim == 3 else p[None]
    nb = NB if p.shape[0] == 2 * NB else 1
    P = np.asarray(path, float)[:, :2]
    xy, ds, bb = [], [], []
    prev = None
    for a, b in zip(P, P[1:]):
        L = float(np.hypot(*(b - a)))
        if L < 1e-9:
            continue
        hb = heading_bin(np.arctan2(b[1] - a[1], b[0] - a[0])) if nb == NB else 0
        if prev is not None and hb != prev:
            r = turn_bins(prev, hb)[0]
            for x, y in zip(r, r[1:]):                  # what the turn on the spot sweeps
                xy.append(a.copy())
                ds.append(0.0)
                bb.append(sweep_shape(x, y))
        prev = hb
        n = max(1, int(np.ceil(L / (cell / 2))))
        for k in range(n):
            xy.append(a + (b - a) * (k + 0.5) / n)
            ds.append(L / n)
            bb.append(hb)
    xy, ds, bb = np.array(xy).reshape(-1, 2), np.array(ds), np.array(bb, int)
    ij = np.floor((xy - lo[:2]) / cell).astype(int)
    ij[:, 0] = np.clip(ij[:, 0], 0, nx - 1)
    ij[:, 1] = np.clip(ij[:, 1], 0, ny - 1)
    pp = p[bb, ij[:, 0], ij[:, 1]] if len(ij) else np.zeros(0)
    cost = float((ds / np.maximum(1.0 - pp, 1e-6)).sum())
    turn = 0.0
    if yaw is not None and len(P) > 1:
        far = np.linalg.norm(P - P[0], axis=1) >= look_m       # what AutoDrive turns to face
        k = int(np.argmax(far)) if far.any() else len(P) - 1
        h = np.arctan2(*(P[k] - P[0])[::-1])
        cost += turn_cost(yaw, h, turn_m, free_rad)
        turn = abs((h - yaw + np.pi) % (2 * np.pi) - np.pi)
    blocked_at, blocked_k = None, None
    if p_pts is not None and len(ij):
        p_pts = p_pts if p_pts.ndim == 3 else p_pts[None]
        bp = p_pts[bb, ij[:, 0], ij[:, 1]] > 0.5
        # leaving the blocked patch the robot stands in is allowed, within the robot's reach
        # of the start (plan() does the same)
        start_patch = np.cumprod(bp & (np.linalg.norm(xy - xy[0], axis=1) <= reach)) > 0
        hit = np.nonzero(bp & ~start_patch)[0]
        if len(hit):
            blocked_k = int(hit[0])
            blocked_at = xy[blocked_k].tolist()
    return dict(cost=cost, length=float(ds.sum()), turn_deg=float(np.degrees(turn)),
                max_p=float(pp.max()) if len(pp) else 0.0, blocked_at=blocked_at, blocked_k=blocked_k,
                xy=xy, ij=ij, b=bb, ds=ds)


def _remainder(path, pos):
    """The part of an old path still ahead of the robot: from the path point nearest it on."""
    P = np.asarray(path, float)[:, :2]
    k = int(np.argmin(np.linalg.norm(P - pos, axis=1)))
    return np.r_[[pos], P[k + 1:]] if k + 1 < len(P) else np.array([pos, P[-1]])


class PlanLog:
    """Why the plan changed. Each tick the planner chooses afresh on the new map; this
    keeps the previous plan and that map, and when the new path leaves the old one it
    re-costs the old one (what was left of it, from where the robot is now) on the new map
    and writes down the comparison and what on the map moved: the cells along the old way
    whose chance of a hit rose most, each split by source (ToF wall cells, camera objects,
    the unknown-space guess) with the evidence behind it (the ToF cells' hits and misses,
    the reading that made them and how long ago; the object's chance and spread)."""

    def __init__(self, keep=20):
        self.prev = None            # dict(path, hz (p, p_pts, prior, parts), shape, goal)
        self.decisions = []
        self.keep = keep
        self.n = 0

    def reset(self):
        self.prev = None

    def note(self, sp, plan, hz, robot, goal, t, r_robot, turn_m=0.0, free_rad=0.0, tof_cells=None,
             objects=(), tof_mm=None):
        """After plan(): keeps the way the robot is on unless the new one is cheaper, and
        returns the decision record if the plan changed (or a change was turned down), else
        None. Both ways are judged by the same measure (path_cost, along each line from where
        the robot is now): the search counts along its 8-way grid, a few percent longer than
        the line, and that alone swung near-equal ways from side to side (8 Dec 2026, tick 94:
        the old way 1.89 m by the line, the new one 1.99, and the search still switched). If
        kept, plan["path"] becomes the old way and plan["kept"] is set."""
        pos = np.asarray(robot["pos"][:2], float)
        yaw = float(robot["yaw"])
        p, p_pts, prior, parts = hz
        new_path = None if plan is None else plan.get("path")
        prev, self.prev = self.prev, dict(path=new_path, hz=hz, shape=p.shape, goal=None if goal is None else tuple(goal))
        if new_path is None:
            return None
        cell = sp["cell"]
        new = path_cost(sp, p, new_path, yaw, turn_m, free_rad)
        rec = dict(t=round(t, 2), robot=[round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(np.degrees(yaw)), 1)],
                   new=dict(cost=round(new["cost"], 3), length=round(new["length"], 3), turn_deg=round(new["turn_deg"]),
                            max_p=round(new["max_p"], 3)),
                   new_path=np.round(new_path, 3).tolist(), turn_m_per_rad=round(turn_m, 3), tof_mm=tof_mm,
                   prior=round(float(prior), 3))
        if prev is None or prev["path"] is None or prev["goal"] != rec_goal(goal):
            rec.update(kind="new goal" if prev is None or prev["goal"] != rec_goal(goal) else "first way found",
                       reason="a new goal: planned from scratch" if prev is None or prev["goal"] != rec_goal(goal)
                       else "a way through appeared (there was none before)")
            return self._push(rec)
        old_xy = _remainder(prev["path"], pos)
        # did the new path leave the old one? (further than two cells anywhere)
        nP = np.asarray(new_path, float)[:, :2]
        gap = max(float(np.min(np.linalg.norm(old_xy - q, axis=1))) for q in nP)
        if gap <= 2 * cell:
            return None
        old_now = path_cost(sp, p, old_xy, yaw, turn_m, free_rad, p_pts=p_pts, reach=r_robot)
        if old_now["blocked_at"] is None and old_now["cost"] <= new["cost"]:
            plan["path"] = old_xy.tolist()
            plan["kept"] = True
            plan["length"] = old_now["length"]
            plan["status"] = (f"kept the current route: {old_now['cost']:.2f} m-equivalent from here, against "
                              f"{new['cost']:.2f} for the new one ({plan['status']})")
            self.prev["path"] = plan["path"]
            rec.update(kind="kept", reason=f"the search offered another way ({new['cost']:.2f} m-equivalent, a "
                       f"{new['turn_deg']:.0f} deg turn first), but the current one is no dearer by the same measure "
                       f"({old_now['cost']:.2f}): kept", old=dict(cost_now=round(old_now["cost"], 3)))
            last = self.decisions[-1] if self.decisions else None
            if last is not None and last.get("kind") == "kept":     # one entry per run of them
                rec["n"], rec["times"] = last["n"], last.get("times", 1) + 1
                rec["reason"] += f" ({rec['times']} ticks running)"
                self.decisions[-1] = rec
                return rec
            return self._push(rec)
        same_grid = prev["shape"] == p.shape
        old_then = path_cost(sp, prev["hz"][0], old_xy, yaw, turn_m, free_rad) if same_grid else None
        rec.update(kind="re-plan", gap_m=round(gap, 3), old_path=np.round(old_xy, 3).tolist(),
                   old=dict(cost_then=None if old_then is None else round(old_then["cost"], 3),
                            cost_now=round(old_now["cost"], 3), length=round(old_now["length"], 3),
                            turn_deg=round(old_now["turn_deg"]), max_p=round(old_now["max_p"], 3),
                            blocked_at=None if old_now["blocked_at"] is None else np.round(old_now["blocked_at"], 3).tolist()))
        culprits = []
        if same_grid:
            ix = (old_now["b"], old_now["ij"][:, 0], old_now["ij"][:, 1])
            p0, p1 = prev["hz"][0][ix], p[ix]
            rise = p1 - p0
            seen = set()
            order = list(np.argsort(-rise))
            if old_now["blocked_k"] is not None:         # what blocks it comes first
                order.remove(old_now["blocked_k"])
                order.insert(0, old_now["blocked_k"])
            for k in order:
                if len(culprits) >= 3 or (rise[k] < 0.02 and k != old_now["blocked_k"]):
                    break
                c = tuple(old_now["ij"][k])
                if any(abs(c[0] - a) + abs(c[1] - b) <= 2 for a, b in seen):
                    continue                     # one row per spot
                seen.add(c)
                c = (int(old_now["b"][k]), *c)   # at the heading the old way passes there
                src = {name: [round(float(prev["hz"][3][name][c]), 3), round(float(parts[name][c]), 3)]
                       for name in ("tof", "objects", "fog")}
                xy = old_now["xy"][k]
                cu = dict(xy=np.round(xy, 3).tolist(), p_then=round(float(p0[k]), 3), p_now=round(float(p1[k]), 3),
                          heading_deg=45 * c[0] if p.shape[0] == 2 * NB and c[0] < NB else None,
                          turning=bool(p.shape[0] == 2 * NB and c[0] >= NB), sources=src)
                if src["tof"][1] - src["tof"][0] > 0.01 and tof_cells is not None:
                    cu["tof_cells"] = tof_cells(xy, r_robot)
                if src["objects"][1] - src["objects"][0] > 0.01:
                    cu["objects"] = [dict(xy=np.round(np.asarray(o["xy"], float).reshape(-1, 2).mean(0), 3).tolist(),
                                          p=round(float(o.get("p_clipped", o["p"])), 2), sigma=round(float(o["sigma"]), 3),
                                          here=round(float(o["hit"][c]), 3))
                                     for o in objects if "hit" in o and o["hit"][c] > 0.01]
                culprits.append(cu)
        rec["culprits"] = culprits
        rec["reason"] = _reason(rec)
        return self._push(rec)

    def _push(self, rec):
        self.n += 1
        rec["n"] = self.n
        self.decisions = (self.decisions + [rec])[-self.keep:]
        return rec


def rec_goal(goal):
    return None if goal is None else tuple(goal)


def _reason(rec):
    """One sentence: why the new way won."""
    o, n = rec["old"], rec["new"]
    if o["blocked_at"] is not None:
        head = f"the old way is now blocked at ({o['blocked_at'][0]:.2f}, {o['blocked_at'][1]:.2f})"
    elif o["cost_then"] is not None and o["cost_now"] > o["cost_then"] + 1e-3:
        head = f"the old way got dearer, {o['cost_then']:.2f} -> {o['cost_now']:.2f} m-equivalent"
    else:
        head = f"the old way costs {o['cost_now']:.2f} m-equivalent, no dearer than before; the new one is cheaper"
    tail = f"; the new way costs {n['cost']:.2f} ({n['length']:.2f} m, a {n['turn_deg']:.0f} deg turn first)"
    why = ""
    if rec.get("culprits"):
        c = rec["culprits"][0]
        d = {k: v[1] - v[0] for k, v in c["sources"].items()}
        k = max(d, key=d.get)
        name = dict(tof="time-of-flight wall cells", objects="a camera obstacle", fog="the unknown-space guess")[k]
        why = f", mostly {name}: hit chance at ({c['xy'][0]:.2f}, {c['xy'][1]:.2f}) {c['p_then']:.2f} -> {c['p_now']:.2f}"
        tc = c.get("tof_cells")
        if k == "tof" and tc:
            t0 = tc[0]
            why += (f" (a {t0['d_mm']} mm reading {t0['age_s']:.0f} s ago, {t0['p'] * 100:.0f}% real, "
                    f"{t0['within'] * 100:.0f}% of the arc within the robot's reach)")
    return head + why + tail

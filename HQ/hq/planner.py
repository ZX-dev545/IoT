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
"""
import heapq

import cv2
import numpy as np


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


def _disk(r, cell):
    k = int(np.ceil(r / cell))
    d = np.arange(-k, k + 1)
    return ((d[:, None] ** 2 + d[None, :] ** 2) * cell ** 2 <= r ** 2 + 1e-12).astype(np.uint8)


def object_hit(sp, obj, r_robot, fl):
    """For one obstacle (dict: xy (n, 2) footprint samples, h height m, p chance it is real,
    sigma position uncertainty m): ((nx, ny) chance the robot centred on each column touches
    it, its chance of being real after the empty space is counted against it).

    Its possible positions: shifted rigidly by delta ~ N(0, sigma^2), and at each position
    clipped to the columns not proven empty below the object's height (fl, half a cell of
    slack). The footprint is the visual hull's, which is never smaller than the object (two
    views bloat it), so where part of it lands on proven-empty floor the object can still
    be in the rest; a position is ruled out only when all of it does. The surviving
    positions are renormalised. Touching: the robot's centre within r_robot of what is left
    of the footprint."""
    nx, ny, cell = sp["nx"], sp["ny"], sp["cell"]
    lo = np.asarray(sp["lo"], float)
    ij = np.unique(np.floor((np.asarray(obj["xy"], float).reshape(-1, 2) - lo[:2]) / cell).astype(int), axis=0)
    ij = ij[(ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny)]
    if not len(ij):
        return np.zeros((nx, ny)), 0.0
    sg, c = float(obj.get("sigma", 0.0)), float(obj["p"])
    k = int(np.ceil(3 * sg / cell)) if sg > cell / 2 else 0
    d = np.arange(-k, k + 1)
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
        return np.zeros((nx, ny)), 0.0
    mass = w.sum() / N.sum()
    c2 = c * mass / (c * mass + 1.0 - c) if c < 1 else 1.0
    disk = _disk(r_robot, cell)
    acc = np.zeros((nx, ny), np.float32)
    whole = None                              # the unclipped footprint, dilated once
    for a, b in zip(*np.nonzero(w)):
        if keep[a, b].all():
            if whole is None:
                F = np.zeros((nx, ny), np.float32)
                F[ij[:, 0], ij[:, 1]] = 1.0
                whole = cv2.dilate(F, disk, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            di, dj = int(DI[a, b]), int(DJ[a, b])
            M = np.float32([[1, 0, dj], [0, 1, di]])          # rows are i, columns are j
            acc += w[a, b] * cv2.warpAffine(whole, M, (ny, nx), flags=cv2.INTER_NEAREST,
                                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        elif keep[a, b].any():
            F = np.zeros((nx, ny), np.float32)
            F[I[a, b][keep[a, b]], J[a, b][keep[a, b]]] = 1.0
            acc += w[a, b] * cv2.dilate(F, disk, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    Hm = acc / w.sum()
    return c2 * np.clip(Hm, 0.0, 1.0), c2


def hit_chance(sp, P, prob, psig, r_robot, objects=(), fl=None):
    """(nx, ny) chance the robot, centred on each column, would touch something; the same
    from the map's obstacles alone; and the chance assumed for unknown space. P, prob, psig:
    single points (the ToF map's cells: measured from the robot, so placed within a cell or
    so of it), each blurred by its own psig; objects: the cameras' obstacles (object_hit),
    their uncertainty clipped by space proven empty (fl, free_low). Sources are taken as
    independent: the chance of touching nothing is the product of each one's."""
    nx, ny, cell = sp["nx"], sp["ny"], sp["cell"]
    lo = np.asarray(sp["lo"], float)
    unknown = (np.asarray(sp["unknown_h"]).reshape(nx, ny) > 0) | np.asarray(sp["unseen"]).reshape(nx, ny)
    # Unknown space: as likely to hold something as the space we CAN see. Of the columns
    # known free or holding a map point, the fraction holding one (Laplace's rule, so it is
    # even odds before anything is seen, and shifts as the map fills in).
    n_free = int((~unknown).sum())
    occ = set()
    for px, py, _ in np.asarray(P, float).reshape(-1, 3):
        i, j = int((px - lo[0]) // cell), int((py - lo[1]) // cell)
        if 0 <= i < nx and 0 <= j < ny:
            occ.add((i, j))
    for o in objects:
        for px, py in np.asarray(o["xy"], float).reshape(-1, 2):
            i, j = int((px - lo[0]) // cell), int((py - lo[1]) // cell)
            if 0 <= i < nx and 0 <= j < ny:
                occ.add((i, j))
    prior = (len(occ) + 1) / (len(occ) + n_free + 2)
    fog_clear = np.where(unknown, 1.0 - prior, 1.0)
    clear = np.ones((nx, ny))                          # chance of missing every map point
    if len(P):
        xs = lo[0] + (np.arange(nx) + 0.5) * cell
        ys = lo[1] + (np.arange(ny) + 0.5) * cell
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        for (px, py, _), c, s in zip(P, prob, psig):
            d = np.maximum(np.hypot(X - px, Y - py) - r_robot, 0.0)
            s = max(float(s), cell / 2)
            clear *= 1.0 - c * np.exp(-0.5 * (d / s) ** 2)
    if len(objects):
        if fl is None:
            fl = free_low(sp)
        for o in objects:
            Hm, o["p_clipped"] = object_hit(sp, o, r_robot, fl)
            clear *= 1.0 - Hm
    return 1.0 - clear * fog_clear, 1.0 - clear, prior


def _cell(sp, xy):
    i = int(np.floor((xy[0] - sp["lo"][0]) / sp["cell"]))
    j = int(np.floor((xy[1] - sp["lo"][1]) / sp["cell"]))
    return i, j


def plan(sp, P, prob, psig, start, goal, r_robot, objects=(), fl=None, pre=None):
    """Cheapest path from start to goal (world xy). Returns dict(path=[[x, y], ...] or None,
    status=str, p=hit chance grid). objects, fl: see hit_chance; pre: hit_chance's result
    for these same inputs, if already worked out."""
    nx, ny, cell = sp["nx"], sp["ny"], sp["cell"]
    p, p_pts, prior = pre if pre is not None else hit_chance(sp, P, prob, psig, r_robot, objects, fl)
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
    if blocked[s]:
        # The robot is where the map says it can't be (a point within its radius: the map
        # blurred an obstacle onto it, or it came up against one). It is there, so that is
        # wrong by at least the robot's size; let it leave through the blocked patch it
        # stands in, at a high cost, rather than freeze.
        from scipy.ndimage import label
        lab, _ = label(blocked, structure=np.ones((3, 3)))
        blocked = blocked & (lab != lab[s])
    if blocked[g]:
        return dict(path=None, status="goal is (probably) occupied", p=p, prior=prior)
    cost = 1.0 / np.maximum(1.0 - p, 1e-6)              # length / chance it is clear
    h = lambda c: np.hypot(c[0] - g[0], c[1] - g[1])   # admissible: cost >= 1 per cell
    best = {s: 0.0}
    came = {}
    heap = [(h(s), 0.0, s)]
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    while heap:
        _, gc, c = heapq.heappop(heap)
        if c == g:
            break
        if gc > best.get(c, np.inf):
            continue
        for di, dj in steps:
            n = (c[0] + di, c[1] + dj)
            if not inside(n) or (blocked[n] and n != g):
                continue
            if di and dj and (blocked[c[0] + di, c[1]] or blocked[c[0], c[1] + dj]):
                continue                                  # don't cut a blocked corner
            nc = gc + np.hypot(di, dj) * 0.5 * (cost[c] + cost[n])
            if nc < best.get(n, np.inf):
                best[n] = nc
                came[n] = c
                heapq.heappush(heap, (nc + h(n), nc, n))
    if g not in best:
        return dict(path=None, status="no way through: every route is blocked", p=p, prior=prior)
    cells = [g]
    while cells[-1] != s:
        cells.append(came[cells[-1]])
    cells.reverse()
    lo = sp["lo"]
    path = [[lo[0] + (i + 0.5) * cell, lo[1] + (j + 0.5) * cell] for i, j in cells]
    path[0], path[-1] = list(start[:2]), list(goal[:2])
    unk = float(np.mean([bool(unknown[c]) for c in cells]))
    length = float(sum(np.hypot(*np.subtract(b, a)) for a, b in zip(path, path[1:])))
    return dict(path=path, p=p, length=length, prior=prior,
                status=f"path {length:.2f} m, {100 * unk:.0f}% through unknown space "
                       f"(taken as {100 * prior:.0f}% likely occupied)")

"""Routes along lines of equal hit chance between neighbouring obstacles (9 Dec 2026).

The grid search (planner.plan) lets the robot face 8 headings, 45 deg apart, from cell centres.
The 20 cm gap between the coffee jar and box 1 fits the 16.8 cm body only facing about 50 deg
(1.7 cm to spare), so the grid search never used it. Here instead:

1. Lines. Each obstacle's chance of being hit fades with the body's clearance from it:
   p * Phi(-clearance / sigma), p its chance of being real, sigma how far it may be off relative
   to the robot (measured: planner.relative_sigma, the cameras' placement uncertainty), the
   clearance the turning point's distance minus the body's half width. Between two neighbouring
   obstacles, the line where the two chances are equal is the lowest-risk way between them:
   the midline between two equally sure, equally well placed ones; nearer the less likely or
   better placed one otherwise. Where it crosses the segment between the two closest points it
   is perpendicular to it, so a rectangle heading along it is at the best heading through (for
   convex obstacles the strip between them is free all the way). Worked out on a 1 cm raster
   (the dominance regions of each obstacle's log-chance; their borders, sub-pixel), then each
   vertex moved onto the exact equal-chance point.
2. Graph. The lines, as chains of straight pieces (2 mm from the curve), joined where they
   meet; the start and goal joined to their nearest line vertices by straight pieces.
3. Search. A* over (vertex, the piece that reached it): a piece costs its length over the
   chance it is clear (planner.plan's measure), sampled every cm at the piece's own heading,
   exactly against the obstacles' points (no grid, no heading bins); turning at a vertex costs
   what the robot's own turns show it costs (planner.turn_cost) and needs what the body sweeps
   through the turn to be clear (sampled every 2 deg).
4. Straightening. Vertices are skipped where a straight piece is clear and no dearer.

Swapped in for the grid search by the dashboard's planner switch ('graph'); the grid search
stays the fallback when this finds no way, and when it is switched off.
"""
import heapq
import time
from itertools import chain

import numpy as np
import cv2
from scipy.special import log_ndtr, ndtr
from scipy.spatial import cKDTree
from skimage.measure import find_contours

from . import planner as PL

RES = 0.01                      # raster for the lines (m); vertices then moved onto the exact line
SAMPLE = 0.03                   # poses along a piece every 3 cm: a rectangle slid along its own long
                                # axis by less than its length (23 cm) covers the whole strip between
RING = 72                       # headings round the circle at a turning point: every 5 deg. Between two
                                # sampled headings the body misses a sliver r(1 - cos(step/2)) deep at
                                # its far corner (r = 14.3 cm): 0.14 mm at 5 deg, far under the 1.3 cm spread
SWEEP_STEP = 2 * np.pi / RING   # turn sweeps read off that ring
SIMPLIFY = 0.002                # chain vertices dropped while the chain stays within 2 mm
CONNECT_K, CONNECT_R = 12, 1.0  # start / goal joined to up to 12 line vertices within 1 m
LATTICE = 0.10                  # open floor: a 10 cm lattice searched like a grid (8 neighbours), joined
                                # to the lines; the lines carry the route between obstacles, the lattice
                                # everywhere else (the body is 23 x 17 cm: no gap it fits is skipped by a
                                # 10 cm step, and the gaps it only just fits have a line through them)
NEAR_OK = 0.05                  # a straight piece off the lines may pass nearer an obstacle than its ends
                                # only while the chance of touching stays under 5% (about 2 cm clear at the
                                # edge map's 1.3 cm spread)
DEFAULT_SPREAD = 0.013          # without a measured sigma: the edge map's own spread (median 1.3 cm)
AREA = ("fog", "outside_room")  # areas nothing has seen: cost, not line sites
# not physical: the floor outside the cameras' pictures (blocks, as before) and the room outline
# (fog) shape no lines; lines between real obstacles run on out to the map's edge. As a line
# source the pictures' edge set the lines round the room, halfway to a border that is not there.
NOT_SITES = AREA + ("outside",)
MAX_STATES = 40000


def _kept(sp, o, fl):
    """The object's points not on floor proven empty below its height (as object_hit clips a
    position with no shift)."""
    xy = np.asarray(o["xy"], float).reshape(-1, 2)
    if fl is None or not len(xy):
        return xy
    cell, lo = sp["cell"], np.asarray(sp["lo"][:2], float)
    ij = np.floor((xy - lo) / cell).astype(int)
    on = (ij[:, 0] >= 0) & (ij[:, 0] < sp["nx"]) & (ij[:, 1] >= 0) & (ij[:, 1] < sp["ny"])
    free = np.zeros(len(xy), bool)
    free[on] = fl[ij[on, 0], ij[on, 1]] < float(o["h"]) - cell / 2
    return xy[~free]


def _site(k, o):
    """Parts of one physical thing share a site (a blanket object's solid, low part and spikes)."""
    if o.get("kind") == "tof":
        return ("t", o["cluster"])
    return ("b", o["o"]) if o.get("kind") in ("solid", "low", "spike") and "o" in o else ("x", k)


def reading_sites(readings, width):
    """ToF readings (tofmap.reading_objects) as line sites: each arc a site's points, its chance
    that the reading's thing is real as the site's chance. Arcs nearer each other than the body
    is wide share a site: nothing fits between them, so a line between them leads nowhere (one
    wall seen from several poses is one site; a box and a wall a body-width apart are two).
    Only the lines use these; the chance along a route comes from hit_chance's ToF grid."""
    out = [dict(xy=np.asarray(r["xy"], float).reshape(-1, 2), p=float(r["p"]), sigma=float(r["sigma"]),
                kind="tof", h=1.0) for r in readings if len(r["xy"]) and r["p"] > 0]
    if not out:
        return []
    par = list(range(len(out)))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    trees = [cKDTree(o["xy"]) for o in out]
    for i in range(len(out)):
        for j in range(i + 1, len(out)):
            if find(i) != find(j) and trees[i].query(out[j]["xy"], distance_upper_bound=width)[0].min() < width:
                par[find(i)] = find(j)
    for i, o in enumerate(out):
        o["cluster"] = find(i)
    return out


def _srect(foot, dx, dy, t):
    """Signed distance of points (dx, dy from the turning point) to the body facing t: outside
    as Footprint._rect, negative inside (how deep)."""
    c, s = np.cos(t), np.sin(t)
    u, v = c * dx + s * dy, -s * dx + c * dy
    ex = np.maximum(-foot.back - u, u - foot.front)
    ey = np.maximum(-foot.right - v, v - foot.left)
    return np.where((ex > 0) | (ey > 0), np.hypot(np.maximum(ex, 0), np.maximum(ey, 0)), np.maximum(ex, ey))


class Chance:
    """Hit chance of the body at exact poses (x, y, heading): each object's chance of being real
    times the chance the body reaches it, Phi(-d / sigma), d its nearest point's signed distance
    from the rectangle, sigma how far it may be off (as the lines use it): touching on the map is
    even odds, a near miss counts a little, overlapping is near certain. With the chance a
    step (touch or not), a straightened route ran 1 mm past a box (9 Dec). Objects with a position spread over half a cell
    (the camera-corner obstacles) from their own grid (object_hit, nearest heading bin). Combined as
    hit_chance does: objects independent, fog averaged over the methods predicting it; the ToF
    readings and the unknown-space guess from hit_chance's grids."""

    def __init__(self, sp, objects, foot, fl, parts, sigma_of=None, readings=None):
        """readings: the ToF readings (tofmap.reading_objects), counted exactly at each pose's
        own heading instead of hit_chance's ToF grid (8 headings 45 deg apart: a body checked
        at the nearest one covered a whole 25 deg arc, and one 2/3-likely reading at 18 cm closed
        the only way out of a pocket, 9 Dec)."""
        self.sp, self.foot, self.objects = sp, foot, objects
        self.rd = None if readings is None else [
            (np.asarray(r["xy"], float).reshape(-1, 2), np.asarray(r["share"], float), float(r["p"]),
             max(float(r["sigma"]), 0.003)) for r in readings if len(r["xy"]) and r["p"] > 0]
        self.lo, self.cell = np.asarray(sp["lo"][:2], float), sp["cell"]
        exact = [k for k, o in enumerate(objects) if float(o.get("sigma", 0.0)) <= self.cell / 2]
        pts = [_kept(sp, objects[k], fl) for k in exact]
        self.P = np.concatenate(pts) if pts else np.zeros((0, 2))
        self.own = np.concatenate([np.full(len(q), k) for k, q in zip(exact, pts)]).astype(int) if pts else np.zeros(0, int)
        self.tree = cKDTree(self.P) if len(self.P) else None
        self.gridobj = [k for k in range(len(objects)) if k not in set(exact)]
        self.pr = np.array([float(o.get("p_clipped", o["p"])) for o in objects])
        self.fog = [o.get("fog") for o in objects]
        self.methods = sorted({m for m in self.fog if m})
        self.by_method = [[k for k, f in enumerate(self.fog) if f == mth] for mth in self.methods]
        self.sure = [k for k, f in enumerate(self.fog) if not f]
        self.tof = None if parts is None or readings is not None else np.asarray(parts["tof"])
        self.prior = None if parts is None else np.asarray(parts["fog"])
        self.sg = np.array([_spread(k, o, sigma_of) for k, o in enumerate(objects)])
        self.reach = foot.r_max + 4.0 * (self.sg[exact].max() if exact else 0.0) + 1e-6

    def _ij(self, xy):
        ij = np.floor((xy - self.lo) / self.cell).astype(int)
        ij[:, 0] = np.clip(ij[:, 0], 0, self.sp["nx"] - 1)
        ij[:, 1] = np.clip(ij[:, 1], 0, self.sp["ny"] - 1)
        return ij

    def rings(self, pts, n_head):
        """(p_pts, p_all), each (len(pts), n_head): the body turned on the spot at each point, at
        n_head headings round the circle. One search for nearby obstacle points per point and
        one batch for all (point by point, as A* asked, the fixed cost per call took ~2 s a plan)."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        hs = np.arange(n_head) * (2 * np.pi / n_head)
        xy = np.repeat(pts, n_head, 0)
        th = np.tile(hs, len(pts))
        pairs = None
        if self.tree is not None and len(pts):
            lists = self.tree.query_ball_point(pts, self.reach)
            pose, flat = [], []
            for i, l in enumerate(lists):
                if l:
                    l = np.asarray(l, int)
                    flat.append(np.tile(l, n_head))
                    pose.append(i * n_head + np.repeat(np.arange(n_head), len(l)))
            pairs = (np.concatenate(pose), np.concatenate(flat)) if flat else (np.zeros(0, int), np.zeros(0, int))
        pp, pa = self.at(xy, th, pairs=pairs)
        return pp.reshape(-1, n_head), pa.reshape(-1, n_head)

    def at(self, xy, th, grp=None, ng=None, pairs=None):
        """Per group of poses (default: each pose its own): (chance from things the map has
        evidence of, not fog: over 0.5 blocks, as planner.plan; the full chance, fog and the
        unknown-space guess too, for cost). Fog never blocks by itself (planner.plan); with near
        misses now counted, a near miss beside 50% fog took the total over 0.5 and blocked half
        the floor that nothing has seen (9 Dec).
        A group is touched by an object if any of its poses is (a turn sweep)."""
        xy, th = np.asarray(xy, float).reshape(-1, 2), np.asarray(th, float).ravel()
        m = len(xy)
        each = grp is None                  # one pose per group: plain assignment, not maximum.at
        grp = np.arange(m) if grp is None else np.asarray(grp, int)
        ng = m if ng is None else ng
        n = len(self.objects)
        val = np.zeros((ng, n))
        if self.tree is not None and m:
            if pairs is not None:           # (pose, point) pairs worked out already (rings())
                pose, flat = pairs
                lens = np.array([len(flat)])
            else:
                lists = self.tree.query_ball_point(xy, self.reach)
                lens = np.fromiter((len(l) for l in lists), int, m)
            if lens.sum():
                if pairs is None:
                    flat = np.fromiter(chain.from_iterable(lists), int, lens.sum())
                    pose = np.repeat(np.arange(m), lens)
                d = _srect(self.foot, self.P[flat, 0] - xy[pose, 0], self.P[flat, 1] - xy[pose, 1], th[pose])
                key = grp[pose] * n + self.own[flat]
                order = np.argsort(key, kind="stable")
                key, d = key[order], d[order]
                first = np.r_[0, np.nonzero(np.diff(key))[0] + 1]
                dmin = np.full(ng * n, np.inf)
                dmin[key[first]] = np.minimum.reduceat(d, first)
                dmin = dmin.reshape(ng, n)
                near = np.isfinite(dmin)
                val[near] = (self.pr[None, :] * ndtr(-dmin / np.maximum(self.sg[None, :], 1e-6)))[near]
        ij = self._ij(xy) if m else np.zeros((0, 2), int)
        b = np.round(th / (np.pi / 4)).astype(int) % PL.NB
        for k in self.gridobj:
            H = self.objects[k].get("hit")
            if H is not None:
                v = np.asarray(H)[b if H.shape[0] > 1 else 0, ij[:, 0], ij[:, 1]]
                if each:
                    val[:, k] = np.maximum(val[:, k], v)
                else:
                    np.maximum.at(val[:, k], grp, v)
        clear = np.ones(ng)
        clear_fog = np.ones(ng)
        fogv = []
        for ks in self.by_method:
            fogv.append(val[:, ks].max(1))
        sure = self.sure
        if sure:
            clear *= np.prod(1.0 - val[:, sure], axis=1)
        if fogv:
            F = np.stack(fogv)
            clear_fog = 1.0 - F.sum(0) / np.maximum((F > 0).sum(0), 1)
        tof = np.zeros(ng)
        if self.rd and m:
            # each reading is one thing somewhere on its arc (share per cell): the chance the
            # body touches it is p x the share it covers, each cell blurred by the spread
            clear_t = np.ones(ng)
            for cxy, share, pr, sg in self.rd:
                c0 = cxy.mean(0)
                rad = float(np.linalg.norm(cxy - c0, axis=1).max())
                near = np.linalg.norm(xy - c0, axis=1) <= self.foot.r_max + rad + 4 * sg
                if not near.any():
                    continue
                q = np.nonzero(near)[0]
                d = _srect(self.foot, cxy[None, :, 0] - xy[q, None, 0], cxy[None, :, 1] - xy[q, None, 1], th[q, None])
                hit = pr * (share[None, :] * ndtr(-d / sg)).sum(1)
                v = np.zeros(ng)
                np.maximum.at(v, grp[q], hit)
                clear_t *= 1.0 - np.minimum(v, 1.0)
            tof = 1.0 - clear_t
        elif self.tof is not None and m:
            v = self.tof[b if self.tof.shape[0] > 1 else 0, ij[:, 0], ij[:, 1]]
            if each:
                tof = v.astype(float)
            else:
                np.maximum.at(tof, grp, v)
        prior = np.zeros(ng)
        if self.prior is not None and m:
            v = self.prior[b if self.prior.shape[0] > 1 else 0, ij[:, 0], ij[:, 1]]
            if each:
                prior = v.astype(float)
            else:
                np.maximum.at(prior, grp, v)
        p_pts = 1.0 - clear * (1.0 - tof)
        return p_pts, 1.0 - (1.0 - p_pts) * clear_fog * (1.0 - prior)


def _spread(k, o, sigma_of):
    sg = sigma_of(k, o) if sigma_of is not None else None
    return max(float(sg if sg is not None else (o.get("sigma") or DEFAULT_SPREAD)), 0.003)


def lines(sp, objects, foot, fl, sigma_of=None):
    """The equal-chance lines: list of (k, 2) polylines (world m), and the sites' count.
    sigma_of(k, o): object k's position spread relative to the robot (m), or None."""
    t0 = time.perf_counter()
    lo = np.asarray(sp["lo"][:2], float)
    nxr = int(np.ceil(sp["nx"] * sp["cell"] / RES))
    nyr = int(np.ceil(sp["ny"] * sp["cell"] / RES))
    half = min(foot.left, foot.right)
    sites = {}
    for k, o in enumerate(objects):
        if o.get("kind") in NOT_SITES:
            continue
        xy = np.asarray(o["xy"], float) if o.get("kind") == "tof" else _kept(sp, o, fl)
        if not len(xy) or float(o.get("p_clipped", o["p"])) <= 0:
            continue
        sg = _spread(k, o, sigma_of)
        sites.setdefault(_site(k, o), []).append((xy, float(o.get("p_clipped", o["p"])), sg))
    keys = list(sites)
    if len(keys) < 2:
        return [], len(keys), {}
    S = np.full((len(keys), nxr, nyr), -np.inf, np.float32)
    for si, key in enumerate(keys):
        for xy, p, sg in sites[key]:
            mask = np.ones((nxr, nyr), np.uint8)
            ij = np.floor((xy - lo) / RES).astype(int)
            ok = (ij[:, 0] >= 0) & (ij[:, 0] < nxr) & (ij[:, 1] >= 0) & (ij[:, 1] < nyr)
            mask[ij[ok, 0], ij[ok, 1]] = 0
            d = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * RES
            S[si] = np.maximum(S[si], (np.log(p) + log_ndtr(-(d - half) / sg)).astype(np.float32))
    top = np.argmax(S, 0)
    s1 = np.take_along_axis(S, top[None], 0)[0]
    S2 = S.copy()
    np.put_along_axis(S2, top[None], -np.inf, 0)
    s2 = S2.max(0)
    sec = np.argmax(S2, 0)
    del S2
    # exact log-chance of a site at points, for moving vertices onto the line
    trees = {key: [(cKDTree(xy), p, sg) for xy, p, sg in sites[key]] for key in keys}

    def score(key, X):
        best = np.full(len(X), -np.inf)
        for tr, p, sg in trees[key]:
            d = tr.query(X)[0]
            best = np.maximum(best, np.log(p) + log_ndtr(-(d - half) / sg))
        return best

    out = []
    for a in range(len(keys)):
        reg = top == a
        if not reg.any():
            continue
        ii, jj = np.nonzero(reg)
        i0, i1 = max(0, ii.min() - 2), min(nxr, ii.max() + 3)
        j0, j1 = max(0, jj.min() - 2), min(nyr, jj.max() + 3)
        Sa = S[a, i0:i1, j0:j1]
        win = reg[i0:i1, j0:j1]
        g = np.where(win, s1[i0:i1, j0:j1] - s2[i0:i1, j0:j1], Sa - s1[i0:i1, j0:j1])
        g = np.nan_to_num(g, neginf=-1e6, posinf=1e6)
        for c in find_contours(g, 0.0):
            idx = np.clip(np.round(c).astype(int), 0, [i1 - i0 - 1, j1 - j0 - 1])
            # the neighbour across the line: the best site other than a just outside a's region
            nb = np.where(win[idx[:, 0], idx[:, 1]], sec[i0 + idx[:, 0], j0 + idx[:, 1]],
                          top[i0 + idx[:, 0], j0 + idx[:, 1]])
            keep = nb > a                     # each line once: from the lower-numbered side
            X = lo + (c + [i0, j0] + 0.5) * RES
            # split into runs of kept vertices with one neighbour each
            run = []
            for q in range(len(c)):
                if keep[q] and (not run or nb[q] == nb[run[-1]]):
                    run.append(q)
                    continue
                if len(run) >= 2:
                    out.append((a, int(nb[run[0]]), X[run]))
                run = [q] if keep[q] else []
            if len(run) >= 2:
                out.append((a, int(nb[run[0]]), X[run]))
    # move each vertex onto the exact equal-chance point (secant along the line's normal), all
    # lines at once: per site, one query for every vertex it borders
    if not out:
        return [], len(keys), dict(lines_ms=round(1000 * (time.perf_counter() - t0)))
    X = np.concatenate([q for _, _, q in out])
    A = np.concatenate([np.full(len(q), a) for a, _, q in out])
    B = np.concatenate([np.full(len(q), b) for _, b, q in out])
    Nrm = []
    for _, _, q in out:
        T = np.gradient(q, axis=0) if len(q) >= 3 else np.repeat((q[-1] - q[0])[None], len(q), 0)
        Nrm.append(np.c_[-T[:, 1], T[:, 0]])
    Nrm = np.concatenate(Nrm)
    Nrm /= np.maximum(np.linalg.norm(Nrm, axis=1, keepdims=True), 1e-12)

    def f(Y):
        r = np.zeros(len(Y))
        for si in np.unique(np.r_[A, B]):
            ma, mb = A == si, B == si
            if ma.any():
                r[ma] += score(keys[si], Y[ma])
            if mb.any():
                r[mb] -= score(keys[si], Y[mb])
        return r
    t0_, t1_ = np.zeros(len(X)), np.full(len(X), RES / 2)
    fx = f(X)
    f0, f1 = fx, f(X + Nrm * t1_[:, None])
    for _ in range(4):
        den = f1 - f0
        ok = np.abs(den) > 1e-12
        t2 = np.clip(np.where(ok, t1_ - f1 * (t1_ - t0_) / np.where(ok, den, 1.0), t1_), -1.5 * RES, 1.5 * RES)
        t0_, f0, t1_ = t1_, f1, t2
        f1 = f(X + Nrm * t1_[:, None])
    good = np.isfinite(f1) & (np.abs(f1) <= np.abs(fx) + 1e-9)
    X = np.where(good[:, None], X + Nrm * t1_[:, None], X)
    cuts = np.cumsum([len(q) for _, _, q in out])[:-1]
    polys = np.split(X, cuts)
    return polys, len(keys), dict(lines_ms=round(1000 * (time.perf_counter() - t0)))


def graph(polys):
    """Vertices (n, 2) and adjacency (list of sets): the lines' vertices joined along each line,
    duplicates merged, line ends merged into the nearest vertex of another line within 3.5 raster
    cells (where three lines meet), then each chain between junctions simplified to 2 mm."""
    if not polys:
        return np.zeros((0, 2)), []
    V = np.concatenate(polys)
    pid = np.concatenate([np.full(len(p), i) for i, p in enumerate(polys)])
    edges = [(s + q, s + q + 1) for s, p in zip(np.cumsum([0] + [len(p) for p in polys[:-1]]), polys)
             for q in range(len(p) - 1)]
    # merge near-duplicates
    par = np.arange(len(V))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    tree = cKDTree(V)
    for i, j in tree.query_pairs(0.3 * RES):
        a, b = find(i), find(j)
        if a != b:
            par[b] = a
    ends = [s for s, p in zip(np.cumsum([0] + [len(p) for p in polys[:-1]]), polys)] + \
           [s + len(p) - 1 for s, p in zip(np.cumsum([0] + [len(p) for p in polys[:-1]]), polys)]
    # where lines meet, a line's end becomes the nearest vertex of the other line (merged, not
    # linked: a 1-2 cm link piece points any way, often across the corridor, and the body
    # facing that way overlapped the walls: every junction blocked, the graph cut in two, 9 Dec)
    for e in ends:
        d, j = None, None
        for q in tree.query_ball_point(V[e], 3.5 * RES):     # ends stop 1-3 cm short of the meeting point
            if pid[q] != pid[e]:
                dq = float(np.linalg.norm(V[q] - V[e]))
                if d is None or dq < d:
                    d, j = dq, q
        if j is not None:
            a, b = find(e), find(j)
            if a != b:
                par[a] = b
    root = np.array([find(i) for i in range(len(V))])
    uniq, inv = np.unique(root, return_inverse=True)
    Vm = V[uniq]
    adj = [set() for _ in range(len(Vm))]
    for i, j in edges:
        a, b = inv[i], inv[j]
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    # simplify chains between junctions / ends (degree != 2)
    deg = np.array([len(s) for s in adj])
    keep = deg != 2
    seen = set()
    for s in range(len(Vm)):
        if not keep[s] and s not in seen and deg[s] == 2:
            # a loop with no junction: anchor it here
            cur, prev, loop = s, None, [s]
            while True:
                nxt = [v for v in adj[cur] if v != prev]
                if not nxt or keep[nxt[0]] or nxt[0] == s:
                    break
                prev, cur = cur, nxt[0]
                loop.append(cur)
            if nxt and nxt[0] == s:
                keep[s] = True
            seen.update(loop)
    new_adj = {}
    for s in np.nonzero(keep)[0]:
        for first in adj[s]:
            chain = [s, first]
            while not keep[chain[-1]]:
                nxt = [v for v in adj[chain[-1]] if v != chain[-2]]
                if not nxt:
                    break
                chain.append(nxt[0])
            C = Vm[chain].astype(np.float32).reshape(-1, 1, 2)
            simp = cv2.approxPolyDP(C, SIMPLIFY, False).reshape(-1, 2)
            # map simplified points back to chain vertex ids (approxPolyDP keeps original points)
            ids = [chain[int(np.argmin(np.linalg.norm(Vm[chain] - q, axis=1)))] for q in simp]
            for a, b in zip(ids, ids[1:]):
                if a != b:
                    new_adj.setdefault(a, set()).add(b)
                    new_adj.setdefault(b, set()).add(a)
    nodes = sorted(new_adj)
    ix = {v: i for i, v in enumerate(nodes)}
    return Vm[nodes], [set(ix[w] for w in new_adj[v]) for v in nodes]


def _ang(a, b):
    return float((b - a + np.pi) % (2 * np.pi) - np.pi)


class Search:
    """Lazy costs of pieces and turns on the exact chance (cached for one plan)."""

    def __init__(self, ch, X, start, r_escape, turn_m, free_rad):
        self.ch, self.X, self.start = ch, X, np.asarray(start, float)
        self.r_escape, self.turn_m, self.free_rad = r_escape, turn_m, free_rad
        self.pc, self.tc = {}, {}
        self.pk = {}                    # worst chance along a piece / through a turn (outside the escape)
        self.offline = set()            # the start and goal: their pieces are not on a line
        self.free = set()               # lattice vertices: their pieces are not on a line either
        self.ring = {}                  # vertex -> chance every 2 deg round the full circle

    def pieces(self, pairs):
        """(cost, blocked) for each (i, j): its length over the chance it is clear, every cm.
        Within r_escape of the start, blocking is ignored (the robot is there, so the map is
        wrong by that much there; planner.plan's rule), at a high cost."""
        todo = [pq for pq in pairs if pq not in self.pc]
        if todo:
            XY, TH, G, DS = [], [], [], []
            for g, (i, j) in enumerate(todo):
                a, b = self.X[i], self.X[j]
                L = float(np.linalg.norm(b - a))
                n = max(1, int(np.ceil(L / SAMPLE)))
                t = (np.arange(n) + 0.5) / n
                XY.append(a + (b - a) * t[:, None])
                TH.append(np.full(n, np.arctan2(b[1] - a[1], b[0] - a[0])))
                G.append(np.full(n, g))
                DS.append(np.full(n, L / n))
            XY, TH, G, DS = map(np.concatenate, (XY, TH, G, DS))
            p_pts, p_all = self.ch.at(XY, TH)
            esc = np.linalg.norm(XY - self.start, axis=1) <= self.r_escape
            blk = (p_pts >= 0.5) & ~esc            # touching a sure thing on the map blocks, as in plan()
            c = DS / np.maximum(1.0 - np.minimum(p_all, 0.999), 1e-6)
            cost = np.bincount(G, c, len(todo))
            bl = np.bincount(G, blk.astype(float), len(todo)) > 0
            pk = np.zeros(len(todo))
            np.maximum.at(pk, G, np.where(esc, 0.0, p_all))
            pkm = np.zeros(len(todo))               # the same, the map's obstacles only (no fog)
            np.maximum.at(pkm, G, np.where(esc, 0.0, p_pts))
            # a piece to or from the start / goal is a straight line, not an equal-chance line:
            # it may not pass nearer anything than its own ends are (A* took a straight start-to-goal
            # piece 0.1 cm past an obstacle over the line through the jar / box 1 gap, 9 Dec)
            # (fog left out: fog at an end let a piece brush the obstacle beside it)
            # Only the start's and goal's pieces (up to 1 m): the lattice's are 10-14 cm, too short
            # to skim along anything, and with the rule a ToF reading adding 10-15% beside a strip
            # shut every lattice piece past it, and with them the only way out (9 Dec)
            off = [g for g, (i, j) in enumerate(todo) if pkm[g] > NEAR_OK and
                   (i in self.offline or j in self.offline)]
            if off:
                E = np.array([self.X[k] for g in off for k in todo[g]])
                H = np.repeat([self.heading(*todo[g]) for g in off], 2)
                pe, _ = self.ch.at(E, H)
                for q, g in enumerate(off):
                    if pkm[g] > max(pe[2 * q], pe[2 * q + 1]) + 1e-6:
                        bl[g] = True
            for g, pq in enumerate(todo):
                self.pc[pq] = (float(cost[g]), bool(bl[g]))
                self.pk[pq] = float(pk[g])
        return [self.pc[pq] for pq in pairs]

    def heading(self, i, j):
        d = self.X[j] - self.X[i]
        return float(np.arctan2(d[1], d[0]))

    def turns(self, trip):
        """(cost, blocked) for turning on the spot at j from piece (i, j) onto (j, k): the turn's
        metres (turn_cost) over the chance what the body sweeps is clear."""
        todo = [t for t in trip if t not in self.tc]
        if todo:
            # the body's chance at each point every 2 deg round the full circle, once per point
            # (a turn read off it: the lattice gives each point up to 8 ways in and 8 out, and
            # the sweeps one by one took 6 of 8 s a plan, 9 Dec). The sweep's chance is the
            # largest at any one heading on the way (the body is at one heading at a time).
            need = sorted({j for _, j, _ in todo if j not in self.ring})
            if need:
                pp, pa = self.ch.rings(self.X[need], RING)
                for q, j in enumerate(need):
                    self.ring[j] = (pp[q], pa[q])
            for (i, j, k) in todo:
                h0, h1 = self.heading(i, j), self.heading(j, k)
                d = _ang(h0, h1)
                n = max(1, int(np.ceil(abs(d) / SWEEP_STEP)))
                ix = np.round((h0 + d * np.arange(n + 1) / n) / (2 * np.pi / RING)).astype(int) % RING
                pp, pa = self.ring[j]
                wp, wa = float(pp[ix].max()), float(pa[ix].max())
                esc = np.linalg.norm(self.X[j] - self.start) <= self.r_escape
                m = self.turn_m * max(0.0, abs(d) - self.free_rad)
                self.tc[(i, j, k)] = (m / max(1.0 - min(wa, 0.999), 1e-6), bool(wp >= 0.5 and not esc))
                self.pk[(i, j, k)] = 0.0 if esc else wa
        return [self.tc[t] for t in trip]


def plan(sp, start, goal, objects, foot, fl, pre, yaw=None, turn_m=0.0, free_rad=0.0, r_robot=0.14,
         sigma_of=None, cache=None, readings=(), debug=None):
    """Like planner.plan (same keys; path every 2 cm), along the equal-chance lines. pre:
    hit_chance's result (its grids for the ToF readings and the unknown-space guess, and the
    p grid passed on for display). cache: a dict kept between ticks; the lines are rebuilt only
    when the objects change."""
    t0 = time.perf_counter()
    p, p_pts_grid, prior, parts = pre
    start, goal = np.asarray(start[:2], float), np.asarray(goal[:2], float)
    rs = reading_sites(readings, foot.left + foot.right)       # ToF readings shape lines too
    sig = hash(tuple((len(o["xy"]), round(float(o.get("p", 0)), 3), np.asarray(o["xy"], float).round(4).tobytes())
                     for o in list(objects) + rs if o.get("kind") not in NOT_SITES))
    if cache is not None and cache.get("sig") == sig:
        X, adj, polys, info = cache["X"], cache["adj"], cache["polys"], dict(cache["info"], lines_ms=0)
    else:
        polys, n_sites, info = lines(sp, list(objects) + rs, foot, fl, sigma_of)
        X, adj = graph(polys)
        info = dict(info, sites=n_sites, vertices=len(X))
        if cache is not None:
            cache.clear()                   # the lattice fit check too: it belongs to the old obstacles
            cache.update(sig=sig, X=X, adj=adj, polys=polys, info=info)
    ch = Chance(sp, objects, foot, fl, parts, sigma_of, readings=list(readings))
    # the lattice over open floor: points where the body can turn on the spot
    lo, cell = ch.lo, sp["cell"]
    span = np.array([sp["nx"], sp["ny"]]) * cell
    gx, gy = np.arange(LATTICE / 2, span[0], LATTICE), np.arange(LATTICE / 2, span[1], LATTICE)
    L = (lo + np.stack(np.meshgrid(gx, gy, indexing="ij"), -1)).reshape(-1, 2)
    # kept with the lines while the obstacles stay the same (the ToF readings change each tick, but
    # a piece into a point the ToF blocks is blocked anyway, checked exactly)
    if cache is not None and cache.get("sig") == sig and "fits" in cache and len(cache["fits"]) == len(L):
        fits = cache["fits"]
    else:
        # only where the body can turn freely (clear at all 8 headings): where it fits at some
        # headings only, obstacles constrain it and the route must follow the equal-chance
        # lines there (lattice pieces cut across the jar / box 1 gap at the wrong heading, 9 Dec)
        lp, _ = ch.rings(L, 8)
        fits = lp.max(1) < 0.5
        if cache is not None:
            cache["fits"] = fits
    li = -np.ones(len(L), int)
    nl = int(fits.sum())
    n = len(X)
    li[fits] = n + np.arange(nl)
    S, T = n + nl, n + nl + 1
    parts_ = [X.reshape(-1, 2), L[fits], start[None], goal[None]]
    Xa = np.vstack(parts_)
    adj = [set(q) for q in adj] + [set() for _ in range(nl + 2)]
    lat = set(range(n, n + nl))
    nyl = len(gy)
    for a_ in np.nonzero(fits)[0]:
        ia, ja = divmod(int(a_), nyl)
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            ib, jb = ia + di, ja + dj
            if 0 <= ib < len(gx) and 0 <= jb < nyl and fits[ib * nyl + jb]:
                u, v = li[a_], li[ib * nyl + jb]
                adj[u].add(v)
                adj[v].add(u)
    if n and nl:        # each lattice point to the line vertices in its own square's neighbourhood
        trl = cKDTree(X)
        for u, q in zip(range(n, n + nl), L[fits]):
            for j in trl.query_ball_point(q, LATTICE * 0.75):
                adj[u].add(j)
                adj[j].add(u)
    tr = cKDTree(Xa[:n + nl])
    for e in (S, T):
        d, ix = tr.query(Xa[e], k=min(CONNECT_K, n + nl), distance_upper_bound=CONNECT_R)
        for dd, j in zip(np.atleast_1d(d), np.atleast_1d(ix)):
            if np.isfinite(dd):
                adj[e].add(int(j))
                adj[int(j)].add(e)
    adj[S].add(T)
    adj[T].add(S)
    se = Search(ch, Xa, start, r_robot, turn_m, free_rad)
    se.offline = {S, T}
    se.free = lat
    if debug is not None:                   # internals, for offline checks
        debug.update(Xa=Xa, adj=adj, se=se, n=n, S=S, T=T)
    # the goal itself: clear at some heading?
    hs = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    gp, _ = ch.at(np.repeat(goal[None], len(hs), 0), hs)
    base = dict(p=p, prior=prior, planner="graph", graph=[np.round(q, 3).tolist() for q in polys], **info)
    if gp.min() > 0.5:
        return dict(base, path=None, status="goal is (probably) occupied")
    h = lambda v: float(np.linalg.norm(Xa[v] - goal))
    best = {(S, -1): 0.0}
    came = {}
    heap = [(h(S), 0.0, S, -1)]
    end = None
    while heap and len(best) < MAX_STATES:
        f_, gc, u, pv = heapq.heappop(heap)
        if gc > best.get((u, pv), np.inf):
            continue
        if u == T:
            end = (u, pv)
            break
        nbrs = [v for v in adj[u] if v != pv]
        if not nbrs:
            continue
        pcs = se.pieces([(u, v) for v in nbrs])
        tns = se.turns([(pv, u, v) for v in nbrs]) if pv >= 0 else \
            [(PL.turn_cost(yaw, se.heading(u, v), turn_m, free_rad), False) for v in nbrs]
        for v, (pc, pb), (tc, tb) in zip(nbrs, pcs, tns):
            if pb or tb:
                continue
            nc = gc + pc + tc
            if nc < best.get((v, u), np.inf):
                best[(v, u)] = nc
                came[(v, u)] = (u, pv)
                heapq.heappush(heap, (nc + h(v), nc, v, u))
    if end is None:
        return dict(base, path=None, expanded=len(best),
                    status="no way through (equal-chance lines and open-floor lattice)")
    st = [end]
    while st[-1] != (S, -1):
        st.append(came[st[-1]])
    route = [s[0] for s in reversed(st)]
    # line points in a gap (the body fits along the line there but not across it) are kept
    # where they are: through a gap the line is the only safe heading, and straightening and
    # sliding had cut the jar / box 1 gap at -95 deg instead (9 Dec). Pinning every point where
    # the body could not spin on the spot held the route to a junction past the gap as well.
    tight = set()
    ks = [k for k in range(1, len(route) - 1) if route[k] < n]
    if ks:
        h = np.array([np.arctan2(*(Xa[route[k + 1]] - Xa[route[k - 1]])[::-1]) for k in ks])
        xy = np.repeat(Xa[[route[k] for k in ks]], 2, 0)
        pp, _ = ch.at(xy, np.stack([h + np.pi / 2, h - np.pi / 2], 1).ravel())
        tight = {route[k] for k, q in zip(ks, pp.reshape(-1, 2)) if q.max() >= 0.5}
    if debug is not None:
        debug["gap"] = sorted(tight)
        debug["route"] = list(route)
    route = _straighten(se, route, yaw, turn_m, free_rad, pinned=tight)
    cost = _route_cost(se, route, yaw, turn_m, free_rad)[0]
    seg = [float(np.linalg.norm(Xa[b_] - Xa[a_])) for a_, b_ in zip(route[:-1], route[1:])]
    on = [w for w, a_, b_ in zip(seg, route[:-1], route[1:]) if a_ < n and b_ < n]
    on_lines = sum(on) / max(sum(seg), 1e-9)
    P = _nudge(ch, Xa[route], yaw, start, r_robot, turn_m, free_rad, fixed=[v in tight for v in route])
    dense = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        m = max(1, int(np.ceil(np.linalg.norm(b - a) / sp["cell"])))
        dense += list(a + (b - a) * ((np.arange(m) + 1) / m)[:, None])
    path = np.asarray(dense)
    length = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    nx, ny, cell = sp["nx"], sp["ny"], sp["cell"]
    unknown = (np.asarray(sp["unknown_h"]).reshape(nx, ny) > 0) | np.asarray(sp["unseen"]).reshape(nx, ny)
    ij = ch._ij(path)
    unk = float(np.mean(unknown[ij[:, 0], ij[:, 1]]))
    h0 = se.heading(route[0], route[1]) if len(route) > 1 else 0.0
    turn = abs(_ang(yaw, h0)) if yaw is not None else 0.0
    judge = lambda xy, yaw_=yaw: route_cost(ch, xy, yaw_, turn_m, free_rad, start, r_robot)
    return dict(base, path=path.tolist(), length=length, cost=float(cost), turn_deg=float(np.degrees(turn)), judge=judge,
                expanded=len(best), vertices_on_route=len(route), plan_ms=round(1000 * (time.perf_counter() - t0)),
                on_lines=round(on_lines, 3),
                status=f"path {length:.2f} m, {100 * on_lines:.0f}% along lines of equal hit chance "
                       f"({len(route) - 2} joints), "
                       f"{100 * unk:.0f}% through unknown space (taken as {100 * prior:.0f}% likely occupied)")


def _route_cost(se, route, yaw, turn_m, free_rad):
    """(cost, blocked, worst chance) of a vertex sequence."""
    pq = list(zip(route, route[1:]))
    tr = [(a, b, c) for a, b, c in zip(route, route[1:], route[2:])]
    pcs, tns = se.pieces(pq), se.turns(tr)
    first = PL.turn_cost(yaw, se.heading(route[0], route[1]), turn_m, free_rad) if len(route) > 1 else 0.0
    cost = first + sum(c for c, _ in pcs) + sum(c for c, _ in tns)
    worst = max([se.pk[k] for k in pq + tr] or [0.0])
    return cost, any(b for _, b in pcs) or any(b for _, b in tns), worst


def _straighten(se, route, yaw, turn_m, free_rad, span=30, pinned=()):
    """Skip vertices where a straight piece is clear, no dearer (turns included), and no riskier
    at its worst than the stretch of line it replaces. Without the last, a shortcut ran 0.8 cm
    past an obstacle where the lines kept their distance (9 Dec): a near miss at 1.3 cm spread
    costs too little against the length it saves."""
    out = [route[0]]
    i = 0
    while i < len(route) - 1:
        nxt = i + 1
        top = min(len(route) - 1, i + span)
        for q in range(i + 1, top):          # never skip a pinned point
            if route[q] in pinned:
                top = q
                break
        for j in range(top, i + 1, -1):
            prev = out[-2] if len(out) >= 2 else None
            new = ([prev] if prev is not None else []) + [route[i], route[j]] + ([route[j + 1]] if j + 1 < len(route) else [])
            old = ([prev] if prev is not None else []) + route[i:j + 1] + ([route[j + 1]] if j + 1 < len(route) else [])
            yw = yaw if prev is None else None
            cn, bn, wn = _route_cost(se, new, yw, turn_m, free_rad)
            if bn:
                continue
            co, _, wo = _route_cost(se, old, yw, turn_m, free_rad)
            if cn <= co + 1e-9 and wn <= wo + 1e-6:
                nxt = j
                break
        out.append(route[nxt])
        i = nxt
    return out


def route_cost(ch, xy, yaw, turn_m, free_rad, start, r_escape):
    """Any route (xy every few cm) on this planner's measure, for the re-plan record
    (PlanLog.note): planner.path_cost's keys. path_cost judges on the 8-heading grid, where the
    jar / box 1 gap is closed, so it kept swapping a route through the gap for the old one."""
    P = np.asarray(xy, float)[:, :2]
    if len(P) < 2:
        return dict(cost=0.0, length=0.0, turn_deg=0.0, max_p=0.0, blocked_at=None)
    keep = cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), SIMPLIFY, False).reshape(-1, 2)
    ids = sorted({int(np.argmin(np.linalg.norm(P - q, axis=1))) for q in keep} | {0, len(P) - 1})
    V = P[ids]
    V = V[np.r_[True, np.linalg.norm(np.diff(V, axis=0), axis=1) > 1e-6]]
    if len(V) < 2:
        return dict(cost=0.0, length=0.0, turn_deg=0.0, max_p=0.0, blocked_at=None)
    se = Search(ch, V, start, r_escape, turn_m, free_rad)
    route = list(range(len(V)))
    cost, blocked, worst = _route_cost(se, route, yaw, turn_m, free_rad)
    at = None
    if blocked:
        for (i, j) in zip(route, route[1:]):
            if se.pc[(i, j)][1]:
                at = ((V[i] + V[j]) / 2).tolist()
                break
        if at is None:
            for (i, j, k) in zip(route, route[1:], route[2:]):
                if se.tc[(i, j, k)][1]:
                    at = V[j].tolist()
                    break
    h0 = se.heading(0, 1)
    return dict(cost=float(cost), length=float(np.sum(np.linalg.norm(np.diff(V, axis=0), axis=1))),
                turn_deg=float(np.degrees(abs(_ang(yaw, h0)))) if yaw is not None else 0.0,
                max_p=float(worst), blocked_at=at)


NUDGE_STEPS = (0.04, 0.02, 0.01)    # bend points slid 4, then 2, then 1 cm: below the lattice's 10 cm


def _local(ch, cands, start, r_escape, turn_m, free_rad):
    """For each candidate (h_in, a, b, c, h_out): turn at a from h_in onto a->b, piece a->b,
    turn at b, piece b->c, turn at c onto h_out (h_in / h_out None: no turn there). One batch
    for all. Returns (cost, blocked, worst map chance) per candidate."""
    XY, TH, G, kind, owner, cen = [], [], [], [], [], []
    g = 0

    def piece(p, q, ci):
        nonlocal g
        L = float(np.linalg.norm(q - p))
        if L < 1e-9:
            return
        n = max(1, int(np.ceil(L / SAMPLE)))
        t = (np.arange(n) + 0.5) / n
        XY.append(p + (q - p) * t[:, None]); TH.append(np.full(n, np.arctan2(q[1] - p[1], q[0] - p[0])))
        G.append(g + np.arange(n)); kind.extend([("p", L / n)] * n); owner.extend([ci] * n); cen.extend(XY[-1]); g += n

    def turn(at_, h0, h1, ci):
        nonlocal g
        if h0 is None or h1 is None:
            return
        d = _ang(h0, h1)
        n = max(1, int(np.ceil(abs(d) / SWEEP_STEP)))
        XY.append(np.repeat(at_[None], n + 1, 0)); TH.append(h0 + d * np.arange(n + 1) / n)
        G.append(np.full(n + 1, g)); kind.append(("t", turn_m * max(0.0, abs(d) - free_rad))); owner.append(ci); cen.append(at_); g += 1

    hd = lambda p, q: float(np.arctan2(q[1] - p[1], q[0] - p[0]))
    for ci, (h_in, a, b, c, h_out) in enumerate(cands):
        turn(a, h_in, hd(a, b), ci); piece(a, b, ci); turn(b, hd(a, b), hd(b, c), ci); piece(b, c, ci)
        turn(c, hd(b, c), h_out, ci)
    pp, pa = ch.at(np.concatenate(XY), np.concatenate(TH), np.concatenate(G), g)
    esc = np.linalg.norm(np.asarray(cen) - start, axis=1) <= r_escape
    out = [[0.0, False, 0.0] for _ in cands]
    for k in range(g):
        ci, (kd, w) = owner[k], kind[k]
        out[ci][0] += w / max(1.0 - min(pa[k], 0.999), 1e-6)
        if not esc[k]:
            out[ci][1] |= bool(pp[k] >= 0.5)
            out[ci][2] = max(out[ci][2], float(pp[k]))
    return [tuple(o) for o in out]


def _nudge(ch, P, yaw, start, r_escape, turn_m, free_rad, passes=2, fixed=None):
    """Slide each bend point (not the start or goal) 4, 2, then 1 cm in 8 directions while that
    makes the route cheaper, blocks nothing, and brings the body no nearer an obstacle than
    before (or stays under NEAR_OK). A* bends only at line vertices and the 10 cm lattice; on
    a 5 cm lattice the route to tonight's goal was 1.60 m against 1.69, but took 40 s."""
    P = np.array(P, float)
    if len(P) < 3:
        return P
    dirs = np.array([[np.cos(a), np.sin(a)] for a in np.arange(8) * np.pi / 4])
    hd = lambda p, q: float(np.arctan2(q[1] - p[1], q[0] - p[0]))
    for _ in range(passes):
        moved = False
        for step in NUDGE_STEPS:
            for k in range(1, len(P) - 1):
                if fixed is not None and fixed[k]:
                    continue
                h_in = yaw if k - 1 == 0 else hd(P[k - 2], P[k - 1])
                h_out = hd(P[k + 1], P[k + 2]) if k + 2 < len(P) else None
                cands = [(h_in, P[k - 1], P[k] + d, P[k + 1], h_out) for d in np.vstack([[0, 0], dirs * step])]
                res = _local(ch, cands, start, r_escape, turn_m, free_rad)
                c0, b0, w0 = res[0]
                best = None
                for d, (c, b, w) in zip(np.vstack([[0, 0], dirs * step])[1:], res[1:]):
                    if not b and c < c0 - 1e-4 and w <= max(w0, NEAR_OK) + 1e-9 and (best is None or c < best[0]):
                        best = (c, d)
                if best is not None:
                    P[k] = P[k] + best[1]
                    moved = True
        if not moved:
            break
    return P

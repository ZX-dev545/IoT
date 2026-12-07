"""Which relative placement of two cameras explains the most of what they see?

Everything the two cameras might agree on is a candidate, on any surface, with no assumption
about the shape of the room:

- corner pairs: every corner of camera 1 with every corner of camera 2 that lies inside the
  epipolar band the current pose uncertainty allows, and looks alike once warped between the
  views (a few partners per corner, not one: the geometry chooses, not the looks);
- edge pairs: line segments that overlap each other's epipolar bands (edges.py);
- vanishing points: groups of segments in one picture that meet in a point (parallel in the
  world, in any direction at all).

A guess is a placement of camera 2 relative to camera 1 (rotation, and direction of the
baseline; its length stays as the robot/sheet set it). Guesses start from the current
placement, random nudges of it within its uncertainty, and rotations that pair two vanishing
points across the views; each settles onto the corner pairs that agree with it (_settle). Each guess is
scored by how many candidates it explains: a corner pair whose points sit within the noise
of each other's epipolar lines and in front of both cameras; an edge pair that still overlaps
under it and lies in front of both; a vanishing point of camera 1 that it turns onto one of
camera 2's. Wrong pairs agree with nothing in particular, so they don't pile up behind one
guess; right ones do.

The best guess is refined on its explained corners, and the corners are searched again in
its narrow band (more pairs, scored again). If the runner-up (a guess that explains a
largely different set) comes close, the result is marked ambiguous and nothing is used.
"""
import cv2
import numpy as np

from .edges import match_and_triangulate, side_colours, _band_interval
from .geometry import Camera, skew

CORNER_PX = 1.0       # corner position noise (px)
SEG_PX = 0.7          # segment endpoint noise (px)


# ----------------------------------------------------------------- candidates

def corners(g, n=600):
    p = cv2.goodFeaturesToTrack(g, n, 0.01, 6, blockSize=5)
    if p is None:
        return np.zeros((0, 2))
    p = np.ascontiguousarray(p.reshape(-1, 1, 2).astype(np.float32))
    cv2.cornerSubPix(g, p, (4, 4), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.03))
    return p.reshape(-1, 2).astype(float)


def _epi_dist(F, x1, x2):
    """Distance (px) of x2 from the epipolar line of x1, all pairs: (n1, n2)."""
    l = np.c_[x1, np.ones(len(x1))] @ F.T                 # lines in image 2
    l /= np.linalg.norm(l[:, :2], axis=1, keepdims=True)
    return np.abs(l @ np.c_[x2, np.ones(len(x2))].T)


def _warp_ncc(c1, c2, g1, g2, p1, p2, r=7):
    """Looks-alike score of each pair (p1[k], p2[k]): camera 1's patch round p1 carried into
    camera 2 through a small plane at the pair's 3D point, best over three plane directions
    (horizontal, vertical facing camera 1, vertical facing camera 2), NCC."""
    n = len(p1)
    if n == 0:
        return np.zeros(0)
    X = _triangulate(c1, c2, p1, p2)
    off = np.mgrid[-r:r + 1, -r:r + 1][::-1].reshape(2, -1).T.astype(float)
    m = len(off)
    uv1 = (p1[:, None, :] + off[None]).reshape(-1, 2).astype(np.float32)
    a = _sample(g1, uv1, m)
    a -= a.mean(1, keepdims=True)
    na = np.linalg.norm(a, axis=1) + 1e-6
    rays = c1.ray(uv1.astype(float)).reshape(n, m, 3)
    C1 = c1.centre
    best = np.full(n, -1.0)
    for kind in range(3):
        if kind == 0:
            N = np.tile([0.0, 0.0, 1.0], (n, 1))
        else:
            d = (C1 if kind == 1 else c2.centre) - X
            d[:, 2] = 0
            N = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
        den = np.einsum("nmk,nk->nm", rays, N)
        s = np.einsum("nk,nk->n", X - C1, N)[:, None] / np.where(np.abs(den) < 1e-9, 1e-9, den)
        P = C1 + rays * s[..., None]
        uv2, z = c2.project(P.reshape(-1, 3))
        b = _sample(g2, uv2, m)
        b -= b.mean(1, keepdims=True)
        sc = (a * b).sum(1) / (na * (np.linalg.norm(b, axis=1) + 1e-6))
        sc[(s <= 0).any(1) | (z.reshape(n, m) <= 0).any(1)] = -1
        best = np.maximum(best, sc)
    return best


def _sample(g, uv, m):
    """Bilinear samples of g at uv (n*m, 2), as (n, m); in chunks (remap maps < 32767 rows)."""
    uv = np.asarray(uv, np.float32).reshape(-1, m, 2)
    out = []
    for a in range(0, len(uv), 30000):
        c = uv[a:a + 30000]
        out.append(cv2.remap(g, c[..., 0], c[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    return np.concatenate(out).astype(float) if out else np.zeros((0, m))


def _triangulate(c1, c2, p1, p2):
    X = cv2.triangulatePoints(c1.P, c2.P, np.asarray(p1, float).T, np.asarray(p2, float).T)
    return (X[:3] / X[3]).T


def corner_candidates(c1, c2, g1, g2, band, per_corner=2, min_ncc=0.6):
    """Corner pairs within the band, each corner of camera 1 keeping its `per_corner` most
    alike partners (warped NCC above min_ncc). Returns p1 (n1,2), p2 (n2,2), i, j, ncc."""
    p1, p2 = corners(g1), corners(g2)
    if not len(p1) or not len(p2):
        return p1, p2, np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    from .geometry import fundamental
    D = _epi_dist(fundamental(c1, c2), p1, p2)
    i, j = np.nonzero(D < band)
    ncc = _warp_ncc(c1, c2, g1, g2, p1[i], p2[j])
    ok = ncc > min_ncc
    i, j, ncc = i[ok], j[ok], ncc[ok]
    keep = np.zeros(len(i), bool)
    for a in np.unique(i):
        k = np.nonzero(i == a)[0]
        keep[k[np.argsort(-ncc[k])[:per_corner]]] = True
    return p1, p2, i[keep], j[keep], ncc[keep]


def vanishing_points(segs, K, most=4, min_support=3, top=60):
    """Groups of segments that meet in one point (parallel in the world, any direction).
    Returns list of (h, sigma, member indices): h the direction in camera coordinates (unit),
    sigma its angular noise (rad). A point is only accepted where the test is meaningful: far
    from every supporter (otherwise any line through the segment 'points at' it)."""
    if len(segs) < min_support:
        return []
    L = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
    Ki = np.linalg.inv(K)
    a = np.c_[segs[:, 0], np.ones(len(segs))] @ Ki.T
    b = np.c_[segs[:, 1], np.ones(len(segs))] @ Ki.T
    n = np.cross(a, b)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    sig = 2 * SEG_PX / L                                 # normal noise (rad)
    mid = segs.mean(1)
    free = np.ones(len(segs), bool)
    out = []
    for _ in range(most):
        cand = np.nonzero(free)[0]
        cand = cand[np.argsort(-L[cand])][:top]
        best, best_sc = None, 0.0
        for x in range(len(cand)):
            for y in range(x + 1, len(cand)):
                h = np.cross(n[cand[x]], n[cand[y]])
                if np.linalg.norm(h) < 1e-6:
                    continue
                h /= np.linalg.norm(h)
                sup = free & (np.abs(n @ h) < 3 * sig)
                if abs(h[2]) > 1e-6:                     # a finite point in the image: keep away from it
                    v = (K @ h)[:2] / (K @ h)[2]
                    sup &= np.linalg.norm(mid - v, axis=1) > 2 * L
                sc = L[sup].sum()
                if sup.sum() >= min_support and sc > best_sc:
                    best, best_sc = (h, sup), sc
        if best is None:
            break
        h, sup = best
        # refit on its members: smallest singular vector of their normals
        w = 1 / sig[sup]
        h = np.linalg.svd(n[sup] * w[:, None])[2][-1]
        out.append((h, float(np.sqrt(1 / (w ** 2).sum())) * 2, np.nonzero(sup)[0]))
        free &= ~sup
    return out


# ----------------------------------------------------------------- guesses

def _rel(c1, c2):
    R = c2.R @ c1.R.T
    t = c2.t - R @ c1.t
    return R, t


def _cam2(c1, c2, R, tdir):
    """Camera 2 under a guess: rotation R relative to camera 1, baseline along tdir with the
    current length."""
    _, t0 = _rel(c1, c2)
    t = tdir / np.linalg.norm(tdir) * np.linalg.norm(t0)
    R2 = R @ c1.R
    return Camera(c2.name, c2.K, np.zeros(5), c2.size, R2, t + R @ c1.t)


def _angle(Ra, Rb):
    return np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))


def _sampson_px(R, t, x1, x2, f):
    """Sampson distance in pixels for normalised points x1, x2 (n,3) under E = [t]x R."""
    E = skew(t) @ R
    Ex1 = x1 @ E.T
    Etx2 = x2 @ E
    num = np.einsum("ij,ij->i", x2, Ex1) ** 2
    den = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-18)) * f


def _cheiral(R, t, x1, x2):
    """Both depths positive for the triangulated points (normalised coordinates)."""
    # depth along ray 1 (s1) and ray 2 (s2) from s2 x2 = s1 R x1 + t
    Rx1 = x1 @ R.T
    A = np.stack([Rx1, -x2], axis=2)                       # (n,3,2)
    AtA = np.einsum("nki,nkj->nij", A, A)
    Atb = np.einsum("nki,k->ni", A, -t)
    det = AtA[:, 0, 0] * AtA[:, 1, 1] - AtA[:, 0, 1] ** 2
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    s1 = (AtA[:, 1, 1] * Atb[:, 0] - AtA[:, 0, 1] * Atb[:, 1]) / det
    s2 = (AtA[:, 0, 0] * Atb[:, 1] - AtA[:, 0, 1] * Atb[:, 0]) / det
    return (s1 > 0) & (s2 > 0)


def _unique_inliers(ok, i, j, ncc):
    """At most one partner per corner on either side (the most alike), among ok pairs."""
    idx = np.nonzero(ok)[0]
    idx = idx[np.argsort(-ncc[idx])]
    u1, u2, keep = set(), set(), []
    for k in idx:
        if i[k] in u1 or j[k] in u2:
            continue
        u1.add(i[k]); u2.add(j[k]); keep.append(k)
    return np.array(keep, int)


def consensus(c1, c2, g1, g2, sig1, sig2, lo=None, hi=None, n_starts=30, seed=0, log=None, log_starts=None, fixed=None,
              points="junctions"):
    """See the module docstring. sig1, sig2: (position m, angle rad) of each camera's pose, or
    None. Returns a dict (see the end)."""
    rng = np.random.default_rng(seed)
    f = (c1.K[0, 0] + c2.K[0, 0]) / 2
    R0, t0 = _rel(c1, c2)
    base = np.linalg.norm(t0)
    sa = np.hypot(*(s[1] if s is not None else 0.0 for s in (sig1, sig2)))
    sp = np.hypot(*(s[0] if s is not None else 0.0 for s in (sig1, sig2)))
    max_rot = 3 * sa + np.radians(1.0)                 # guesses must stay within the uncertainty
    max_dir = 3 * sp / max(base, 0.1) + 3 * sa + np.radians(1.0)
    mid = None if lo is None else np.r_[(np.asarray(lo[:2]) + np.asarray(hi[:2])) / 2, 0.0]
    dist = [max(np.linalg.norm(c.centre - (mid if mid is not None else c.centre + c.R[2])), 0.3) for c in (c1, c2)]
    band = 3 * np.sqrt(2 * CORNER_PX ** 2 + sum((f * (s[1] + s[0] / d)) ** 2 for s, d in
                                                ((sig1, dist[0]), (sig2, dist[1])) if s is not None))
    thr = 3 * np.sqrt(2) * CORNER_PX                   # explained: within 3 sigma of the epipolar line

    from . import junctions as JN
    from .geometry import fundamental
    if points == "junctions":
        # points where edges meet, matched with their edges (junctions.py)
        js1, cut1 = JN.segments(g1)
        js2, cut2 = JN.segments(g2)
        J1, J2 = JN.find(js1, cut1, g1), JN.find(js2, cut2, g2)
        ci, cj, ncc, arm_pairs = JN.candidates(fundamental(c1, c2), J1, J2, js1, cut1, js2, cut2, band,
                                               slack_px=band)
        p1 = np.array([j["p"] for j in J1]).reshape(-1, 2)
        p2 = np.array([j["p"] for j in J2]).reshape(-1, 2)
    else:
        p1, p2, ci, cj, ncc = corner_candidates(c1, c2, g1, g2, band)
    n_found = len(ci)
    if fixed is not None and len(fixed[0]):
        # pairs known without matching (the sheet's identified corners): one candidate each
        a, b = len(p1), len(p2)
        p1, p2 = np.r_[p1, fixed[0]], np.r_[p2, fixed[1]]
        ci = np.r_[ci, a + np.arange(len(fixed[0]))]
        cj = np.r_[cj, b + np.arange(len(fixed[1]))]
        ncc = np.r_[ncc, np.full(len(fixed[0]), 2.0)]
    Ki1, Ki2 = np.linalg.inv(c1.K), np.linalg.inv(c2.K)
    x1 = np.c_[p1, np.ones(len(p1))] @ Ki1.T
    x2 = np.c_[p2, np.ones(len(p2))] @ Ki2.T
    X1, X2 = x1[ci], x2[cj]

    from . import cornerfilters as cf
    segs1, segs2 = cf.segments(g1, 25), cf.segments(g2, 25)
    vp1, vp2 = vanishing_points(segs1, c1.K), vanishing_points(segs2, c2.K)

    def point_score(R, t):
        if not len(ci):
            return np.zeros(0, int)
        ok = (_sampson_px(R, t, X1, X2, f) < thr) & _cheiral(R, t, X1, X2)
        return _unique_inliers(ok, ci, cj, ncc)

    def vp_score(R):
        hits = []
        for a, (h1, s1, _) in enumerate(vp1):
            g = R @ h1
            for b, (h2, s2, _) in enumerate(vp2):
                if np.arccos(min(1.0, abs(g @ h2))) < 3 * np.hypot(s1, s2) + np.radians(0.3):
                    hits.append((a, b))
                    break
        return hits

    # --- guesses. A guess built from five random pairs needs all five right, and with a few
    # partners per corner that almost never happens (6 Dec 2026: 1280 essential matrices, none
    # within the uncertainty). Instead each guess starts somewhere the uncertainty allows (the
    # current placement, random nudges of it, rotations that pair up vanishing points) and
    # settles: every corner takes its partner closest to agreeing, the placement is refitted
    # to them with a robust loss, and the tolerance narrows from the band to the noise. Where
    # it settles is the guess; different starts settle on different explanations.
    starts = [(R0, t0 / base, "current")]
    for _ in range(n_starts):
        dR = cv2.Rodrigues(rng.normal(0, max(sa, np.radians(0.5)), 3))[0]
        dt = t0 / base + rng.normal(0, max_dir / 3, 3)
        starts.append((dR @ R0, dt / np.linalg.norm(dt), "nudged"))
    for a in range(len(vp1)):
        for b in range(a + 1, len(vp1)):
            for c in range(len(vp2)):
                for d in range(len(vp2)):
                    if c == d:
                        continue
                    for sa_ in (1, -1):
                        for sb_ in (1, -1):
                            A = np.stack([vp1[a][0], vp1[b][0]])
                            B = np.stack([sa_ * vp2[c][0], sb_ * vp2[d][0]])
                            A3 = np.vstack([A, np.cross(*A)])     # rotation taking A to B (Kabsch)
                            B3 = np.vstack([B, np.cross(*B)])
                            U, _, Vt = np.linalg.svd(B3.T @ A3)
                            R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
                            if _angle(R, R0) < max_rot:
                                starts.append((R, t0 / base, "vanishing points"))
    guesses = [starts[0]]
    if len(ci) >= 6:
        for R, t, src in starts:
            R, t = _settle(R, t, X1, X2, ci, f, band, thr,
                           prior=(R0, t0 / base, max(sa, np.radians(0.3)), max(max_dir / 3, np.radians(0.5))))
            if log_starts:
                log_starts.append((src, np.degrees(_angle(R, R0)), np.degrees(np.arccos(np.clip(t @ t0 / base, -1, 1))),
                                   len(point_score(R, t))))
            if _angle(R, R0) < max_rot and np.arccos(np.clip(t @ t0 / base, -1, 1)) < max_dir:
                guesses.append((R, t, src))

    # --- score: points first (cheap), then lines and vanishing points for the leaders
    scored = []
    for R, t, src in guesses:
        inl = point_score(R, t)
        scored.append([len(inl), R, t, src, inl])
    scored.sort(key=lambda s: -s[0])

    def full(R, t):
        inl = point_score(R, t)
        vps = vp_score(R)
        lines = []
        if points != "junctions" and lo is not None and len(segs1) and len(segs2):
            c2g = _cam2(c1, c2, R, t)
            lines = match_and_triangulate(c1, segs1[:120], c2g, segs2[:120], lo, hi,
                                          side_colours(g1, segs1[:120]), side_colours(g2, segs2[:120]),
                                          return_pairs=True)
        return inl, vps, lines

    leaders, seen = [], []
    for s in scored:
        if len(leaders) >= 6:
            break
        key = set(s[4][s[4] < n_found].tolist())          # its matched corners (not the sheet's)
        if any(len(key & o) > 0.5 * max(len(key), 1) for o in seen):
            continue                                       # same explanation as one already taken
        seen.append(key)
        inl, vps, lines = full(s[1], s[2])
        R, t = _refine(s[1], s[2], X1[inl], X2[inl], scale=thr / f)
        inl, vps, lines = full(R, t)
        leaders.append(dict(R=R, t=t, src=s[3], inl=inl, vps=vps, lines=lines,
                            score=len(inl) + len(vps) + len(lines)))
    if not leaders:
        return None
    leaders.sort(key=lambda d: -d["score"])
    best = leaders[0]
    # runner-up: the best guess explaining a largely different set of corners
    # (compared on the matched corners only: every guess explains the sheet's, which can't
    # tell them apart, 6 Dec 2026: sheet corners fit placements 5 deg apart to 0.5 and 1.5 px)
    found_set = lambda d: set(d["inl"][d["inl"] < n_found].tolist())
    bk = found_set(best)
    rival = next((d for d in leaders[1:] if len(found_set(d) & bk) < 0.5 * max(len(bk), 1)), None)
    ambiguous = rival is not None and rival["score"] > 0.8 * best["score"]

    # all candidate pairs a naive matcher would take (each corner's most alike partner), for
    # showing which ones the winner rejects
    edges = []
    if points == "junctions" and len(best["inl"]):
        # the winner's junction pairs, their arms paired again under its placement with only
        # the noise as slack (pairs left with under two paired arms are dropped), and the
        # edges between them
        c2g = _cam2(c1, c2, best["R"], best["t"])
        Fw = fundamental(c1, c2g)
        A1 = [JN._arms(j, js1, cut1) for j in J1]
        A2 = [JN._arms(j, js2, cut2) for j in J2]
        good, arms = [], []
        for k in np.sort(best["inl"]):                     # sorted: same order as `found` below
            if k >= n_found:
                continue
            m = JN.match_arms(Fw, A1[ci[k]], A2[cj[k]], p1[ci[k]], p2[cj[k]], 2 * thr)
            if len(m) < 2:
                continue
            # nothing the cameras see is under the floor (z = 0 is the floor by definition of
            # the world frame; 7 Dec 2026 a kept pair put an edge 0.87 m below it)
            from .geometry import triangulate_points
            if triangulate_points(c1, p1[ci[k]][None], c2g, p2[cj[k]][None])[0][2] < -3 * max(sp, 0.01):
                continue
            good.append(k); arms.append(m)
        best["inl"] = np.array([k for k in best["inl"] if k >= n_found or k in good], int)
        if good:
            from .geometry import triangulate_points
            g_ = np.array(good)
            Xp = triangulate_points(c1, p1[ci[g_]], c2g, p2[cj[g_]])
            edges = JN.edges_between(c1, c2g, J1, J2, js1, cut1, js2, cut2,
                                     [(ci[k], cj[k]) for k in good], arms, Xp)
            # e["ends"] index `good`, which is in the same order as the kept points (sel(found))
    naive = _unique_inliers(np.r_[np.ones(n_found, bool), np.zeros(len(ci) - n_found, bool)], ci, cj, ncc)
    found = np.sort(best["inl"][best["inl"] < n_found])   # matched points, not the sheet's
    kept = set(best["inl"].tolist())
    rej = np.array([k for k in naive if k not in kept], int)
    sel = lambda ks: (p1[ci[ks]], p2[cj[ks]]) if len(ks) else (np.zeros((0, 2)), np.zeros((0, 2)))
    # edge pairs the current placement would take, and whether the winner keeps them
    line_pairs = []
    if lo is not None and len(segs1) and len(segs2):
        cur = match_and_triangulate(c1, segs1[:120], c2, segs2[:120], lo, hi,
                                    side_colours(g1, segs1[:120]), side_colours(g2, segs2[:120]), return_pairs=True)
        won = {(a, b) for a, b, _ in best["lines"]}
        line_pairs = [(segs1[a], segs2[b], (a, b) in won) for a, b, _ in cur]
        line_pairs += [(segs1[a], segs2[b], True) for a, b in won if (a, b) not in {(x, y) for x, y, _ in cur}]
    res = dict(R=best["R"], t=best["t"], src=best["src"], score=best["score"],
               n_points=len(best["inl"]), n_lines=len(best["lines"]), n_vps=len(best["vps"]),
               rival=None if rival is None else rival["score"], ambiguous=bool(ambiguous),
               kept=sel(found), rejected=sel(rej),
               n_fixed=int(len(ci) - n_found), n_fixed_kept=int((best["inl"] >= n_found).sum()),
               sheet_kept=sel(np.sort(best["inl"][best["inl"] >= n_found])), line_pairs=line_pairs,
               vps=[(vp1[a][0], vp2[b][0]) for a, b in best["vps"]],
               n_candidates=int(len(ci)), n_guesses=len(guesses), band=float(band), edges=edges,
               points=points,
               moved_deg=float(np.degrees(_angle(best["R"], R0))),
               turned_baseline_deg=float(np.degrees(np.arccos(np.clip(best["t"] @ t0 / base, -1, 1)))))
    if log:
        log(f"[consensus] {c1.name}-{c2.name}: best ({res['src']}) explains {res['n_points']} corner pairs, "
            f"(of them sheet {res['n_fixed_kept']}/{res['n_fixed']}), {len(edges)} edges between them, {res['n_lines']} edge pairs, {res['n_vps']} vanishing points; runner-up {res['rival']}"
            f"{' AMBIGUOUS' if ambiguous else ''}; {res['n_candidates']} candidates, {res['n_guesses']} guesses, "
            f"band {band:.0f} px; moves the placement {res['moved_deg']:.2f} deg")
    return res


def _settle(R, t, X1, X2, ci, f, band, thr, prior=None):
    """From a start (R, t), let each corner of camera 1 take its candidate partner closest to
    agreeing, refit, and narrow the tolerance from the band down to the noise."""
    scale = band / 3
    while True:
        e = _sampson_px(R, t, X1, X2, f)
        order = np.lexsort((e, ci))                      # per corner, its closest partner first
        first = order[np.r_[True, ci[order][1:] != ci[order][:-1]]]
        R, t = _refine(R, t, X1[first], X2[first], scale=scale / f, prior=prior)
        if scale <= thr:
            return R, t
        scale = max(thr, scale / 2.5)


def _refine(R, t, x1, x2, scale=2e-3, prior=None):
    """Gauss-Newton on the epipolar (Sampson) error over the explained pairs: rotation by a
    small-angle update, baseline direction on the sphere."""
    if len(x1) < 6:
        return R, t
    from scipy.optimize import least_squares

    def unpack(p):
        Rw = cv2.Rodrigues(p[:3])[0] @ R
        b = np.cross(t, [1, 0, 0]) if abs(t[0]) < 0.9 else np.cross(t, [0, 1, 0])
        b /= np.linalg.norm(b)
        c = np.cross(t, b)
        tw = t + p[3] * b + p[4] * c
        return Rw, tw / np.linalg.norm(tw)

    def res(p):
        Rw, tw = unpack(p)
        r = _sampson_px(Rw, tw, x1, x2, 1.0) / scale
        if prior is None:
            return r
        R0, t0, sa, sd = prior                             # the current placement and its uncertainty
        dr = cv2.Rodrigues(Rw @ R0.T)[0].ravel() / sa
        dd = np.arccos(np.clip(tw @ t0, -1, 1)) / sd
        return np.r_[r, dr, dd]

    sol = least_squares(res, np.zeros(5), loss="cauchy", f_scale=1.0, max_nfev=30)
    return unpack(sol.x)


def sheet_pairs(s1, s2, c1, c2):
    """The sheet's corners identified in both pictures (sheet.py fits), as pairs. Each fit
    has a 180 deg twin (px_alt); the combination that agrees with the current placement is
    taken (the other is ~18 px off on 6 Dec 2026, against 0.5 px)."""
    if s1 is None or s2 is None:
        return None
    ia = {tuple(x): k for k, x in enumerate(np.asarray(s1["ij"]).tolist())}
    pr = [(ia[tuple(x)], k) for k, x in enumerate(np.asarray(s2["ij"]).tolist()) if tuple(x) in ia]
    if len(pr) < 4:
        return None
    a, b = np.array(pr).T
    R, t = _rel(c1, c2)
    best = None
    for fa in ("px", "px_alt"):
        for fb in ("px", "px_alt"):
            u1, u2 = np.asarray(s1[fa])[a], np.asarray(s2[fb])[b]
            x1 = np.c_[u1, np.ones(len(u1))] @ np.linalg.inv(c1.K).T
            x2 = np.c_[u2, np.ones(len(u2))] @ np.linalg.inv(c2.K).T
            e = np.median(_sampson_px(R, t, x1, x2, c1.K[0, 0]))
            if best is None or e < best[0]:
                best = (e, u1, u2)
    return best[1], best[2]

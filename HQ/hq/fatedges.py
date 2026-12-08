"""Fat edges, and how high each edge is (8 Dec 2026).

Floorboard grain, radiator fins, bed folds, a skirting board's top and bottom: in one picture,
bands of short parallel edges a few pixels apart. They are real edges of small bodies, not
noise, but one by one they are too short to end anywhere or to match between the cameras.
Clustered, a band is one edge with a width: longer, and it ends where the band ends.

Whether it stands up or lies on the floor is then for the cameras to say, not a rule: each
edge (fat or thin) is matched to the other camera's along the epipolar lines and triangulated
as the meeting of the two planes through each camera and its image line. Its height says what
it is: ~0 is painted or lying on the floor (a sheet, a shadow, a floorboard), anything higher
stands up.

bands(): greedy clustering of parallel segments, closest first, a band never wider than
max_width (so a field of fabric folds becomes several bands, not one 200 px blob).
heights(): one-to-one matching by mutual epipolar coverage and the same brightness step
across the edge in both pictures (same_face), triangulation, and the height
at both ends of the part both cameras see. An edge whose best and second-best partners
cover it about equally well but put it at different heights is left unknown.
"""
import numpy as np

from .geometry import fundamental
from . import junctions as JN


def _canon(u):
    """Undirected directions with a fixed sign (x >= 0, or y > 0 when x = 0)."""
    flip = (u[:, 0] < 0) | ((np.abs(u[:, 0]) < 1e-9) & (u[:, 1] < 0))
    return np.where(flip[:, None], -u, u)


def _fit(segs, idx):
    """A cluster's centre line: length-weighted direction and offset; extent over all ends;
    width = spread of the members' ends across it."""
    s = segs[idx]
    d = s[:, 1] - s[:, 0]
    L = np.linalg.norm(d, axis=1)
    u = _canon(d / L[:, None])
    m = (L[:, None] * u).sum(0)
    m /= np.linalg.norm(m)
    n = np.array([-m[1], m[0]])
    mid = (s[:, 0] + s[:, 1]) / 2
    c = (L[:, None] * mid).sum(0) / L.sum()
    pts = s.reshape(-1, 2)
    t = (pts - c) @ m
    o = (pts - c) @ n
    off = (L * ((mid - c) @ n)).sum() / L.sum()
    base = c + off * n
    seg = np.array([base + t.min() * m, base + t.max() * m])
    return seg, float(o.max() - o.min()), float(np.degrees(np.arccos(np.clip(np.min(np.abs(u @ m)), -1, 1))))


def bands(segs, ang_deg=6.0, max_width=14.0, gap_px=20.0):
    """Cluster parallel neighbours. Returns (edges (m, 2, 2), width (m,), members [list]):
    every band of two or more segments as its centre line, then every segment left alone."""
    segs = np.asarray(segs, float).reshape(-1, 2, 2)
    n = len(segs)
    if n == 0:
        return np.zeros((0, 2, 2)), np.zeros(0), []
    a, b = segs[:, 0], segs[:, 1]
    d = b - a
    L = np.linalg.norm(d, axis=1)
    u = _canon(d / np.maximum(L, 1e-9)[:, None])
    nrm = np.stack([-u[:, 1], u[:, 0]], 1)
    mid = (a + b) / 2
    par = np.abs(u @ u.T) > np.cos(np.radians(ang_deg))
    off = np.abs(((mid[None] - mid[:, None]) * nrm[:, None]).sum(-1))        # j's middle from i's line
    t0 = ((a[None] - mid[:, None]) * u[:, None]).sum(-1)
    t1 = ((b[None] - mid[:, None]) * u[:, None]).sum(-1)
    lo_j, hi_j = np.minimum(t0, t1), np.maximum(t0, t1)
    gap = np.maximum(lo_j - L[:, None] / 2, -L[:, None] / 2 - hi_j)          # along i's line
    ok = np.triu(par & (off < max_width) & (gap < gap_px), 1)
    I, J = np.nonzero(ok)
    order = np.argsort(off[I, J])
    cl = {i: [i] for i in range(n)}
    of = list(range(n))
    for k in order:
        ci, cj = of[I[k]], of[J[k]]
        if ci == cj:
            continue
        idx = cl[ci] + cl[cj]
        _, w, spread = _fit(segs, idx)
        if w > max_width or spread > ang_deg:
            continue
        cl[ci] = idx
        for x in cl.pop(cj):
            of[x] = ci
    E, W, M = [], [], []
    for idx in cl.values():
        if len(idx) > 1:
            seg, w, _ = _fit(segs, idx)
            E.append(seg); W.append(w); M.append(sorted(idx))
    for idx in cl.values():
        if len(idx) == 1:
            E.append(segs[idx[0]]); W.append(0.0); M.append(idx)
    return np.array(E).reshape(-1, 2, 2), np.array(W), M


def _plane(cam, s):
    p = cam.line_plane(s[0], s[1])
    return p / np.linalg.norm(p[:3])


def _hit(cam, uv, plane):
    """Rays from cam through pixels uv meet the plane: (k, 3), NaN where they don't (ahead)."""
    r = cam.ray(np.asarray(uv, float).reshape(-1, 2))
    C = cam.centre
    den = r @ plane[:3]
    lam = -(plane[:3] @ C + plane[3]) / np.where(np.abs(den) < 1e-12, np.nan, den)
    X = C + lam[:, None] * r
    X[~(lam > 0)] = np.nan
    return X


def triangulate(c1, s1, c2, s2, min_deg=4.0):
    """3D segment of an edge seen as s1 in camera 1 and s2 in camera 2: the meeting line of the
    two back-projected planes, over the part both cameras see. None when the planes meet at
    under min_deg (the edge runs along the epipolar lines: depth unknown) or don't overlap."""
    p1, p2 = _plane(c1, s1), _plane(c2, s2)
    ang = np.degrees(np.arccos(np.clip(abs(p1[:3] @ p2[:3]), -1, 1)))
    if ang < min_deg:
        return None
    A = _hit(c1, s1, p2)
    B = _hit(c2, s2, p1)
    if np.isnan(A).any() or np.isnan(B).any():
        return None
    d = A[1] - A[0]
    Ld = np.linalg.norm(d)
    if Ld < 1e-6:
        return None
    d /= Ld
    ta = np.sort((A - A[0]) @ d)
    tb = np.sort((B - A[0]) @ d)
    lo, hi = max(ta[0], tb[0]), min(ta[1], tb[1])
    if hi <= lo:
        return None
    return np.array([A[0] + lo * d, A[0] + hi * d])


def _sides(g, P, Q, off=3.0, n=9):
    """Mean brightness just left and right of image segment P->Q (left = +normal of P->Q)."""
    d = Q - P
    L = np.linalg.norm(d)
    if L < 1:
        return None
    nr = np.array([-d[1], d[0]]) / L
    pts = P + np.linspace(0.15, 0.85, n)[:, None] * d
    h, w = g.shape[:2]

    def at(q):
        return g[np.clip(np.round(q[:, 1]).astype(int), 0, h - 1), np.clip(np.round(q[:, 0]).astype(int), 0, w - 1)].astype(float)
    return float(np.median(at(pts + off * nr))), float(np.median(at(pts - off * nr)))


def same_face(c1, c2, g1, g2, X, min_step=4.0):
    """Do both pictures show the same brightness step across the 3D edge X (2, 3)? The edge is
    projected into each picture in the same direction (X[0] -> X[1]), so a face on its left in
    one picture is on its left in the other, for cameras on the same side of it. The step
    must have the same sign, and neither may be under min_step grey levels."""
    a = []
    for c, g in ((c1, g1), (c2, g2)):
        uv, z = c.project(X)
        if np.any(z <= 0):
            return False
        sd = _sides(g, uv[0], uv[1])
        if sd is None:
            return False
        a.append(sd[0] - sd[1])
    return abs(a[0]) >= min_step and abs(a[1]) >= min_step and np.sign(a[0]) == np.sign(a[1])


def heights(c1, c2, E1, E2, lo, hi, min_len=25.0, min_cover=0.6, margin=0.5, ambiguous_m=0.03, g1=None, g2=None):
    """Match edges (fat or thin) between the cameras and triangulate them. E1, E2: (m, 2, 2).
    Returns a list of dict(i, j, X (2, 3), z (2,), cover) for matched edges, and the indices of
    camera-1 edges left ambiguous. Only edges at least min_len px long in both views; a match
    must cover at least min_cover of each edge (both ways, along the epipolar lines) and lie
    within the working volume widened by margin."""
    E1 = np.asarray(E1, float).reshape(-1, 2, 2)
    E2 = np.asarray(E2, float).reshape(-1, 2, 2)
    i1 = np.nonzero(np.linalg.norm(E1[:, 1] - E1[:, 0], axis=1) >= min_len)[0]
    i2 = np.nonzero(np.linalg.norm(E2[:, 1] - E2[:, 0], axis=1) >= min_len)[0]
    if not len(i1) or not len(i2):
        return [], []
    F = fundamental(c1, c2)
    I, J = np.meshgrid(i1, i2, indexing="ij")
    I, J = I.ravel(), J.ravel()
    o = np.zeros(len(I), bool)
    c12 = JN.cover_batch(F, E1[I, 0], E1[I, 1], o, E2[J, 0], E2[J, 1], 3.0)
    c21 = JN.cover_batch(F.T, E2[J, 0], E2[J, 1], o, E1[I, 0], E1[I, 1], 3.0)
    # each must cover most of the other. (Asking only that the shorter lie within the longer,
    # since one camera often sees a longer stretch, left 22 of 40 edges ambiguous on the 8 Dec
    # frames, against 3 of 35: parallel floorboards all fit inside each other.)
    c = np.fmin(c12, c21)
    keep = c >= min_cover
    lo_ = np.r_[np.asarray(lo, float)[:2] - margin, -0.15]
    hi_ = np.r_[np.asarray(hi, float)[:2] + margin, max(float(hi[2]), 0.3) + 0.3]
    cand = []
    for k in np.nonzero(keep)[0]:
        X = triangulate(c1, E1[I[k]], c2, E2[J[k]])
        if X is None or not np.all((X >= lo_) & (X <= hi_)):
            continue
        if g1 is not None and not same_face(c1, c2, g1, g2, X):
            continue
        cand.append((float(c[k]), int(I[k]), int(J[k]), X))
    cand.sort(key=lambda r: -r[0])
    best1, best2 = {}, {}
    for r in cand:
        best1.setdefault(r[1], []).append(r)
        best2.setdefault(r[2], []).append(r)
    out, amb = [], []
    for i, rs in best1.items():
        top = rs[0]
        if best2[top[2]][0] is not top:                       # not each other's best
            continue
        if len(rs) > 1 and rs[1][0] > top[0] - 0.1 and np.abs(rs[1][3][:, 2] - top[3][:, 2]).max() > ambiguous_m:
            amb.append(i)                                     # two partners fit as well, at different heights
            continue
        out.append(dict(i=i, j=top[2], X=top[3], z=top[3][:, 2], cover=top[0]))
    return out, amb

"""Ways to reject false corner matches between two views, each usable on its own.

A candidate is a pair (corner i in view 1, corner j in view 2) that already passed the
epipolar test and triangulates inside the working volume. Most candidates are false:
every epipolar line crosses many floor-texture corners. Each filter below returns a
bool array (keep) over the candidates, so they can be measured alone or chained.
tests/corner_filters_sim.py measures what each one buys and costs.

Filters (cheapest first, roughly):
- floor:   both pixels must be non-floor in the per-pixel floor residual (parallax.py).
           A floor corner is on the floor in both views, so it fails.
- edges:   the edges leaving the corner must agree. An image edge at the corner in view 1
           plus the depth hypothesis X fixes a plane in 3D; assume the 3D edge is vertical
           (if that plane contains the vertical) or horizontal (Manhattan prior: obstacles
           are boxes, furniture, walls). Project the predicted 3D edge into view 2 and look
           for an edge there with that direction.
- patch:   the object side of the corner (pixels that aren't floor) must have similar
           brightness in both views (face colour).
- ncc:     plane-warped patch correlation: warp view 1 into view 2 through a plane through
           X (horizontal, or vertical facing view 2) and correlate the object pixels.
- sift:    SIFT descriptor distance (the earlier baseline).
- mutual:  each corner keeps only its best-scoring partner, and only if that's mutual.
- third:   a third camera must see a corner where X projects.

Measured (5 Dec 2026, 8 random scenes, 84 box top corners, 37 detectable in both views;
56 true vs 10963 false candidates): floor -> edges -> ncc -> mutual keeps 31 corners at
84% precision, 3.8 mm error, ~60 ms + ~190 ms shared precomputation per pair of views.
With a third camera: floor -> third -> edges -> mutual: 24 corners, 92% precision.
SIFT keeps 0% of true pairs (silhouette corners); patch brightness halves recall.
"""
import cv2
import numpy as np

from .geometry import fundamental, triangulate_points
from .sparse3d import detect_corners, describe, _epi_dist

import threading
_tls = threading.local()
Z = np.array([0, 0, 1.0])


def candidates(c1, g1, m1, c2, g2, m2, lo, hi, epi_px=2.0, min_z=0.02, max_n=2000,
               quality=0.005, min_dist=4):
    """All epipolar-consistent pairs inside the working volume."""
    p1 = detect_corners(g1, m1, max_n, quality, min_dist)
    p2 = detect_corners(g2, m2, max_n, quality, min_dist)
    out = dict(p1=p1, p2=p2, i=np.zeros(0, int), j=np.zeros(0, int), X=np.zeros((0, 3)))
    if len(p1) == 0 or len(p2) == 0:
        return out
    F = fundamental(c1, c2)
    ok = (_epi_dist(F, p1, p2) < epi_px) & (_epi_dist(F.T, p2, p1).T < epi_px)
    ii, jj = np.nonzero(ok)
    if len(ii) == 0:
        return out
    X = triangulate_points(c1, p1[ii], c2, p2[jj])
    _, z1 = c1.project(X)
    _, z2 = c2.project(X)
    inside = np.all((X >= [lo[0], lo[1], min_z]) & (X <= hi), axis=1) & (z1 > 0) & (z2 > 0)
    out.update(i=ii[inside], j=jj[inside], X=X[inside])
    return out


def _sample(img, uv):
    h, w = img.shape[:2]
    u = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
    v = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
    return img[v, u]


# --- floor visibility -------------------------------------------------------------------

def floor_filter(cand, res1, res2, tau=0.12):
    """res1/res2: floor residual maps in view 1/2 (parallax.residual_map)."""
    a = _sample(res1, cand["p1"][cand["i"]])
    b = _sample(res2, cand["p2"][cand["j"]])
    return (a > tau) & (b > tau)


# --- edge directions (Manhattan) ----------------------------------------------------------

def segments(gray, min_len=12):
    # one detector per thread: the scene thread (scene.py) runs LSD alongside the main loop,
    # and a shared detector crashes (assertion in region2rect, 6 Dec 2026)
    lsd = getattr(_tls, "lsd", None)
    if lsd is None:
        lsd = _tls.lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    s = lsd.detect(gray)[0]
    if s is None:
        return np.zeros((0, 2, 2))
    s = s.reshape(-1, 2, 2).astype(float)
    return s[np.linalg.norm(s[:, 1] - s[:, 0], axis=1) >= min_len]


def edges_at(segs, p, near=4.0):
    """Far endpoints of segments that start (either end) within `near` px of p."""
    if len(segs) == 0:
        return np.zeros((0, 2))
    d0 = np.linalg.norm(segs[:, 0] - p, axis=1)
    d1 = np.linalg.norm(segs[:, 1] - p, axis=1)
    far = np.where((d0 < d1)[:, None], segs[:, 1], segs[:, 0])
    return far[np.minimum(d0, d1) < near]


def _angle(a, b):
    """Undirected image angle (deg) of the line a->b."""
    d = b - a
    return np.degrees(np.arctan2(d[..., 1], d[..., 0])) % 180


def edge_filter(cand, c1, c2, segs1, segs2, tol_deg=8.0, vert_deg=8.0, need=1):
    """Keep pairs where >= `need` view-1 edges, lifted to 3D as vertical or horizontal
    through X, project onto an edge seen at the view-2 corner."""
    keep = np.zeros(len(cand["i"]), bool)
    e1 = {}
    for k, (i, j, X) in enumerate(zip(cand["i"], cand["j"], cand["X"])):
        if i not in e1:
            e1[i] = edges_at(segs1, cand["p1"][i])
        far2 = edges_at(segs2, cand["p2"][j])
        if len(e1[i]) == 0 or len(far2) == 0:
            continue
        a2 = _angle(cand["p2"][j], far2)
        matched = 0
        for q in e1[i]:
            n = c1.line_plane(cand["p1"][i], q)[:3]
            hyps = [np.cross(n, Z)]                       # horizontal edge in that plane
            if abs(n @ Z) < np.sin(np.radians(vert_deg)):
                hyps.append(Z)                            # the plane contains the vertical
            ok = False
            for d in hyps:
                if np.linalg.norm(d) < 1e-6:
                    continue
                uv, z = c2.project(np.array([X, X + 0.05 * d / np.linalg.norm(d)]))
                if np.any(z <= 0):
                    continue
                pa = _angle(uv[0], uv[1])
                diff = np.abs((a2 - pa + 90) % 180 - 90)
                ok |= bool(np.any(diff < tol_deg))
            matched += ok
        keep[k] = matched >= need
    return keep


# --- object-side patch brightness ---------------------------------------------------------

def patch_filter(cand, g1, g2, res1, res2, tau=0.3, r=8, max_diff=30.0, min_px=10):
    keep = np.zeros(len(cand["i"]), bool)
    stats = {}

    def med(g, res, p, key):
        if key not in stats:
            u, v = np.round(p).astype(int)
            h, w = g.shape
            y0, y1, x0, x1 = max(v - r, 0), min(v + r + 1, h), max(u - r, 0), min(u + r + 1, w)
            m = res[y0:y1, x0:x1] > tau
            stats[key] = np.median(g[y0:y1, x0:x1][m]) if m.sum() >= min_px else None
        return stats[key]

    for k, (i, j) in enumerate(zip(cand["i"], cand["j"])):
        a = med(g1, res1, cand["p1"][i], (1, i))
        b = med(g2, res2, cand["p2"][j], (2, j))
        keep[k] = a is not None and b is not None and abs(a - b) < max_diff
    return keep


# --- plane-warped patch NCC ---------------------------------------------------------------

def ncc_scores(cand, c1, c2, g1, g2, res2, tau=0.3, r=10):
    """Best weighted NCC over two plane hypotheses through X: horizontal, and vertical
    facing camera 2. Weights: object (non-floor) pixels of view 2's patch."""
    n = len(cand["i"])
    if n == 0:
        return np.zeros(0)
    off = np.mgrid[-r:r + 1, -r:r + 1][::-1].reshape(2, -1).T.astype(float)   # (m,2) du,dv
    m = len(off)
    P2 = cand["p2"][cand["j"]]
    uv2 = (P2[:, None, :] + off[None]).reshape(-1, 2)
    rays = c2.ray(uv2).reshape(n, m, 3)
    C = c2.centre
    X = cand["X"]
    h = X - C
    h[:, 2] = 0
    h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-9)
    patch2 = cv2.remap(g2, uv2[:, 0].reshape(n, m).astype(np.float32),
                       uv2[:, 1].reshape(n, m).astype(np.float32), cv2.INTER_LINEAR).astype(float)
    w = cv2.remap(res2, uv2[:, 0].reshape(n, m).astype(np.float32),
                  uv2[:, 1].reshape(n, m).astype(np.float32), cv2.INTER_LINEAR) > tau
    w = w.astype(float)
    best = np.full(n, -1.0)
    for normal in (np.tile(Z, (n, 1)), h):
        s = np.einsum("nk,nk->n", normal, X - C) / np.einsum("nk,nmk->nm", normal, rays).T
        P = C + rays * s.T[..., None]                    # (n,m,3) on the plane
        uv1, z = c1.project(P.reshape(-1, 3))
        mx, my = (uv1[:, 0].reshape(n, m).astype(np.float32), uv1[:, 1].reshape(n, m).astype(np.float32))
        patch1 = cv2.remap(g1, mx, my, cv2.INTER_LINEAR, borderValue=0).astype(float)
        valid = w * (z.reshape(n, m) > 0) * (s.T > 0)
        sw = np.maximum(valid.sum(1), 1)
        a = patch1 - (patch1 * valid).sum(1, keepdims=True) / sw[:, None]
        b = patch2 - (patch2 * valid).sum(1, keepdims=True) / sw[:, None]
        num = (a * b * valid).sum(1)
        den = np.sqrt((a * a * valid).sum(1) * (b * b * valid).sum(1)) + 1e-6
        score = np.where(valid.sum(1) >= 15, num / den, -1)
        best = np.maximum(best, score)
    return best


# --- descriptors, uniqueness, third view --------------------------------------------------

def sift_distances(cand, g1, g2):
    _, d1 = describe(g1, cand["p1"])
    _, d2 = describe(g2, cand["p2"])
    if len(d1) != len(cand["p1"]) or len(d2) != len(cand["p2"]):   # SIFT dropped some
        return np.full(len(cand["i"]), np.inf)
    return np.linalg.norm(d1[cand["i"]] - d2[cand["j"]], axis=1)


def mutual_best(cand, score, keep):
    """Among kept pairs, each corner keeps only its highest-scoring partner, if mutual."""
    out = np.zeros_like(keep)
    idx = np.nonzero(keep)[0]
    if len(idx) == 0:
        return out
    best1, best2 = {}, {}
    for k in idx:
        i, j = cand["i"][k], cand["j"][k]
        if i not in best1 or score[k] > score[best1[i]]:
            best1[i] = k
        if j not in best2 or score[k] > score[best2[j]]:
            best2[j] = k
    for k in best1.values():
        if best2[cand["j"][k]] == k:
            out[k] = True
    return out


def third_view_filter(cand, c3, p3, px=1.5):
    """Keep pairs whose 3D point projects within px of a corner detected in view 3."""
    if len(p3) == 0 or len(cand["X"]) == 0:
        return np.zeros(len(cand["X"]), bool)
    uv, z = c3.project(cand["X"])
    d = np.linalg.norm(uv[:, None, :] - p3[None], axis=2).min(1)
    return (z > 0) & (d < px)

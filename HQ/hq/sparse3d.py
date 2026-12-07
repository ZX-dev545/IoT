"""Obstacles from triangulated corners and edges, accumulated into a persistent 3D map.

STATUS (5 Dec 2026): experimental, not used by `hq run`. On the synthetic room (plain
boxes on a busy textured floor, two cameras) only 2 of the 16 box corners could be
matched between views, against ~400 false candidates: every epipolar line crosses many
floor corners, and a box's corners are silhouette corners whose surroundings (the floor
behind) differ between views, so descriptors don't help. It needs textured obstacles,
a third camera (a third view rejects almost all false pairs), or matching across time.
tests/sparse3d_sim.py reproduces this.

No silhouettes and no background picture. Per tick, for each pair of cameras with poses:

1. Where to look: the floor-parallax mask (parallax.py) marks pixels that aren't floor.
2. Corners (Shi-Tomasi, sub-pixel) inside those regions, in both views.
3. Matching: a corner's partner must lie on its epipolar line (within epi_px), the
   triangulated point must fall inside the working volume (above the floor, below the
   cameras), and the two SIFT descriptors must agree, unambiguously and both ways.
   SIFT is rotation-invariant, which matters here: cam2 is rolled ~84 deg from cam1.
4. Triangulate -> 3D points. Straight edges come from edges.py as 3D segments; their
   endpoints and a few samples along them join the points.

The map (PointMap) keeps evidence over time in 2 cm cells:
- a cell seen again gains confidence; one not seen for max_age_s fades out;
- free-space clearing: if a stored point projects onto a pixel a camera currently sees
  as floor, the ray to that floor passes through the point, so it isn't there any more
  (an obstacle that was moved). That's what lets the map follow changes and moving cameras.

Surfaces: stable points are clustered (8 cm linkage). Obstacles stand on the floor, so
each cluster's solid is the convex hull of its points plus their projections onto the
floor: a block-like shape with the right footprint and top. Blurry where few corners were
seen, sharper as more views (or a moved camera) add points.
"""
import cv2
import numpy as np

from .geometry import fundamental, triangulate_points

import threading
_tls = threading.local()      # one SIFT per thread (scene.py runs alongside the loop)


def detect_corners(gray, mask, max_n=400, quality=0.02, min_dist=6):
    if mask is None or not mask.any():
        return np.zeros((0, 2), np.float32)
    p = cv2.goodFeaturesToTrack(gray, max_n, quality, min_dist, mask=mask, blockSize=5)
    if p is None:
        return np.zeros((0, 2), np.float32)
    p = cv2.cornerSubPix(gray, p, (4, 4), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    return p.reshape(-1, 2)


def describe(gray, pts, size=12.0):
    _sift = getattr(_tls, 'sift', None)
    if _sift is None:
        _sift = _tls.sift = cv2.SIFT_create()
    kps = [cv2.KeyPoint(float(x), float(y), size) for x, y in pts]
    kps, d = _sift.compute(gray, kps)
    if d is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    return np.float32([k.pt for k in kps]), d


def _epi_dist(F, p_from, p_to):
    """Distance (px) of every p_to from the epipolar line of every p_from: (n_from, n_to)."""
    l = (F @ np.c_[p_from, np.ones(len(p_from))].T).T            # (n, 3)
    l /= np.linalg.norm(l[:, :2], axis=1, keepdims=True)
    return np.abs(l @ np.c_[p_to, np.ones(len(p_to))].T)


def match_corners(c1, g1, m1, c2, g2, m2, lo, hi, epi_px=2.0, ratio=0.9, max_desc=420.0, min_z=0.02):
    """Matched, triangulated corners: (X (N,3), uv1 (N,2), uv2 (N,2))."""
    p1, d1 = describe(g1, detect_corners(g1, m1))
    p2, d2 = describe(g2, detect_corners(g2, m2))
    empty = np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))
    if len(p1) == 0 or len(p2) == 0:
        return empty
    F = fundamental(c1, c2)
    ok = (_epi_dist(F, p1, p2) < epi_px) & (_epi_dist(F.T, p2, p1).T < epi_px)
    D = np.linalg.norm(d1[:, None, :] - d2[None, :, :], axis=2)
    D[~ok] = np.inf
    # the triangulated point must be inside the working volume
    ii, jj = np.nonzero(np.isfinite(D))
    if len(ii) == 0:
        return empty
    X = triangulate_points(c1, p1[ii], c2, p2[jj])
    # above the floor (floor texture is what the mask's margin also contains), below the top
    inside = np.all((X >= [lo[0], lo[1], min_z]) & (X <= hi), axis=1)
    _, z1 = c1.project(X)
    _, z2 = c2.project(X)
    D[ii[~(inside & (z1 > 0) & (z2 > 0))], jj[~(inside & (z1 > 0) & (z2 > 0))]] = np.inf
    out = []
    for i in range(len(p1)):
        row = D[i]
        order = np.argsort(row)
        j = order[0]
        if not np.isfinite(row[j]) or row[j] > max_desc:
            continue
        if len(order) > 1 and np.isfinite(row[order[1]]) and row[j] > ratio * row[order[1]]:
            continue                                              # ambiguous on this line
        col = D[:, j]
        if np.argmin(col) != i:                                   # not mutual
            continue
        out.append((i, j))
    if not out:
        return empty
    i, j = np.array(out).T
    return triangulate_points(c1, p1[i], c2, p2[j]), p1[i], p2[j]


def edge_points(lines, step=0.03):
    """Points along 3D segments: endpoints plus one every `step` m."""
    pts = []
    for a, b in lines:
        a, b = np.asarray(a), np.asarray(b)
        n = max(1, int(np.linalg.norm(b - a) / step))
        pts.append(a + np.linspace(0, 1, n + 1)[:, None] * (b - a))
    return np.vstack(pts) if pts else np.zeros((0, 3))


class PointMap:
    """3D points kept in cells with a running score: +1 each tick the point is matched again
    (up to max_score), -floor_penalty for each camera that sees floor straight through it.
    A point at or below 0 is removed, so a false match that one camera keeps seeing through
    dies even if it is re-matched every tick; a real corner is never seen through."""

    def __init__(self, cell=0.02, min_hits=3, max_age_s=60.0, floor_penalty=2, max_score=6):
        self.cell = cell
        self.min_hits, self.max_age_s = min_hits, max_age_s
        self.floor_penalty, self.max_score = floor_penalty, max_score
        self.cells = {}          # key -> [sum_xyz (3,), hits, last_seen, score]
        self.events = None       # a list to note every change in: (method, position)

    def clear(self):
        self.cells = {}

    def _event(self, kind, x):
        if self.events is not None:
            self.events.append((kind, np.asarray(x, float).copy()))

    def add(self, X, t):
        for x in np.asarray(X):
            k = tuple(np.floor(x / self.cell).astype(int))
            c = self.cells.get(k)
            if c is None:
                self.cells[k] = [x.copy(), 1, t, 1]
                self._event("cam_new", x)
            else:
                c[0] += x
                c[1] += 1
                c[2] = t
                c[3] = min(c[3] + 1, self.max_score)
                self._event("cam_again", c[0] / c[1])

    def carve(self, cams, floor_masks, robot_masks=None, margin_px=3):
        """Free-space clearing: a stored point that projects onto a pixel seen as floor is gone.
        floor_masks: per camera, bool image True where the camera sees floor (and has
        evidence), or None to skip that camera."""
        if not self.cells:
            return
        keys = list(self.cells)
        P = np.array([self.cells[k][0] / self.cells[k][1] for k in keys])
        seen = np.zeros(len(keys), bool)          # some camera saw floor through it
        for k_cam, (cam, fm) in enumerate(zip(cams, floor_masks)):
            if fm is None:
                continue
            fm = cv2.erode(fm.astype(np.uint8), np.ones((2 * margin_px + 1,) * 2, np.uint8)) > 0
            uv, z = cam.project(P)
            u, v = np.round(uv).astype(int).T
            h, w = fm.shape
            vis = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            hit = np.zeros(len(P), bool)
            hit[vis] = fm[v[vis], u[vis]]
            if robot_masks is not None and robot_masks[k_cam] is not None:
                hit[vis] &= ~(robot_masks[k_cam][v[vis], u[vis]] > 0)
            for n_, (key, h_) in enumerate(zip(keys, hit)):
                if h_:
                    self.cells[key][3] -= self.floor_penalty
                    seen[n_] = True
        for key, p, s_ in zip(keys, P, seen):
            if self.cells[key][3] <= 0:
                del self.cells[key]
                self._event("cam_removed", p)
            elif s_:
                self._event("cam_seen_through", p)

    def stable(self, t):
        for key in [k for k, c in self.cells.items() if t - c[2] > self.max_age_s]:
            c = self.cells.pop(key)
            self._event("aged", c[0] / c[1])
        pts = [c[0] / c[1] for c in self.cells.values() if c[1] >= self.min_hits]
        return np.array(pts) if pts else np.zeros((0, 3))


def cluster(X, link=0.08, min_pts=6):
    if len(X) == 0:
        return []
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pairs = cKDTree(X).query_pairs(link, output_type="ndarray")
    from scipy.sparse import coo_matrix
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(X), len(X))) \
        if len(pairs) else coo_matrix((len(X), len(X)))
    n, lab = connected_components(A, directed=False)
    return [X[lab == k] for k in range(n) if (lab == k).sum() >= min_pts]


def supported_hulls(clusters, floor_z=0.0, min_height=0.03):
    """Each cluster -> (verts, faces) of the convex hull of its points and their floor
    projections. Clusters that don't rise above min_height are floor clutter: dropped."""
    import manifold3d as m3d
    out = []
    for P in clusters:
        if P[:, 2].max() - floor_z < min_height:
            continue
        base = P.copy()
        base[:, 2] = floor_z
        try:
            mesh = m3d.Manifold.hull_points(np.vstack([P, base])).to_mesh()
        except Exception:
            continue
        v = np.asarray(mesh.vert_properties)[:, :3]
        f = np.asarray(mesh.tri_verts)
        if len(f):
            out.append((v, f))
    return out

"""Dynamic obstacles: a 3D map that follows obstacles appearing, moving and disappearing.

No background picture and no silhouettes. Each tick, for a pair of cameras with poses:

1. Floor residual (parallax.residual_map), each view against the other warped onto the
   floor plane. Low residual = that pixel shows floor; high = something stands up there.
2. Corners in the not-floor regions, paired along epipolar lines, then filtered
   (cornerfilters: floor test -> edge directions -> plane-warped NCC -> best mutual
   partner; measured 84% precision in tests/corner_filters_sim.py).
3. The accepted 3D corners are added to a PointMap (2 cm cells).
4. Free-space clearing: a map point that now projects onto pixels both cameras see as floor
   is no longer there (the sight line to the floor passes through it). Each point keeps a
   score: +1 when matched again, -2 per camera that sees floor through it, removed at 0.
   That makes a removed or moved obstacle disappear from its old place, and kills false
   matches hidden from one camera but seen through by the other. Points not seen for
   max_age_s also fade.
5. Obstacles: stable points clustered, each cluster's convex hull with its floor footprint.

The robot is tracked by its marker; its pixels are masked out so it isn't mapped.
tests/dynamic_obstacles_sim.py measures how quickly the map follows changes: boxes appear
in the map within 0.5 s and vanish from their old place within 1 s (simulation, 2 Hz).
Not yet called from `hq run`.
"""
import cv2
import numpy as np

from . import cornerfilters as cf
from .parallax import floor_homography, refine_floor_homography, residual_map
from .sparse3d import PointMap, cluster, supported_hulls


class DynamicObstacles:
    def __init__(self, lo, hi, cell=0.02, min_hits=2, max_age_s=20.0, floor_penalty=2,
                 floor_tau=0.08, search_dilate=31, refine=True):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.map = PointMap(cell=cell, min_hits=min_hits, max_age_s=max_age_s,
                            floor_penalty=floor_penalty)
        self.floor_tau = floor_tau
        self.dil = np.ones((search_dilate, search_dilate), np.uint8)
        self.refine = refine
        self._H = {}                 # (pose version, i, j) -> floor homography i -> j
        self.last = {}

    def reset(self):
        self.map.clear()
        self._H = {}

    def _floor_h(self, ci, cj, gi, gj, key):
        if key not in self._H:
            H = floor_homography(ci, cj)
            if self.refine:
                H, _ = refine_floor_homography(gi, gj, H)
            self._H[key] = H
        return self._H[key]

    def update(self, c1, c2, g1, g2, t, robot_masks=(None, None), version=0):
        """One tick. g1, g2: undistorted grey images. robot_masks: uint8 per view (nonzero =
        robot), or None. version: bump when camera poses change (floor mappings are cached).
        Returns the 3D points accepted this tick."""
        H12 = self._floor_h(c1, c2, g1, g2, (version, 0, 1))
        H21 = self._floor_h(c2, c1, g2, g1, (version, 1, 0))
        res1, over1, _ = residual_map(g2, g1, H21)       # in view 1
        res2, over2, _ = residual_map(g1, g2, H12)       # in view 2
        masks, floors = [], []
        for res, over, rm in ((res1, over1, robot_masks[0]), (res2, over2, robot_masks[1])):
            not_floor = ((res > 0.3) & over).astype(np.uint8) * 255
            not_floor = cv2.morphologyEx(not_floor, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            search = cv2.dilate(not_floor, self.dil)
            floor = over & (res < self.floor_tau)
            if rm is not None:
                robot = cv2.dilate((rm > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
                search[robot] = 0
                floor &= ~robot
            masks.append(search)
            floors.append(floor)
        cand = cf.candidates(c1, g1, masks[0], c2, g2, masks[1], self.lo, self.hi)
        keep = cf.floor_filter(cand, res1, res2)
        if keep.any():
            sub = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v)
                   for k, v in cand.items()}
            e = cf.edge_filter(sub, c1, c2, cf.segments(g1), cf.segments(g2))
            keep[np.nonzero(keep)[0][~e]] = False
        if keep.any():
            ncc = np.full(len(keep), -1.0)
            ncc[keep] = cf.ncc_scores({k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v)
                                       for k, v in cand.items()}, c1, c2, g1, g2, res2)
            keep = cf.mutual_best(cand, ncc, keep & (ncc > 0.6))
        X = cand["X"][keep]
        self.map.add(X, t)
        self.map.carve([c1, c2], floors)
        self.last = dict(masks=masks, floors=floors, res=(res1, res2), accepted=X, n_candidates=len(keep))
        return X

    def points(self, t):
        return self.map.stable(t)

    def obstacles(self, t, link=0.08, min_pts=3):
        """(verts, faces) per obstacle: hull of its points plus their floor footprint."""
        return supported_hulls(cluster(self.points(t), link=link, min_pts=min_pts))

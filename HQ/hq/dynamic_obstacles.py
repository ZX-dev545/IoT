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
Used by `hq run` (app.py); `space()` gives the free/unknown split the viewer draws as fog.
"""
import cv2
import numpy as np

from .spans import span

from . import cornerfilters as cf
from .geometry import wide_blur
from .parallax import floor_from_pairs, floor_homography, refine_floor_direct, refine_floor_homography, residual_map
from .sparse3d import PointMap, cluster, supported_hulls


def noise_sigma(gray):
    """Image noise (grey levels) estimated from the frame itself (Immerkaer 1996): the
    response to a mask that cancels smooth image structure. A camera property, measured
    every tick, so nothing to set by hand; textured scenes read slightly high."""
    N = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(gray.astype(np.float32), -1, N)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(r).mean() / 6.0)


def local_sd(g, w=9):
    g = g.astype(np.float32)
    mu = cv2.blur(g, (w, w))
    return np.sqrt(np.maximum(cv2.blur(g * g, (w, w)) - mu * mu, 0))



def in_box(P, xy, yaw, half_l, half_w, height):
    """Points inside an upright box on the floor: centre xy, heading yaw, half-length
    half_l along the heading, half-width half_w, from z = 0 to height."""
    d = P[:, :2] - np.asarray(xy, float)
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
    return (np.abs(a) <= half_l) & (np.abs(b) <= half_w) & (P[:, 2] >= 0) & (P[:, 2] <= height)


def in_cone(P, apex, axis, length, tan_half, inset=0.0):
    """Points inside a cone (apex, unit axis, length along the axis, half-angle tan_half),
    at least `inset` m inside its side and before its end."""
    v = P - np.asarray(apex, float)
    a = v @ axis
    r = np.linalg.norm(v - a[:, None] * axis, axis=1)
    return (a > 0) & (a <= length - inset) & (r <= a * tan_half - inset)


def _pairs(cand, keep):
    """The candidate pairs where keep is True. Only the per-pair arrays (i, j, X) are cut;
    the corner lists p1, p2 stay whole (cutting every array whose length happened to equal
    the pair count also cut p1 when the counts matched, and crashed: 6 Dec 2026)."""
    return {k: (v[keep] if k in ("i", "j", "X") else v) for k, v in cand.items()}

def _floor_between(floor, a, b, frac=0.2, step_px=3):
    """Whether the picture shows floor along the line a-b (more than frac of its samples):
    then the two points can't be one solid object. Unknown (off-picture) says nothing."""
    if np.isnan(a).any() or np.isnan(b).any():
        return False
    n = max(int(np.linalg.norm(b - a) / step_px), 2)
    q = np.round(a + (b - a) * np.linspace(0, 1, n)[:, None]).astype(int)
    q[:, 0] = np.clip(q[:, 0], 0, floor.shape[1] - 1)
    q[:, 1] = np.clip(q[:, 1], 0, floor.shape[0] - 1)
    return floor[q[:, 1], q[:, 0]].mean() > frac


class DynamicObstacles:
    def __init__(self, lo, hi, cell=0.02, min_hits=2, max_age_s=20.0, floor_penalty=2,
                 floor_tau=0.08, search_dilate=31, refine=True, direct_align=False,
                 surface_align=True):
        self.direct_align = direct_align
        self.surface_align = surface_align
        self._joins = {}             # frozenset of two map-cell keys -> last time seen joined
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.map = PointMap(cell=cell, min_hits=min_hits, max_age_s=max_age_s,
                            floor_penalty=floor_penalty)
        self.map.events = []         # every change, by the method that made it (take_changes)
        self.shape_tags = []         # per obstacle from obstacles(): how its points were joined
        self.floor_tau = floor_tau
        self.dil = np.ones((search_dilate, search_dilate), np.uint8)
        self.refine = refine
        self._H = {}                 # (pose version, i, j, pairs tag) -> floor homography i -> j
        self._fit_n = {}             # same key -> floor points the mapping was fitted on (0: poses only)
        self.plane_fit = {}
        self.align_info = {}
        self.last = {}
        self.cams = ()
        self.robot_free = []         # (t, "box" | "cone", params): space the robot proved empty
        self.fit_log = []            # one entry per floor-mapping fit: what each method gave
        self.fit_views = {}          # (i, j) -> {method: png}: camera j's floor / standing layer
        self.fit_floor = {}          # (i, j) -> {method: RGBA}: the same laid on the floor, seen from above

    def reset(self):
        self.map.clear()
        self.map.events = []
        self._H = {}
        self.last = {}
        self.cams = ()
        self.robot_free = []

    def set_region(self, lo, hi):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)

    # (Time-of-flight hits are not camera corners: they have their own map, tofmap.py. Put
    # in here they needed two hits in one 2 cm cell, faded in 20 s and were deleted by any
    # camera seeing floor through them, so no wall ever built up: 7 Dec 2026.)

    def take_changes(self):
        """The changes since the last call, by method: {method: [(x, y, z), ...]}.
        cam_new / cam_again: a corner matched in both views (a new point / an old one firmer);
        cam_seen_through / cam_removed: a camera sees floor through a point (weaker / gone);
        body / tof_beam: the robot's body or its time-of-flight beam passed through a point;
        aged: a point not matched for max_age_s."""
        out = {}
        for kind, x in self.map.events:
            out.setdefault(kind, []).append(x)
        self.map.events = []
        return out

    # --- free space from the robot itself ---------------------------------------------------
    # The cameras only prove space empty where they see textured floor through it. The robot
    # adds two more kinds of proof: wherever its body is (or was), nothing else stood; and its
    # time-of-flight beam passed through empty space up to the reading. Both are remembered
    # for max_age_s (obstacles move), shrunk by the robot's position noise relative to the map
    # (sigma_m), and clear any map point inside them.

    def add_robot_box(self, t, xy, yaw, size_m, sigma_m=0.0):
        """The robot's body at this pose. size_m = (length, width, height); sigma_m = robot
        position uncertainty (1 sigma), by which the box is shrunk."""
        L, W, H = size_m
        p = (np.asarray(xy[:2], float), float(yaw), L / 2 - sigma_m, W / 2 - sigma_m, float(H))
        if p[2] <= 0 or p[3] <= 0:
            return False
        self.robot_free.append((t, "box", p))
        self._clear_points(lambda P: in_box(P, *p), "body")
        return True

    def add_tof_cone(self, t, apex, axis, length, half_angle_rad, sigma_m=0.0):
        """The empty part of one time-of-flight reading: a cone from the sensor to just short
        of the reading (the caller takes the margin off), shrunk by the pose uncertainty."""
        axis = np.asarray(axis, float) / np.linalg.norm(axis)
        p = (np.asarray(apex, float), axis, float(length), float(np.tan(half_angle_rad)), float(sigma_m))
        if length - sigma_m < 0.05:
            return False
        self.robot_free.append((t, "cone", p))
        self._clear_points(lambda P: in_cone(P, *p), "tof_beam")
        return True

    def _clear_points(self, inside, kind):
        if not self.map.cells:
            return
        keys = list(self.map.cells)
        P = np.array([self.map.cells[k][0] / self.map.cells[k][1] for k in keys])
        for k, p, hit in zip(keys, P, inside(P)):
            if hit:
                del self.map.cells[k]
                self.map.events.append((kind, p))

    def _robot_free_into(self, free, xs, ys, zs, t, pad, kinds=("box", "cone")):
        """Mark (in the (nx, ny, nz) array free) the cells that lie wholly (pad = half a cell)
        inside space the robot proved empty within the last max_age_s. Each box or cone only
        tests the cells inside its own bounding box."""
        if t is not None:
            self.robot_free = [e for e in self.robot_free if t - e[0] <= self.map.max_age_s]
        cell = xs[1] - xs[0] if len(xs) > 1 else 2 * pad
        for _, kind, p in self.robot_free:
            if kind not in kinds:
                continue
            if kind == "box":
                xy, yaw, hl, hw, h = p
                r = np.hypot(hl, hw)
                bb = (xy[0] - r, xy[0] + r, xy[1] - r, xy[1] + r, h)
            else:
                apex, axis, L, tan_h, sg = p
                end = apex + L * axis
                r = L * tan_h
                bb = (min(apex[0], end[0]) - r, max(apex[0], end[0]) + r,
                      min(apex[1], end[1]) - r, max(apex[1], end[1]) + r, max(apex[2], end[2]) + r)
            i0, i1 = np.searchsorted(xs, bb[0] - cell), np.searchsorted(xs, bb[1] + cell)
            j0, j1 = np.searchsorted(ys, bb[2] - cell), np.searchsorted(ys, bb[3] + cell)
            k1 = np.searchsorted(zs, bb[4] + cell)
            if i1 <= i0 or j1 <= j0 or k1 == 0:
                continue
            G = np.stack(np.meshgrid(xs[i0:i1], ys[j0:j1], zs[:k1], indexing="ij"), -1).reshape(-1, 3)
            if kind == "box":
                inside = in_box(G, xy, yaw, hl - pad, hw - pad, h - pad)
            else:
                inside = in_cone(G, apex, axis, L, tan_h, inset=sg + pad)
            free[i0:i1, j0:j1, :k1] |= inside.reshape(i1 - i0, j1 - j0, k1)

    def _floor_h(self, ci, cj, gi, gj, key, pairs=None, gate_px=0.0, robots=(None, None)):
        """The floor mapping camera i -> j, refitted once per placement (key). Each method's
        result is logged with how well the floor then agrees (median residual over the
        overlap, 0 = identical), so the dashboard can compare them (fit_log)."""
        if key not in self._H:
            if len(self._H) > 16:
                self._H, self._fit_n = {}, {}
            views, floor_views = {}, {}

            def agree(H_, method=None):      # median floor residual over the overlap
                res_, over_, _ = residual_map(gi, gj, H_)
                if not over_.any():
                    return None
                if method is not None:       # what this mapping calls floor and standing, as a picture
                    rob = self._robot_px(robots[1], robots[0], H_, gj.shape)
                    views[method] = self._fit_view(gj, res_, over_, rob)
                    floor_views[method] = self._fit_floor(cj, res_, over_, rob)
                return round(float(np.median(res_[over_])), 3)
            H = floor_homography(ci, cj)
            log = dict(pair=[int(key[1]), int(key[2])], pose=dict(res=agree(H, "pose")))
            n, inl = 0, np.zeros((0, 2))
            if pairs is not None:
                why = {}
                H2, n, inl = floor_from_pairs(H, pairs[0], pairs[1], (gi.shape[1], gi.shape[0]), gate_px, info=why,
                                             size_j=(gj.shape[1], gj.shape[0]))
                log["pairs"] = dict(why, inliers=int(n), offered=int(len(pairs[0])), used=bool(n))
                if n:
                    H = H2
                    log["pairs"]["res"] = agree(H, "pairs")
            self._fit_n[key] = n
            if self.refine:
                # kept only if the floor then agrees better: after the pair fit it often made
                # it worse (7 Dec 2026, 05:18 run: 0.114 -> 0.134), and the direct alignment
                # then started from the worse mapping
                H2, ns = refine_floor_homography(gi, gj, H)
                log["sift"] = dict(inliers=int(ns), used=False)
                if H2 is not H:
                    before, after = agree(H), agree(H2, "sift")
                    log["sift"]["res"] = after
                    if after is not None and (before is None or after < before):
                        H = H2
                        log["sift"]["used"] = True
                    else:
                        log["sift"]["why"] = "no better"
            if n and self.surface_align:
                # Align the pictures directly on the flat surface the fitted pairs lie on (in
                # practice the sheet: 65 of ~67 inliers). Only that surface has to agree; the
                # rest of the picture disagreeing is what not-floor looks like.
                region = np.zeros(gj.shape, np.uint8)
                cv2.fillConvexPoly(region, cv2.convexHull(np.round(inl).astype(np.int32)), 1)
                region = cv2.dilate(region, np.ones((9, 9), np.uint8)) > 0
                H, info = refine_floor_direct(gi, gj, H, max_shift_px=15.0, region=region)
                self.align_info[key[1:3]] = info
                log["direct"] = dict(info, used=bool(info.get("ok")))
                if info.get("ok"):
                    log["direct"]["res"] = agree(H, "direct")
            elif self.direct_align:
                # Align the pictures directly (dense ECC): within a few px of the pair fit, or
                # within the pose uncertainty if there was none. OFF by default: on the 7 Dec
                # course (cameras facing each other) it drifted 116-711 px from the pair fit
                # with the floor agreeing worse every time (residual 0.146 -> 0.165), and from
                # the poses alone converged in 1 frame of 6 (narrative section 30).
                H, info = refine_floor_direct(gi, gj, H, max_shift_px=15.0 if n else gate_px)
                self.align_info[key[1:3]] = info
                log["direct"] = dict(info, used=bool(info.get("ok")))
            log["final_res"] = agree(H)
            for m_, (_png, fl, st_) in views.items():
                if m_ in log:
                    log[m_].update(floor=fl, standing=st_)
            log["kept"] = next((m_ for m_ in ("direct", "sift", "pairs") if (log.get(m_) or {}).get("used")), "pose")
            self.fit_views[(int(key[1]), int(key[2]))] = {m_: v[0] for m_, v in views.items()}
            self.fit_floor[(int(key[1]), int(key[2]))] = floor_views
            floor_views["kept"] = floor_views.get(log["kept"])   # the one the map used
            self.fit_log.append(log)
            self._H[key] = H
        self.plane_fit[key[1:3]] = self._fit_n.get(key, 0)
        return self._H[key]

    def update(self, c1, c2, g1, g2, t, robot_masks=(None, None), version=0, lo=None, hi=None,
               pose_px=(0.0, 0.0), segs=None, epi_px=2.0, plane_pairs=None, frames=None, junctions=None, replace_px=2.0):
        """One tick. g1, g2: undistorted grey images. robot_masks: uint8 per view (nonzero =
        robot), or None. version: bump when camera poses change (floor mappings are cached).
        lo, hi: working volume, if it changed. pose_px: how far (px) each camera's projections
        may be off because its pose is uncertain; floor evidence is only trusted that far
        inside the floor, so uncertain poses leave more space unknown and clear less.
        plane_pairs: (p1, p2, tag) matched points from the placement search, or None: the
        floor mapping is fitted to those of them that lie on the predicted floor within the
        pose uncertainty (parallax.floor_from_pairs); tag changes when they do.
        frames: the two pictures' capture times. Corners count as a new sighting only when
        BOTH pictures are new since the last one counted: a point needs min_hits matches to be
        believed, and a pair that reuses either picture repeats that picture's mismatches
        (8 Dec 2026, tick 91: the loop ran twice on one pair of frames and six corners, three
        of them mismatches, became 84% obstacles at once; in the replay the same happened
        with one camera's new picture against the other's old one).
        junctions: None, or per view (points (n, 2), arms (m, 2, 2)): points where edges meet
        (found, or inferred by carrying an edge on to its crossing: junctions.py), added to the
        corner candidates inside the search mask; their arms (junction -> far end of each edge
        meeting there) join the segments the edge test looks at, so an inferred corner has its
        edges right at it.
        Returns the 3D points accepted this tick."""
        if lo is not None:
            self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.cams = (c1, c2)
        gate = 3 * float(np.hypot(*pose_px)) + 10
        pp = None if plane_pairs is None else plane_pairs[:2]
        tag = None if plane_pairs is None else plane_pairs[2]
        self.plane_fit = {}
        with span("floor mapping between the cameras (cached per pose)"):
            H12 = self._floor_h(c1, c2, g1, g2, (version, 0, 1, tag), pp, gate, robots=robot_masks)
            H21 = self._floor_h(c2, c1, g2, g1, (version, 1, 0, tag), None if pp is None else pp[::-1], gate,
                                robots=robot_masks[::-1])
        with span("floor residual (warp + compare)", n=2):
            res1, over1, w21 = residual_map(g2, g1, H21)     # in view 1
            res2, over2, w12 = residual_map(g1, g2, H12)     # in view 2
            sig = noise_sigma(g1), noise_sigma(g2)
        masks, floors, standing = [], [], []
        _fs = span("floor evidence (texture, pose blur)", n=2)
        _fs.__enter__()
        for res, over, rm, g, w, sg in ((res1, over1, self._robot_px(robot_masks[0], robot_masks[1], H21, g1.shape, 15), g1, w21, sig),
                                         (res2, over2, self._robot_px(robot_masks[1], robot_masks[0], H12, g2.shape, 15), g2, w12, sig[::-1])):
            not_floor = ((res > 0.3) & over).astype(np.uint8) * 255
            not_floor = cv2.morphologyEx(not_floor, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            standing.append(not_floor > 0)
            search = cv2.dilate(not_floor, self.dil)
            # Floor is only evidence where both views have texture to compare (above 3x the
            # camera noise): a plain surface agrees with the floor model whatever it is.
            textured = (local_sd(g) > 3 * sg[0]) & (local_sd(w) > 3 * sg[1])
            floor = over & (res < self.floor_tau) & textured
            if rm is not None:
                search[rm] = 0
                floor &= ~rm
            # Camera-pose uncertainty (pose_px, 1 sigma in pixels) blurs the floor evidence: a
            # pixel counts as floor if most of its neighbourhood within that uncertainty does.
            # (Eroding by it instead wiped out everything on a real floor, where floor evidence
            # comes in small textured patches: 50k floor px -> 0 at 32 px, 6 Dec 2026.)
            sg_px = float(pose_px[len(floors)])
            if self.plane_fit.get((0, 1) if not floors else (1, 0), 0) > 0:
                sg_px = min(sg_px, 3.0)      # the mapping was fitted on matched floor points
            if sg_px > max(floor.shape):                 # so uncertain that nothing is known
                floor = np.zeros_like(floor)
            elif sg_px > 0.5:
                floor = wide_blur(floor.astype(np.float32), sg_px) > 0.5
            masks.append(search)
            floors.append(floor)
        _fs.__exit__(None, None, None)
        with span("corner candidates on epipolar lines") as s_:
            extra = None
            if junctions is not None:
                def in_mask(P, m):
                    P = np.asarray(P, float).reshape(-1, 2)
                    u_ = np.clip(np.round(P[:, 0]).astype(int), 0, m.shape[1] - 1)
                    v_ = np.clip(np.round(P[:, 1]).astype(int), 0, m.shape[0] - 1)
                    return P[m[v_, u_] > 0]
                extra = (in_mask(junctions[0][0], masks[0]), in_mask(junctions[1][0], masks[1]))
            cand = cf.candidates(c1, g1, masks[0], c2, g2, masks[1], self.lo, self.hi, epi_px=epi_px, extra=extra, replace_px=replace_px)
            s_["n"] = len(cand["X"])
        counts = [int(len(cand["X"]))]                   # survivors of each filter, for the dashboard
        with span("filter: floor residual", n=len(cand["X"])):
            keep = cf.floor_filter(cand, res1, res2)
        counts.append(int(keep.sum()))
        if segs is None:
            segs = (cf.segments(g1), cf.segments(g2))
        if junctions is not None:
            segs = tuple(np.concatenate([np.asarray(s_, float).reshape(-1, 2, 2), np.asarray(j_[1], float).reshape(-1, 2, 2)])
                         for s_, j_ in zip(segs, junctions))
        if keep.any():
            with span("filter: edge directions", n=int(keep.sum())):
                e = cf.edge_filter(_pairs(cand, keep), c1, c2, segs[0], segs[1])
            keep[np.nonzero(keep)[0][~e]] = False
        counts.append(int(keep.sum()))
        if keep.any():
            ncc = np.full(len(keep), -1.0)
            with span("filter: plane-warped NCC", n=int(keep.sum())):
                ncc[keep] = cf.ncc_scores(_pairs(cand, keep), c1, c2, g1, g2, res2)
            counts.append(int((keep & (ncc > 0.6)).sum()))
            with span("filter: mutual best"):
                keep = cf.mutual_best(cand, ncc, keep & (ncc > 0.6))
        else:
            counts.append(0)
        counts.append(int(keep.sum()))
        self.filter_counts = counts
        X = cand["X"][keep]
        frames = None if frames is None else tuple(round(float(f_), 4) for f_ in frames)
        last = getattr(self, "_frames_counted", None)
        if frames is None or last is None or all(a != b for a, b in zip(frames, last)):
            self.map.add(X, t)
            self._frames_counted = frames
        else:
            self.repeat_frames = getattr(self, "repeat_frames", 0) + 1
        with span("floor seen through clears points", n=len(self.map.cells) if hasattr(self.map, "cells") else None):
            self.map.carve([c1, c2], floors)
        self.last = dict(masks=masks, floors=floors, res=(res1, res2), not_floor=standing, accepted=X, n_candidates=len(keep),
                         noise=sig, pose_px=tuple(pose_px),
                         # for display: corners found in each view, the pairs accepted, segments
                         corners=(cand["p1"], cand["p2"]),
                         matched=(cand["p1"][cand["i"][keep]] if len(cand["i"]) else np.zeros((0, 2)),
                                  cand["p2"][cand["j"][keep]] if len(cand["j"]) else np.zeros((0, 2))),
                         segs=segs)
        return X

    def points(self, t):
        return self.map.stable(t)

    def points_conf(self, t):
        """Stable points with a confidence in (0, 1]: score over the maximum score, times
        how recently the point was matched (1 now, falling to 0 at max_age_s). Low = seen
        once or twice, seen through by a camera since, or not seen for a while (it may have
        gone, but nothing shows floor there to prove it); high = matched again and again and
        never seen through."""
        self.map.stable(t)                                   # drops points too old
        age = self.map.max_age_s
        out = [(c[0] / c[1], c[3] / self.map.max_score * max(0.0, 1 - (t - c[2]) / age))
               for c in self.map.cells.values() if c[1] >= self.map.min_hits]
        if not out:
            return np.zeros((0, 3)), np.zeros(0)
        P, conf = zip(*out)
        return np.array(P), np.array(conf)

    def points_prob(self, t, precision=0.84):
        """Stable points with the chance each is a real obstacle: the measured precision of
        accepted corners (84% in the filter-chain tests, narrative section 8) times how
        recently the point was matched (1 now, 0 at max_age_s). For planning; points_conf
        is the viewer's brightness."""
        self.map.stable(t)
        age = self.map.max_age_s
        out = [(c[0] / c[1], precision * max(0.0, 1 - (t - c[2]) / age))
               for c in self.map.cells.values() if c[1] >= self.map.min_hits]
        if not out:
            return np.zeros((0, 3)), np.zeros(0)
        P, pr = zip(*out)
        return np.array(P), np.array(pr)

    def space(self, cell=0.05, z_top=None, margin_px=3, t=None):
        """What is known about the working volume this tick, in cells of `cell` m.

        A cell is FREE if some camera looks through it and sees floor there that both
        cameras agree is floor: the sight line from camera to floor is empty, and every
        cell above the floor that projects onto that pixel lies on it. A cell is also FREE
        if it lies wholly inside the robot's body or its time-of-flight beam within the
        last max_age_s (add_robot_box, add_tof_cone). Everything else is
        UNKNOWN: hidden behind something, or outside what both cameras see. No thresholds
        beyond the floor test itself, so the map is blurry exactly where evidence is missing.

        Returns dict: lo, cell, nx, ny, nz, unknown_h (nx, ny) = height of unknown space
        standing on the floor in each column (m), unseen (nx, ny) = no camera has floor
        evidence anywhere in the column, free_frac / unknown_frac / unseen_frac of floor
        columns."""
        lo, hi = self.lo.copy(), self.hi.copy()
        if z_top is not None:
            hi[2] = min(hi[2], z_top)
        n = np.maximum(np.ceil((hi - lo) / cell).astype(int), 1)
        n[2] = max(int(np.ceil((hi[2] - 0.0) / cell)), 1)
        xs = lo[0] + (np.arange(n[0]) + 0.5) * cell
        ys = lo[1] + (np.arange(n[1]) + 0.5) * cell
        zs = (np.arange(n[2]) + 0.5) * cell
        G = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
        free = np.zeros(len(G), bool)
        for cam, fm in zip(self.cams, self.last.get("floors", [])):
            if fm is None:
                continue
            fm = cv2.erode(fm.astype(np.uint8), np.ones((2 * margin_px + 1,) * 2, np.uint8)) > 0
            uv, z = cam.project(G)
            u, v = np.round(uv).astype(int).T
            h, w = fm.shape
            ok = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            free[ok] |= fm[v[ok], u[ok]]
        from_cams = free.reshape(n)
        by_body, by_beam = np.zeros(n, bool), np.zeros(n, bool)
        self._robot_free_into(by_body, xs, ys, zs, t, cell / 2, ("box",))
        self._robot_free_into(by_beam, xs, ys, zs, t, cell / 2, ("cone",))
        free = from_cams | by_body | by_beam
        robot_only = free.any(2) & ~from_cams.any(2)
        # which methods proved each column (partly) empty: 1 cameras' floor, 2 robot body, 4 ToF beam
        src = from_cams.any(2) * 1 + by_body.any(2) * 2 + by_beam.any(2) * 4
        unknown = ~free
        stack = np.cumprod(unknown, axis=2)                    # unknown cells standing on the floor
        unknown_h = stack.sum(2) * cell
        unseen = ~free.any(2)
        cols = n[0] * n[1]
        return dict(lo=lo.tolist(), cell=cell, nx=int(n[0]), ny=int(n[1]), nz=int(n[2]),
                    unknown_h=unknown_h, unseen=unseen, src=src,
                    free_frac=float((unknown_h == 0).sum() / cols),
                    unknown_frac=float(((unknown_h > 0) & ~unseen).sum() / cols),
                    unseen_frac=float(unseen.sum() / cols),
                    robot_only_frac=float(robot_only.sum() / cols), robot_marks=len(self.robot_free))

    def obstacles(self, t, link=0.08, min_pts=1, post_m=0.03, grow_px=7):
        """(verts, faces) per obstacle: hull of its points, each widened to a post of post_m,
        plus their floor footprint.

        Which points are one obstacle: the pictures say so. Two points are joined if both
        cameras see them in the same connected patch of "not floor" (the floor check's
        standing mask, grown by grow_px), or if they are within `link` of each other. Joining
        by distance alone (8 cm chains, 3+ points) left every real obstacle as loose points:
        a box's corners are 20-30 cm apart and a cylinder gives one or two (7 Dec 2026).
        A lone point is still something standing: it becomes a thin post."""
        P = self.points(t)
        self.shape_tags = []
        if len(P) == 0:
            return []
        keys = [k for k, c in self.map.cells.items() if c[1] >= self.map.min_hits]   # same order as P
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree
        n = len(P)
        pairs = [tuple(q) for q in cKDTree(P).query_pairs(link, output_type="ndarray")]
        by_picture = set()           # pairs joined because the pictures show one patch
        standing = self.last.get("not_floor") if self.last else None
        floors = self.last.get("floors") if self.last else None
        if standing is not None and floors is not None and self.cams is not None:
            labs, uvs = [], []
            for cam, m in zip(self.cams, standing):
                k = cv2.dilate(m.astype(np.uint8), np.ones((grow_px, grow_px), np.uint8))
                _, lab = cv2.connectedComponents(k)
                uv, z = cam.project(P)
                u, v = np.round(uv).astype(int).T
                ok = (z > 0) & (u >= 0) & (v >= 0) & (u < m.shape[1]) & (v < m.shape[0])
                L = np.zeros(n, int)
                L[ok] = lab[v[ok], u[ok]]
                labs.append(L)
                uvs.append(np.where(ok[:, None], uv, np.nan))
            # one camera sees the two in one patch ...
            some = np.zeros((n, n), bool)
            for L in labs:
                some |= (L[:, None] == L[None, :]) & (L[:, None] > 0)
            # ... and neither camera sees floor between them (his word against hers)
            for a, b in zip(*np.nonzero(np.triu(some, 1))):
                if not any(_floor_between(f, uv[a], uv[b]) for f, uv in zip(floors, uvs)):
                    pairs.append((a, b))
                    by_picture.add((a, b))
                    self._joins[frozenset((keys[a], keys[b]))] = t
        # joins seen in earlier ticks hold as long as points do (the patches flicker per tick)
        self._joins = {j: tj for j, tj in self._joins.items() if t - tj <= self.map.max_age_s}
        where = {k: i for i, k in enumerate(keys)}
        for j in self._joins:
            a, b = tuple(j)
            if a in where and b in where:
                pairs.append((where[a], where[b]))
                by_picture.add((where[a], where[b]))
        r = post_m / 2
        sq = np.array([[r, r, 0], [r, -r, 0], [-r, r, 0], [-r, -r, 0]])
        posts = lambda idx: (P[idx][:, None, :] + sq[None]).reshape(-1, 3)

        def groups_of(idx, prs):
            """Connected groups of the points idx under the pairs prs (global indices)."""
            pos = {g: i for i, g in enumerate(idx)}
            e = [(pos[a], pos[b]) for a, b in prs if a in pos and b in pos]
            A = coo_matrix((np.ones(len(e)), tuple(np.array(e).T)), shape=(len(idx),) * 2) if e                 else coo_matrix((len(idx),) * 2)
            _, lab = connected_components(A, directed=False)
            return [np.asarray(idx)[lab == k] for k in range(lab.max() + 1)]

        def tag(idx, split):
            """How this shape's points came together, for the map views."""
            if len(idx) == 1:
                t_ = "lone point (post)"
            else:
                s_ = set(int(i) for i in idx)
                pic = any(a in s_ and b in s_ for a, b in by_picture)
                t_ = ("joined: one patch in the pictures, no floor between" if pic
                      else f"joined: points within {100 * link:.0f} cm")
            return t_ + ("; split where floor showed through" if split else "")

        out = []
        for g in groups_of(list(range(n)), pairs):
            # A solid can't have floor seen through it: if the group's hull covers floor the
            # cameras see, it joined separate things (the wall-floor strip is one long patch
            # and chains everything along a wall). Split it by shorter joins, then into posts.
            todo = [(g, 0.3, False), ]
            while todo:
                idx, max_len, split = todo.pop()
                if len(idx) < min_pts:
                    continue
                h = supported_hulls([posts(idx)])
                if not h or len(idx) == 1 or not (self._seen_through(h[0][0]) or self._through_robot_free(h[0][0], t)):
                    out += h
                    self.shape_tags += [tag(idx, split)] * len(h)
                elif max_len is None:
                    hs = supported_hulls([posts([k]) for k in idx])
                    out += hs
                    self.shape_tags += ["lone point (post); split where floor showed through"] * len(hs)
                else:
                    short = [(a, b) for a, b in pairs if np.linalg.norm(P[a] - P[b]) < max_len]
                    todo += [(sub, max_len / 2 if max_len > 0.08 else None, True)
                             for sub in groups_of(idx, short)]
        return out

    @staticmethod
    def _robot_px(rm_j, rm_i, H_ij, shape, grow=15):
        """Camera j's pixels the robot spoils for the floor test, or None: where camera j sees
        the robot itself, and where camera i's picture of the robot lands once warped onto
        the floor (its "ghost": standing up, so it lands beside the robot, away from camera
        i). Both are the robot, not an obstacle; the ghost used to count as standing up and
        kept the floor next to the robot unproven (7 Dec 2026)."""
        out = None
        k = np.ones((grow, grow), np.uint8)
        if rm_j is not None:
            out = cv2.dilate((rm_j > 0).astype(np.uint8), k) > 0
        if rm_i is not None and H_ij is not None:
            g = cv2.warpPerspective(cv2.dilate((rm_i > 0).astype(np.uint8), k), H_ij, (shape[1], shape[0]),
                                    flags=cv2.INTER_NEAREST) > 0
            out = g if out is None else out | g
        return out

    def _fit_view(self, gj, res, over, rob=None, width=400):
        """What one floor mapping calls floor and standing in camera j's picture, as a
        transparent layer for that camera's view: green where camera i, warped onto the floor,
        agrees (floor), red where it clearly doesn't (standing up), shaded where the two don't
        overlap. Returns (png bytes, floor fraction, standing fraction) of the overlap, with
        the same thresholds the map uses."""
        if rob is not None:
            over = over & ~rob
        floor = over & (res < self.floor_tau)
        standing = over & (res > 0.3)
        rgba = np.zeros(gj.shape + (4,), np.uint8)
        rgba[~over] = (0, 0, 0, 140)
        if rob is not None:
            rgba[rob] = (159, 211, 56, 120)          # the robot (and its ghost): not judged
        rgba[floor] = (90, 220, 90, 110)
        rgba[standing] = (70, 70, 255, 120)
        h = int(round(gj.shape[0] * width / gj.shape[1]))
        small = cv2.resize(rgba, (width, h), interpolation=cv2.INTER_NEAREST)
        ok, png = cv2.imencode(".png", small)
        n = max(int(over.sum()), 1)
        return (png.tobytes() if ok else b""), round(float(floor.sum()) / n, 3), round(float(standing.sum()) / n, 3)

    def _fit_floor(self, cj, res, over, rob=None, px=400):
        """What one floor mapping calls floor (green) and standing (red) in camera j's
        picture, laid on the floor (z = 0) through camera j's placement and seen from above:
        an RGBA image over the region, row 0 at y = hi, like the floor photo. Floor lands
        where it is; anything standing up is smeared away from the camera, as in the photo.
        Transparent where the pictures don't overlap."""
        lo, hi = self.lo, self.hi
        r = max(hi[0] - lo[0], hi[1] - lo[1]) / px
        W, H = int(np.ceil((hi[0] - lo[0]) / r)), int(np.ceil((hi[1] - lo[1]) / r))
        if rob is not None:
            over = over & ~rob
        rgba = np.zeros(res.shape + (4,), np.uint8)
        rgba[over & (res < self.floor_tau)] = (90, 220, 90, 150)
        rgba[over & (res > 0.3)] = (70, 70, 255, 160)
        if rob is not None:
            rgba[rob] = (159, 211, 56, 110)          # the robot (and its ghost): set aside
        G = np.array([[r, 0, lo[0] + r / 2], [0, -r, hi[1] - r / 2], [0, 0, 1.0]])
        Hm = cj.K @ np.c_[cj.R[:, 0], cj.R[:, 1], cj.t] @ G            # floor pixel -> image pixel
        top = cv2.warpPerspective(rgba, Hm, (W, H), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST)
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        depth = (lo[0] + (u + 0.5) * r) * cj.R[2, 0] + (hi[1] - (v + 0.5) * r) * cj.R[2, 1] + cj.t[2]
        top[depth <= 0.05] = 0                                          # behind the camera
        return top

    def _through_robot_free(self, V, t, frac=0.05, step=0.02):
        """Whether more than frac of a hull's volume is space the robot proved empty: its body
        stood there, or its time-of-flight beam passed through (robot_free, last max_age_s;
        each already shrunk by the robot's position noise). A hull joining points on both
        sides of the robot otherwise covers the robot itself (7 Dec 2026). frac only ignores
        a graze: inside those shapes is empty for certain."""
        shapes = [e for e in self.robot_free if t - e[0] <= self.map.max_age_s]
        if not shapes:
            return False
        from scipy.spatial import ConvexHull, QhullError
        try:
            hull = ConvexHull(V)
        except (QhullError, ValueError):
            return False
        lo, hi = V.min(0), V.max(0)
        axes = [np.arange(a + step / 2, b, step) for a, b in zip(lo, hi)]
        if any(len(a) == 0 for a in axes):
            return False
        G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        G = G[(G @ hull.equations[:, :3].T + hull.equations[:, 3] <= 1e-9).all(1)]
        if not len(G):
            return False
        free = np.zeros(len(G), bool)
        for _, kind, p in shapes:
            free |= in_box(G, *p) if kind == "box" else in_cone(G, *p[:4], inset=p[4])
        return free.mean() > frac

    def _seen_through(self, V, frac=0.15):
        """Whether more than frac of a hull's outline in either picture is floor that picture
        shows (floor evidence of the last tick)."""
        floors = self.last.get("floors") if self.last else None
        if floors is None or self.cams is None:
            return False
        for cam, f in zip(self.cams, floors):
            uv, z = cam.project(V)
            if (z <= 0).any():
                continue
            m = np.zeros(f.shape, np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
            area = m.sum()
            if area > 0 and (f & (m > 0)).sum() > frac * area:
                return True
        return False

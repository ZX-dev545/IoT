"""Scene evidence for placing the cameras: what the cameras can agree on besides the robot.

The robot marker alone places a camera roughly: it is 8.5 cm across, so its tilt is poor
(6 Dec 2026: cam1 placed from it put the floor sheet 12 cm above the floor, tilted 5 deg,
while cam2 put it on the floor). Everything else in the room that both cameras see helps,
if it can be matched. Generic matching (SIFT) fails here: the cameras look at the floor
from headings 86 deg apart at 800x600, so the same patch looks different in each view
(64 ratio-test matches, 7 consistent with the true geometry). What works instead:

- The A4 sheet (sheet.py): fitted as a known pattern, so each of its black-square corners
  is identified in each camera without any matching. Gives a camera's pose relative to the
  sheet; two cameras that both see it are tied together through it.
- Vertical edges (door frame, wall corners, radiator, box sides): each camera alone. The
  plane through the camera and a vertical segment contains the world's vertical, which
  fixes the camera's tilt and roll: exactly what the small marker gets worst. Which segments
  are vertical is decided from the current pose and its uncertainty, then refined.
- Corners both cameras agree on, on any surface: every plausible pair inside the epipolar
  band the pose uncertainty allows is a candidate, and only those explained by the placement
  that explains the most (corners, edges, vanishing points, the sheet) are used
  (consensus.py). Ambiguous: none are used.

Edges between two views alone can't help: any two viewing planes meet in some 3D line, so
a matched pair of edges says nothing about where the cameras are. They help when they meet
in a corner (counted as a corner), lie on a known object (the sheet's squares), or have a
known direction (vertical).

All of it is computed on each camera's median of recent frames: a moving robot or person
vanishes from the median and noise drops, so the corners are steadier than in one frame.
Work runs in a background thread; LiveCal takes the result when it is ready.
"""
import threading
import time

import cv2
import numpy as np

from . import cornerfilters as cf
from .sheet import SheetModel

Z = np.array([0.0, 0.0, 1.0])
SEG_PX = 0.7          # line-segment endpoint noise (px), LSD on a median image
CORNER_PX = 1.0       # matched-corner noise (px)


def _dir_to_vp(m, v):
    """Image direction (rad, mod pi) from points m (n,2) toward the homogeneous point v."""
    dx, dy = v[0] - m[:, 0] * v[2], v[1] - m[:, 1] * v[2]
    return np.arctan2(dy, dx)


def vertical_segments(segs, cam, sigma_ang=0.0, false_rate=0.05, with_mask=False):
    """Segments that are vertical in the world, given the camera's current pose and its angle
    uncertainty (rad). Returns each one's interpretation-plane normal (camera coordinates)
    and that normal's noise, for the bundle adjustment.

    A vertical edge's image points at the vertical vanishing point. The vanishing point is
    looked for only within 3 sigma of the predicted vertical: pairs of long segments propose
    one, and the proposal with the most supporting edge length wins. A segment supports a
    proposal if it points there within 3 sigma AND that test is selective: a line of random
    direction would pass it under `false_rate` of the time. Near the vanishing point the
    second fails, because there every line points at it: on 6 Dec 2026 long cardboard edges
    next to a wrongly predicted vanishing point (inside cam1's picture) were taken as
    vertical and dragged cam1 to look 70 deg down. The chosen direction is not returned:
    only the segments are, and the bundle adjustment weighs them against everything else."""
    none = (np.zeros((0, 3)), np.zeros(0)) + ((np.zeros(len(segs), bool),) if with_mask else ())
    if len(segs) == 0:
        return none
    Ki = np.linalg.inv(cam.K)
    a = np.c_[segs[:, 0], np.ones(len(segs))] @ Ki.T
    b = np.c_[segs[:, 1], np.ones(len(segs))] @ Ki.T
    n = np.cross(a, b)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    d_seg = segs[:, 1] - segs[:, 0]
    L = np.linalg.norm(d_seg, axis=1)
    m = segs.mean(1)
    sig_dir = np.sqrt(2 * SEG_PX ** 2) / L            # segment direction noise (rad)
    phi_seg = np.arctan2(d_seg[:, 1], d_seg[:, 0])

    def test(d, sigma):
        """Segments pointing at d's vanishing point within 3 sigma, where that test is selective."""
        phi_vp = _dir_to_vp(m, cam.K @ d)
        diff = np.abs((phi_seg - phi_vp + np.pi / 2) % np.pi - np.pi / 2)
        sw = np.zeros(len(segs))                     # swing of the direction to the VP if d tilts by sigma
        for ax in (np.array([1.0, 0, 0]), np.array([0, 1.0, 0])):
            e = np.cross(ax, d)
            if np.linalg.norm(e) < 1e-9:
                continue
            dphi = np.abs((_dir_to_vp(m, cam.K @ (d + sigma * e / np.linalg.norm(e))) - phi_vp + np.pi / 2)
                          % np.pi - np.pi / 2)
            sw += dphi ** 2
        gate = 3 * np.sqrt(sig_dir ** 2 + sw)
        return (diff < gate) & (2 * gate / np.pi < false_rate)

    d0 = cam.R @ Z                                   # predicted world vertical, camera coordinates
    cone = 3 * sigma_ang + np.radians(0.5)
    # Vanishing-point hypotheses from pairs of long segments, within the prior cone; the one
    # whose selective supporters add up to the most edge length wins. Its own uncertainty is
    # that of a two-segment intersection: about the longer segments' direction noise.
    cand = np.nonzero(np.abs(n @ d0) < np.sin(cone) + 3 * 2 * SEG_PX / L)[0]
    cand = cand[np.argsort(-L[cand])][:40]
    best, best_score = None, 0.0
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            h = np.cross(n[cand[i]], n[cand[j]])
            if np.linalg.norm(h) < 1e-6:
                continue
            h /= np.linalg.norm(h)
            h = h if h @ d0 > 0 else -h
            if np.arccos(np.clip(h @ d0, -1, 1)) > cone:
                continue
            sup = test(h, float(np.median(sig_dir[cand[[i, j]]])) * 2)
            sc = L[sup].sum()
            if sc > best_score:
                best, best_score = sup, sc
    if best is None or best.sum() < 3:
        return none
    sig = 2 * SEG_PX / L                              # plane-normal noise: endpoint noise over half length
    return (n[best], sig[best]) + ((best,) if with_mask else ())


def _explained(r):
    """What a placement search's winner explains beyond the sheet (which fits either way):
    matched points, edges between them, edge pairs and vanishing points. 0 if ambiguous."""
    if r is None or r["ambiguous"]:
        return 0
    return int(r["n_points"] - r["n_fixed_kept"] + 2 * len(r.get("edges") or ()) + r["n_lines"] + r["n_vps"])


class SceneEvidence:
    """Keeps each camera's median of recent frames and works out, in the background, what the
    cameras can agree on. LiveCal reads `result` (and `version`, bumped per new result)."""

    def __init__(self, cfg, cams, n_frames=15, every_s=1.0, log=print):
        from .markers import make_board
        self.cams = cams
        self.sheet = SheetModel(make_board(cfg))
        self.n_frames = n_frames
        self.every_s = every_s
        self.buf = [[] for _ in cams]
        self.last_add = 0.0
        self.prev_sheet = [None] * len(cams)
        self.full_sheet_t = [0.0] * len(cams)        # last full sheet search per camera
        self.result = None
        self.version = 0
        self.busy = False
        self.log = log
        self.lock = threading.Lock()

    def reset(self, k=None):
        """A camera moved (or the map restarted): forget its frames and its sheet."""
        with self.lock:
            for j in range(len(self.cams)) if k is None else [k]:
                self.buf[j] = []
                self.prev_sheet[j] = None

    def add(self, grays, now, lc):
        """Feed the newest grey frames (one per camera); starts a background pass when due."""
        if now - self.last_add < self.every_s:
            return
        self.last_add = now
        with self.lock:
            for k, g in enumerate(grays):
                if g is None:
                    continue
                self.buf[k].append(g)
                del self.buf[k][:-self.n_frames]
        if not self.busy and all(len(b) >= min(5, self.n_frames) for b in self.buf):
            self.busy = True
            snap = dict(R=[c.R.copy() for c in self.cams], t=[c.t.copy() for c in self.cams],
                        reg=list(lc.registered), sig=[lc.sigma[k] for k in range(len(self.cams))],
                        gen=lc.scene_gen,
                        alt={k: (a["R"].copy(), a["t"].copy()) for k, a in getattr(lc, "flip_pending", {}).items()})
            threading.Thread(target=self._run, args=(snap,), daemon=True).start()

    def medians(self):
        with self.lock:
            return [np.median(np.stack(b), 0).astype(np.uint8) if b else None for b in self.buf]

    def _run(self, snap):
        try:
            self.result_now(snap)
        except Exception as e:                       # never take the live loop down
            self.log(f"[scene] pass failed: {e!r}")
        finally:
            self.busy = False

    def result_now(self, snap):
        """One pass over the median images (also usable directly, without the thread)."""
        from .geometry import Camera
        med = self.medians()
        cams = []
        for k, c in enumerate(self.cams):              # copies at the snapshot's poses
            cc = Camera(c.name, c.K, np.zeros(5), c.size, snap["R"][k], snap["t"][k])
            cams.append(cc)
        out = dict(sheet=[None] * len(cams), vert=[None] * len(cams), pairs=[], t=time.time(),
                   gen=snap.get("gen", 0), segs=[None] * len(cams), consensus={},
                   med_segs=[None] * len(cams))
        for k, g in enumerate(med):
            if g is None:
                continue
            out["med_segs"][k] = cf.segments(g)              # for display: steadier than one frame's
            r = self.sheet.fit(g, prev=self.prev_sheet[k])
            # Each pass starts from the last fit and keeps it if the picture still scores 90% of
            # what it did. A wrong fit locks itself in that way: 9 Dec, cam1 took a skewed fit of
            # 11 of the 18 squares (score 0.39) while the sheet was hard to see, kept it all run,
            # and cam2 could never be placed through it (a clean fit later scored 0.91). So once
            # a minute per camera (1.5-3 s on this thread) the whole search runs again as well,
            # and the better-scoring fit is kept.
            if self.prev_sheet[k] is not None and time.time() - self.full_sheet_t[k] >= 60:
                self.full_sheet_t[k] = time.time()
                f = self.sheet.fit(g)
                if f is not None and (r is None or f["ncc"] > r["ncc"]):
                    r = f
            self.prev_sheet[k] = r
            out["sheet"][k] = r
            if snap["reg"][k]:
                sg = snap["sig"][k]
                segs = cf.segments(g)
                n, s, used = vertical_segments(segs, cams[k], 0.0 if sg is None else sg[1] + 0.02, with_mask=True)
                out["vert"][k] = (n, s)
                out["segs"][k] = segs[used]                     # for display
        reg = [k for k in range(len(cams)) if snap["reg"][k]]
        for a in range(len(reg)):
            for b in range(a + 1, len(reg)):
                i, j = reg[a], reg[b]
                r = self._consensus(cams[i], cams[j], med[i], med[j], snap["sig"][i], snap["sig"][j],
                                    out["sheet"][i], out["sheet"][j])
                out["consensus"][(i, j)] = r
                if r is not None and not r["ambiguous"] and len(r["kept"][0]):
                    out["pairs"].append((i, j, *r["kept"], r["band"]))
        # a provisional sheet orientation (livecal.flip_pending): search the other one too
        out["flip_check"] = {}
        for k, (R_alt, t_alt) in (snap.get("alt") or {}).items():
            others = [j for j in reg if j != k]
            if not others or med[k] is None:
                continue
            j = others[0]
            i_, j_ = (k, j) if k < j else (j, k)
            r_cur = out["consensus"].get((i_, j_))
            alt = [Camera(c.name, c.K, np.zeros(5), c.size, c.R, c.t) for c in cams]
            alt[k] = Camera(cams[k].name, cams[k].K, np.zeros(5), cams[k].size, R_alt, t_alt)
            r_alt = self._consensus(alt[i_], alt[j_], med[i_], med[j_], snap["sig"][i_], snap["sig"][j_],
                                    out["sheet"][i_], out["sheet"][j_])
            out["flip_check"][k] = (_explained(r_cur), _explained(r_alt))
            self.log(f"[scene] {cams[k].name} sheet orientation: as placed explains {_explained(r_cur)}, "
                     f"turned round {_explained(r_alt)} (points and lines beyond the sheet)")
        with self.lock:
            self.result = out
            self.version += 1

    def _consensus(self, c1, c2, g1, g2, s1, s2, sh1, sh2):
        """Corner pairs from the placement that explains the most of what both cameras see
        (consensus.py), on any surface; the sheet's identified corners count as known pairs."""
        from .app import auto_region
        from .consensus import consensus, sheet_pairs
        lo, hi = auto_region([c1, c2], max_range=3.0)
        return consensus(c1, c2, g1, g2, s1, s2, lo, hi, log=self.log, fixed=sheet_pairs(sh1, sh2, c1, c2))

    def _corner_pairs(self, c1, c2, g1, g2, s1, s2):
        """Corners both views agree on, searched within 3 sigma of the epipolar line, where
        sigma combines the corners' noise and how far the poses' uncertainty can move the line
        (f * (angle + position / distance), both cameras)."""
        from .app import auto_region
        from .dynamic_obstacles import DynamicObstacles
        lo, hi = auto_region([c1, c2], max_range=3.0)
        mid = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0])

        def px(c, s):
            if s is None:
                return 0.0
            return c.K[0, 0] * (s[1] + s[0] / max(np.linalg.norm(c.centre - mid), 0.3))
        band = 3 * np.sqrt(2 * CORNER_PX ** 2 + px(c1, s1) ** 2 + px(c2, s2) ** 2)
        dyn = DynamicObstacles(lo, hi)
        dyn.update(c1, c2, g1, g2, 0.0, lo=lo, hi=hi, epi_px=band)
        u1, u2 = dyn.last["matched"]
        if len(u1) == 0:
            return None
        return np.asarray(u1, float), np.asarray(u2, float), float(band)

"""Numbers on what the two cameras think is the same thing.

Every line segment HQ found is drawn thin and grey. Each edge or corner that HQ paired
between two cameras gets a number, drawn in both cameras' pictures with the same number, so
a wrong pair shows as one number sitting on different things in the two pictures:

  lines    edge pairs (consensus.py, median frames; before that, this frame's edge matcher)
  rings    corner pairs kept: the placement that explains the most explains them; these
           place the cameras
  x        rejected: a pair the current placement would have taken, that the winning
           placement doesn't explain (grey, thin, number with an x)
  dots     corners the obstacle map matched this tick (no numbers: they change every tick)

A pair keeps its number from frame to frame while it is still found (Numberer); a new pair
takes the smallest free number.
"""
import cv2
import numpy as np

from .edges import match_and_triangulate, side_colours
from .geometry import wide_blur

# 12 well-separated BGR colours; number n uses PALETTE[n % 12]
PALETTE = [(60, 60, 255), (0, 200, 255), (60, 220, 60), (255, 160, 40), (255, 60, 255), (0, 255, 255),
           (255, 255, 80), (40, 120, 255), (180, 120, 255), (120, 255, 180), (255, 120, 120), (200, 200, 200)]


def match_edges(c1, c2, img1, img2, segs1, segs2, lo, hi, min_px=25, most=150):
    """Edge pairs between two placed cameras: list of (segment in 1, segment in 2). Only the
    `most` longest segments of at least min_px each (the matcher is O(n1 n2))."""
    def pick(s):
        s = np.asarray(s, float).reshape(-1, 2, 2)
        L = np.linalg.norm(s[:, 1] - s[:, 0], axis=1)
        s = s[L >= min_px]
        return s[np.argsort(-np.linalg.norm(s[:, 1] - s[:, 0], axis=1))[:most]]
    s1, s2 = pick(segs1), pick(segs2)
    if not len(s1) or not len(s2):
        return []
    pr = match_and_triangulate(c1, s1, c2, s2, lo, hi, side_colours(img1, s1), side_colours(img2, s2),
                               return_pairs=True)
    return [(s1[i], s2[j]) for i, j, _ in pr]


class Numberer:
    """Gives each pair the number it had last time, if it is still there: a corner pair whose
    points both moved less than `px`, an edge pair whose midpoints both moved less than `px`
    and turned less than `deg`. New pairs take the smallest free number; a pair missing for
    `keep` updates in a row gives its number up."""

    def __init__(self, px=10.0, deg=8.0, keep=3):
        self.px, self.deg, self.keep = px, deg, keep
        self.tracks = []                                  # dict(kind, a, b, g1, g2, n, miss)

    def _same(self, t, kind, a, b, g1, g2):
        if t["kind"] != kind or t["a"] != a or t["b"] != b:
            return False
        if kind in ("ring", "sheet"):
            return np.linalg.norm(t["g1"] - g1) < self.px and np.linalg.norm(t["g2"] - g2) < self.px
        for s, u in ((t["g1"], g1), (t["g2"], g2)):
            if np.linalg.norm(s.mean(0) - u.mean(0)) > self.px:
                return False
            d1, d2 = s[1] - s[0], u[1] - u[0]
            c = abs(d1 @ d2) / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-9)
            if np.degrees(np.arccos(min(1.0, c))) > self.deg:
                return False
        return True

    def assign(self, pairs):
        """pairs: list of (kind, cam a, cam b, geometry in a, geometry in b, kept). Returns
        their numbers, in order."""
        used, out = set(), []
        for kind, a, b, g1, g2, ok in pairs:
            g1, g2 = np.asarray(g1, float), np.asarray(g2, float)
            t = next((t for t in self.tracks if id(t) not in used and self._same(t, kind, a, b, g1, g2)), None)
            if t is None:
                taken = {x["n"] for x in self.tracks}
                n = next(k for k in range(1, len(taken) + 2) if k not in taken)
                t = dict(kind=kind, a=a, b=b, n=n, miss=0)
                self.tracks.append(t)
            t.update(g1=g1, g2=g2, miss=0)
            used.add(id(t))
            out.append(t["n"])
        for t in self.tracks:
            if id(t) not in used:
                t["miss"] += 1
        self.tracks = [t for t in self.tracks if t["miss"] < self.keep]
        return out


def number(n_cams, i, j, edges=(), corners=None, consensus=None, numberer=None):
    """Per camera, the list of (kind, geometry, number, kept) to draw.
    edges: (seg in i, seg in j) pairs matched this frame (used when there is no consensus yet);
    corners: (points in i, points in j), row-aligned, the obstacle map's matches this tick:
    drawn as dots without numbers (they change every tick);
    consensus: {(a, b): consensus.py result}: its edge pairs and corner pairs, each kept (the
    winning placement explains it) or rejected (it doesn't).
    numberer: a Numberer, so a pair keeps its number from one frame to the next."""
    pairs = []
    have = {k: r for k, r in (consensus or {}).items() if r is not None}
    if not have:
        pairs += [("edge", i, j, s1, s2, True) for s1, s2 in edges]
    for (a, b), r in have.items():
        pairs += [("edge", a, b, s1, s2, ok) for s1, s2, ok in r["line_pairs"]]
        for key, ok in (("kept", True), ("rejected", False)):
            pairs += [("ring", a, b, p1, p2, ok) for p1, p2 in zip(*r[key])]
        # the sheet's corners: paired by the known pattern, not matched, but numbered too
        pairs += [("sheet", a, b, p1, p2, True) for p1, p2 in zip(*(r.get("sheet_kept") or ((), ())))]
        # edges between matched points (junctions.edges_between): each end is a numbered
        # point; an end only one camera sees is extrapolated, and drawn only in that camera
        for e in r.get("edges") or ():
            pairs.append(("edge3", a, b, np.asarray(e["seg1"], float), np.asarray(e["seg2"], float), e["shown"]))
    numberer = numberer or Numberer()
    key = tuple(sorted((k, id(r)) for k, r in have.items())) if have else None
    if key is not None and getattr(numberer, "last_key", None) == key:
        nums = numberer.last_nums                         # same scene result: same numbers
    else:
        nums = numberer.assign(pairs)
        numberer.last_key, numberer.last_nums = key, nums
    out = [[] for _ in range(n_cams)]
    for (kind, a, b, g1, g2, ok), n in zip(pairs, nums):
        if kind == "edge3":
            # shown: does each camera see the far end? if not, its piece runs to where its
            # edge leaves the picture, and the far point is not drawn there
            out[a].append(("edge", g1, n, True))
            out[b].append(("edge", g2, n, True))
            continue
        out[a].append((kind, g1, n, ok))
        out[b].append((kind, g2, n, ok))
    if corners is not None:
        for p1, p2 in zip(*corners):
            out[i].append(("corner", p1, None, True))
            out[j].append(("corner", p2, None, True))
    return out


def _put(img, text, org, col, scale):
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def draw(img, segs, items, scale=1.0, font=0.38, summary=None):
    """All segments thin grey; the numbered matches on top, each number in its colour next to
    its edge (midpoint) or corner. Rejected ones (the winning placement doesn't explain them)
    are drawn thin with an x before the number. Every number is drawn, overlapping or not,
    so each can be found in both pictures."""
    S = lambda p: (int(round(p[0] * scale)), int(round(p[1] * scale)))
    for a, b in np.asarray(segs, float).reshape(-1, 2, 2):
        cv2.line(img, S(a), S(b), (120, 120, 120), 1, cv2.LINE_AA)
    counts = {}
    for kind, g, n, ok in sorted(items, key=lambda it: it[3]):        # rejected first, kept on top
        col = (255, 220, 0) if n is None else PALETTE[n % len(PALETTE)] if ok else (150, 150, 150)
        counts[kind, ok] = counts.get((kind, ok), 0) + 1
        w = 2 if ok else 1
        if kind == "edge":
            a, b = g
            cv2.line(img, S(a), S(b), col, w, cv2.LINE_AA)
            d = (b - a) / max(np.linalg.norm(b - a), 1e-6)
            m = np.array(S((a + b) / 2), float) + 8 * np.array([-d[1], d[0]])
        else:
            if kind == "corner":
                cv2.circle(img, S(g), 3, col, -1, cv2.LINE_AA)
            elif kind == "sheet":
                cv2.circle(img, S(g), 3, col, 1, cv2.LINE_AA)
            elif ok:
                cv2.circle(img, S(g), 6, col, 2, cv2.LINE_AA)
            else:
                cv2.drawMarker(img, S(g), col, cv2.MARKER_TILTED_CROSS, 9, 1, cv2.LINE_AA)
            m = np.array(S(g), float) + (6, -6)
        if n is None:
            continue
        t = str(n) if ok else f"x{n}"
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, font, 1)
        x0 = int(np.clip(m[0] - tw / 2, 0, img.shape[1] - tw - 1))
        y0 = int(np.clip(m[1] + th / 2, th + 1, img.shape[0] - 2))
        _put(img, t, (x0, y0), col, font)
    c = lambda k, ok: counts.get((k, ok), 0)
    line = (f"kept {c('ring', True)} points (rings), {c('edge', True)} edges between points, {c('sheet', True)} "
            f"sheet corners (small rings); rejected (x) "
            f"{c('ring', False)} points; {c('corner', True)} map corners (dots)")
    _put(img, line, (6, img.shape[0] - 8), (230, 230, 230), 0.4)
    if summary:
        _put(img, summary, (6, img.shape[0] - 24), (230, 230, 230), 0.4)
    return img


def _floor_H(cam):
    """Homography from floor points (x, y, 1), z = 0, to the camera's pixels."""
    return cam.K @ np.c_[cam.R[:, 0], cam.R[:, 1], cam.t]


def extend_with_other(v, scale, cam, others, margin=0.35, max_m=6.0):
    """Put camera `cam`'s picture v (already drawn on, scaled by `scale`) in the middle of a
    bigger canvas, and fill the canvas round it with what the other placed cameras see,
    carried into this camera's view through the floor plane (z = 0), using both placements.

    Only the floor carries over correctly: anything standing on it (box, wall, door frame) is
    smeared away from the other camera, the taller the more. So the fill is labelled, faded,
    and blurred by how far the placements' uncertainty can move it (fog where unsure). Inside
    the picture's own frame nothing is replaced; the other camera's field of view is outlined.

    others: list of (camera, its undistorted image, pose sigma px here). Returns the canvas
    and the offset (x, y) of v's top-left corner in it."""
    h, w = v.shape[:2]
    mx, my = int(w * margin), int(h * margin)
    W, Ht = w + 2 * mx, h + 2 * my
    canvas = np.zeros((Ht, W, 3), np.uint8)
    T = np.array([[scale, 0, mx], [0, scale, my], [0, 0, 1.0]])   # cam pixels -> canvas
    # canvas pixel -> floor point, to tell where the floor is in front of the cameras and near
    Hk = T @ _floor_H(cam)
    Hinv = np.linalg.inv(Hk)
    ys, xs = np.mgrid[0:Ht, 0:W].astype(np.float32)
    P = np.stack([xs, ys, np.ones_like(xs)], -1) @ Hinv.T
    Xf = P[..., :2] / P[..., 2:3]
    Xw = np.concatenate([Xf, np.zeros(Xf.shape[:2] + (1,), np.float32)], -1)
    z_k = (Xw @ cam.R.T + cam.t)[..., 2]
    ok_k = (z_k > 0.05) & (np.linalg.norm(Xf - cam.centre[:2], axis=-1) < max_m)
    for oc, img, sig_px in others:
        Hjk = Hk @ np.linalg.inv(_floor_H(oc))
        warped = cv2.warpPerspective(img, Hjk, (W, Ht), flags=cv2.INTER_LINEAR, borderValue=0)
        inside = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), Hjk, (W, Ht), flags=cv2.INTER_NEAREST)
        z_j = (Xw @ oc.R.T + oc.t)[..., 2]
        ok = ok_k & (z_j > 0.05) & (inside > 0) & (np.linalg.norm(Xf - oc.centre[:2], axis=-1) < max_m)
        s = float(min(max(sig_px * scale, 0.0), 20.0))
        if s > 0.7:
            warped = wide_blur(warped, s)
        fill = (warped.astype(np.float32) * 0.75).astype(np.uint8)
        canvas[ok] = fill[ok]
        # the other camera's field of view, outlined (its picture's border, on the floor)
        ih, iw = img.shape[:2]
        border = np.concatenate([np.c_[np.linspace(0, iw, 60), np.zeros(60)], np.c_[np.full(60, iw), np.linspace(0, ih, 60)],
                                 np.c_[np.linspace(iw, 0, 60), np.full(60, ih)], np.c_[np.zeros(60), np.linspace(ih, 0, 60)]])
        q = np.c_[border, np.ones(len(border))] @ Hjk.T
        good = q[:, 2] > 0
        q = q[:, :2] / np.where(good, q[:, 2], 1)[:, None]
        pts = []
        for p, g in zip(q, good):
            u, vv = int(round(p[0])), int(round(p[1]))
            if g and 0 <= u < W and 0 <= vv < Ht and ok[vv, u]:
                pts.append((u, vv))
            else:
                if len(pts) > 1:
                    cv2.polylines(canvas, [np.int32(pts)], False, (0, 200, 255), 1, cv2.LINE_AA)
                pts = []
        if len(pts) > 1:
            cv2.polylines(canvas, [np.int32(pts)], False, (0, 200, 255), 1, cv2.LINE_AA)
        _put(canvas, f"around the frame: {oc.name}'s view carried over on the floor plane "
                     f"(only the floor is right; blurred +-{sig_px:.0f} px for placement uncertainty)",
             (6, Ht - 8), (0, 200, 255), 0.42)
    canvas[my:my + h, mx:mx + w] = v
    # this camera's own frame, and where the other's field of view crosses into it
    cv2.rectangle(canvas, (mx - 1, my - 1), (mx + w, my + h), (255, 255, 255), 1)
    for oc, img, _ in others:
        Hjk = Hk @ np.linalg.inv(_floor_H(oc))
        ih, iw = img.shape[:2]
        border = np.c_[np.r_[np.linspace(0, iw, 60), np.full(60, iw), np.linspace(iw, 0, 60), np.zeros(60)],
                       np.r_[np.zeros(60), np.linspace(0, ih, 60), np.full(60, ih), np.linspace(ih, 0, 60)]]
        q = np.c_[border, np.ones(len(border))] @ Hjk.T
        pts = []
        for p in q:
            if p[2] <= 0:
                pts = []
                continue
            u, vv = p[:2] / p[2]
            X = Hinv @ np.array([u, vv, 1.0])
            fx_, fy_ = X[:2] / X[2]
            inside_v = mx <= u < mx + w and my <= vv < my + h
            near = np.hypot(fx_ - oc.centre[0], fy_ - oc.centre[1]) < max_m
            if inside_v and near:
                pts.append((int(u), int(vv)))
            else:
                if len(pts) > 1:
                    cv2.polylines(canvas, [np.int32(pts)], False, (0, 200, 255), 1, cv2.LINE_AA)
                pts = []
        if len(pts) > 1:
            cv2.polylines(canvas, [np.int32(pts)], False, (0, 200, 255), 1, cv2.LINE_AA)
    return canvas, (mx, my)

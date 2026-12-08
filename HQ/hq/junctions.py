"""Points from where edges meet, matched between two cameras together with their edges.

A detected line segment ends for one of three reasons:
- it meets another edge (a box corner, skirting meeting a door frame, a square's corner):
  a real point in the room, which both cameras should see in the same place;
- it runs out of the picture (cut): where the picture stops, not the edge;
- its contrast fades, or something passes in front: an end that wanders.
Only the first makes a point. Where two segments' lines cross within a few pixels of an end
of one of them (L: both end there; T: one passes through) there is a junction, located by
crossing the two fitted lines (a fraction of a pixel, against about one for a corner
detector). Ends within a few pixels of the picture border are cut and never make a point.

Matching a junction across the cameras tests the point and each of its edges: the point
must lie in the other camera's epipolar band, and each edge must cover its partner's, edge
by edge (one-to-one), where coverage maps each point of one edge through its epipolar line
onto the other edge's line and asks whether it lands within that edge's visible extent. A
cut end extends that extent without limit on its side: the edge goes on out of view.

Edges are then built between matched points (edges_between): an edge pair whose two ends
are both matched points is a 3D edge between them. Where one camera sees an edge's end as a
junction and the other camera's copy of the edge runs out of its picture, the end is put in
3D where the visible camera's ray through it meets the plane of the other camera's edge
(the edge's own direction carries it there); it is drawn only in the camera that sees it.
"""
import cv2
import numpy as np

from . import cornerfilters as cf

BORDER_PX = 6.0       # an end this close to the picture's edge (or its black corners) is cut
END_PX = 6.0          # a line crossing this close to a segment's end meets it there
GAP_FRAC = 0.15       # ... or this fraction of the segment's length, if more
BRIDGE_FRAC = 0.6     # ... or up to this fraction, if the image shows the edge carries on (_continues)
BRIDGE_PX = 30.0      # ... or this many px: a short last piece of a broken edge (the sheet's bottom-left
                      # corner in cam2: a 20 px piece stopping 19 px short of it)
MIN_ANGLE = 15.0      # deg: lines meeting at less than this give a poorly located crossing


def _hom(p):
    return np.c_[p, np.ones(len(p))]


def _join_pairs(s, ang_deg, off_px, gap_px):
    """Candidate joins: (i, j, residual, merged segment) for pairs whose four ends lie within
    off_px of the line through the outermost two, with a gap under gap_px."""
    a, b = s[:, 0], s[:, 1]
    d = b - a
    L = np.linalg.norm(d, axis=1)
    u = d / np.maximum(L, 1e-9)[:, None]
    I, J = np.nonzero(np.triu(np.abs(u @ u.T) > np.cos(np.radians(ang_deg)), 1))
    if not len(I):
        return I, J, np.zeros(0), np.zeros((0, 2, 2))
    E = np.stack([a[I], b[I], a[J], b[J]], 1)                 # (m, 4, 2)
    t = ((E - a[I][:, None]) * u[I][:, None]).sum(-1)
    r = np.arange(len(I))
    A = E[r, np.argmin(t, 1)]
    B = E[r, np.argmax(t, 1)]
    dAB = B - A
    nAB = np.stack([-dAB[:, 1], dAB[:, 0]], 1) / np.maximum(np.linalg.norm(dAB, axis=1), 1e-9)[:, None]
    res = np.abs(((E - A[:, None]) * nAB[:, None]).sum(-1)).max(1)
    ti = np.sort(t[:, :2], 1)
    tj = np.sort(t[:, 2:], 1)
    gap = np.maximum(tj[:, 0] - ti[:, 1], ti[:, 0] - tj[:, 1])   # < 0 where they overlap
    ok = (res < off_px) & (gap < gap_px)
    return I[ok], J[ok], res[ok], np.stack([A, B], 1)[ok]


def _join(s, ang_deg=8.0, off_px=2.0, gap_px=40.0):
    """Join collinear pieces of one edge (the detector breaks an edge where its contrast dips).
    Two segments are pieces of one edge when all four of their ends lie within off_px of the
    line through the outermost two, and the gap between them is under gap_px. (Until 8 Dec 2026
    this asked for directions within 3 deg and the other piece's ends within 1.5 px of each
    one's own line. A short piece's direction is poor: 1 px of end noise on 18 px is 3 deg, so
    on the real frames 40% of the ends that met nothing had a piece carrying on 1.1 px off the
    line, 2.3 deg across, that was never joined.) ang_deg only prunes pairs that obviously
    differ. Joined greedily, closest fit first, a segment at most once per round, and the
    joined segment tested again next round: a gentle curve (the robot's rim) stops growing
    where its ends leave the line, instead of being chained into one straight edge."""
    s = np.asarray(s, float).reshape(-1, 2, 2)
    for _ in range(12):
        if len(s) < 2:
            break
        I, J, res, M = _join_pairs(s, ang_deg, off_px, gap_px)
        if not len(I):
            break
        used = np.zeros(len(s), bool)
        merged = []
        for k in np.argsort(res):
            i, j = I[k], J[k]
            if used[i] or used[j]:
                continue
            used[i] = used[j] = True
            merged.append(M[k])
        s = np.concatenate([s[~used], np.array(merged)])
    return s


# LSD thresholds. 1.0 and 0.5 find 1.7-2x the real edge length of OpenCV's defaults (2.0, 0.7)
# on averaged frames, and edges end at junctions far more often (narrative section 46), but
# give 1.7x the segments, and finding and pairing junctions then took a placement pass from
# ~15 s to minutes (2 passes in 8 minutes of replay, against 31; 8-9 Dec 2026). Defaults kept
# until junction finding is faster; pass quant/density to detect() or segments() to use them.
LSD_QUANT, LSD_DENSITY = 2.0, 0.7
LSD_SENSITIVE = dict(quant=1.0, density=0.5)


def detect(g, up=2, clahe=True, join=True, min_len=12, join_gap=40.0, quant=LSD_QUANT, density=LSD_DENSITY):
    """Line segments with some preprocessing: contrast equalised locally (CLAHE: faint and
    shadowed edges), LSD tuned for faint edges (quant, density), the picture doubled (edges of small things, like the sheet's 10-15 px
    squares, get enough pixels), and collinear pieces joined. Pixel coordinates of g."""
    h = g
    if clahe:
        h = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(h)
    if up > 1:
        h = cv2.resize(h, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    s = cf.segments(h, min_len * up, quant=quant, density=density) / up
    if join and len(s):
        s = _join(s, gap_px=join_gap)
    return s


def segments(g, min_len=12, **kw):
    """Segments of a (median) image, with each end's cut flag (n, 2). The picture's own edge
    is not an edge in the room: the line detector finds it (the frame, and the black corners
    undistortion leaves), and lines meeting it made junctions all along the border (7 Dec
    2026). So the picture's valid area is everything but the black areas touching the border, shrunk by
    BORDER_PX; a segment lying along its edge is dropped, and an end outside it is cut."""
    s = detect(g, min_len=min_len, **kw)
    h, w = g.shape[:2]
    # black areas touching the border are outside the picture (undistortion's corners); black
    # inside it is content (the sheet's squares, the marker)
    n, lab = cv2.connectedComponents((g <= 2).astype(np.uint8))
    edge_labels = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    outside = np.isin(lab, edge_labels[edge_labels > 0])
    valid = (~outside).astype(np.uint8)
    valid[:1, :] = valid[-1:, :] = 0
    valid[:, :1] = valid[:, -1:] = 0
    k = int(2 * BORDER_PX + 1)
    inner = cv2.erode(valid, np.ones((k, k), np.uint8)) > 0

    def inside(p):
        u = np.clip(np.round(p[:, 0]).astype(int), 0, w - 1)
        v = np.clip(np.round(p[:, 1]).astype(int), 0, h - 1)
        return inner[v, u]
    if not len(s):
        return s, np.zeros((0, 2), bool)
    mid = inside(s.mean(1))
    q1 = inside(s[:, 0] * 0.75 + s[:, 1] * 0.25)
    q3 = inside(s[:, 0] * 0.25 + s[:, 1] * 0.75)
    s = s[mid | q1 | q3]                                     # drop segments along the picture's edge
    cut = np.stack([~inside(s[:, 0]), ~inside(s[:, 1])], 1)
    return s, cut


def _continues(gf, seg, p, X, off=2.5, n=7, frac=1 / 3):
    """Does the brightness step across segment `seg` carry on from its end p to X? Samples the
    step at n points along the gap and along the segment itself; the gap must step the same
    way, at least `frac` of the segment's own step, at every sample."""
    if gf is None:
        return False
    d = seg[1] - seg[0]
    nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)

    def step(pts):
        h, w = gf.shape
        q1 = pts + off * nrm
        q2 = pts - off * nrm
        v = lambda q: gf[np.clip(np.round(q[:, 1]).astype(int), 0, h - 1), np.clip(np.round(q[:, 0]).astype(int), 0, w - 1)]
        return v(q1) - v(q2)
    own = np.median(step(seg[0] + np.linspace(0.1, 0.9, n)[:, None] * d))
    if abs(own) < 4:
        return False
    gap = step(p + np.linspace(0.1, 1.0, n)[:, None] * (X - p))
    return bool(np.all(gap * np.sign(own) > frac * abs(own)))


def find(segs, cut, g=None):
    """Junctions: list of dict(p=(2,), lines=[(segment, end)]), end 0/1 where the segment
    ends at the junction, -1 where it passes through (T)."""
    n = len(segs)
    if n < 2:
        return []
    a, b = segs[:, 0], segs[:, 1]
    d = b - a
    L = np.linalg.norm(d, axis=1)
    u = d / L[:, None]
    lines = np.cross(_hom(a), _hom(b))                       # homogeneous lines
    # how far short of a crossing an edge may stop and still meet it there: the detector
    # stops edges early where contrast dips near a corner (the sheet's bottom-left corner in
    # cam2, 7 Dec 2026, was missed at a fixed 6 px)
    G = np.maximum(END_PX, GAP_FRAC * L)
    if g is not None:                                        # longer gaps, if the image shows the edge goes on
        G = np.maximum(G, np.maximum(BRIDGE_FRAC * L, BRIDGE_PX))
    gf = None if g is None else g.astype(np.float32)
    found = []
    for e in (0, 1):
        P = segs[:, e]                                       # this end of every segment
        # distance from each end to every other segment, extended by its gap
        t = ((P[:, None, :] - a[None]) * u[None]).sum(-1)
        tc = np.clip(t, -G[None], (L + G)[None])
        near = np.linalg.norm(P[:, None, :] - (a[None] + tc[..., None] * u[None]), axis=-1) < G[:, None]
        np.fill_diagonal(near, False)
        near &= ~cut[:, e][:, None]
        for i, j in zip(*np.nonzero(near)):
            ang = np.degrees(np.arccos(min(1.0, abs(u[i] @ u[j]))))
            if ang < MIN_ANGLE:
                continue
            X = np.cross(lines[i], lines[j])
            if abs(X[2]) < 1e-9:
                continue
            X = X[:2] / X[2]
            gi = np.linalg.norm(X - P[i])
            if gi > G[i]:
                continue
            if gi > max(END_PX, GAP_FRAC * L[i]) and not _continues(gf, segs[i], P[i], X):
                continue
            tj = (X - a[j]) @ u[j]
            if tj < -G[j] or tj > L[j] + G[j]:
                continue
            short_j = max(END_PX, GAP_FRAC * L[j])
            if (tj < -short_j and not _continues(gf, segs[j], a[j], X)) or                     (tj > L[j] + short_j and not _continues(gf, segs[j], b[j], X)):
                continue
            # which end of j the crossing is at, or neither (T: j passes through). Judged with
            # j's short gap, not the bridging one: with an image, the bridging gap is 0.6 of the
            # length, more than half, so every crossing counted as an end and no T was ever
            # found (8 Dec 2026)
            if tj < short_j:
                ej = 0
            elif tj > L[j] - short_j:
                ej = 1
            else:
                ej = -1
            if ej >= 0 and cut[j, ej]:
                continue
            found.append((X, [(int(i), e), (int(j), ej)]))
    # merge junctions within 3 px (Y junctions, and each L found from both of its ends)
    out = []
    for X, ls in found:
        for o in out:
            if np.linalg.norm(o["p"] - X) < 3.0:
                o["pts"].append(X)
                for l in ls:
                    if all(l[0] != m[0] for m in o["lines"]):
                        o["lines"].append(l)
                    elif l[1] >= 0:                          # prefer "ends here" over "passes"
                        o["lines"] = [(m[0], l[1]) if m[0] == l[0] and m[1] < 0 else m for m in o["lines"]]
                o["p"] = np.mean(o["pts"], 0)
                break
        else:
            out.append(dict(p=X, lines=list(ls), pts=[X]))
    for o in out:
        del o["pts"]
    return out


EXT_PX = 60.0         # an edge that meets nothing is carried on along its line at most this far ...
EXT_FRAC = 1.0        # ... or this fraction of its own length, if less


def free_ends(segs, cut, J):
    """(segment, end) pairs that end in the picture and meet nothing: no junction holds them as
    an end, and they are not cut. A segment passing through a junction (T) still has two free
    ends of its own."""
    held = {(s_, e) for j in J for s_, e in j["lines"] if e >= 0}
    return [(i, e) for i in range(len(segs)) for e in (0, 1) if not cut[i, e] and (i, e) not in held]


def extend(segs, cut, J, g=None, max_px=EXT_PX, max_frac=EXT_FRAC):
    """Close edges that meet nothing (8 Dec 2026). An edge in the room is where two faces meet,
    so it ends where it meets another edge; an end that meets nothing in the picture is an edge
    whose last part is too faint to detect (a dark corner, low contrast), not an edge that stops.
    Each free end is carried on along its own line to the first crossing with another edge
    (at least MIN_ANGLE across): either with that edge itself (within its seen extent, give or
    take END_PX), or with that edge's own extension where it is free too (both faded). The
    carry is limited to min(max_px, max_frac x the edge's length): an edge seen for 20 px is not
    guessed to run on for 200. The new junction gets gap = the longest distance carried, so
    how far it was inferred travels with it. Returns J plus the new junctions (merged with
    old ones within 3 px)."""
    n = len(segs)
    free = free_ends(segs, cut, J)
    if n < 2 or not free:
        return J
    a, b = segs[:, 0], segs[:, 1]
    d = b - a
    L = np.linalg.norm(d, axis=1)
    u = d / L[:, None]
    lines = np.cross(_hom(a), _hom(b))
    lim = np.minimum(max_px, np.maximum(END_PX, max_frac * L))
    is_free = np.zeros((n, 2), bool)
    for i, e in free:
        is_free[i, e] = True
    H, W = (None, None) if g is None else g.shape[:2]
    found = []
    for i, e in free:
        P = segs[i, e]
        fwd = u[i] if e == 1 else -u[i]                   # carrying on past this end
        X = np.cross(lines[i][None], lines)                # crossings with every line
        ok = np.abs(X[:, 2]) > 1e-9
        ok[i] = False
        ok &= np.abs(u @ u[i]) < np.cos(np.radians(MIN_ANGLE))
        Xp = np.where(ok[:, None], X[:, :2] / np.where(ok, X[:, 2], 1.0)[:, None], np.nan)
        s_i = (Xp - P) @ fwd                               # how far past i's end
        ok &= (s_i > 0) & (s_i <= lim[i])
        tj = ((Xp - a) * u).sum(1)
        # on j as seen (give or take END_PX), or past one of j's free ends within j's own limit
        on_j = (tj >= -END_PX) & (tj <= L + END_PX)
        past0 = (tj < -END_PX) & (-tj <= lim) & is_free[:, 0]
        past1 = (tj > L + END_PX) & (tj - L <= lim) & is_free[:, 1]
        ok &= on_j | past0 | past1
        if g is not None:
            x, y = Xp[:, 0], Xp[:, 1]
            ins = (x > BORDER_PX) & (x < W - BORDER_PX) & (y > BORDER_PX) & (y < H - BORDER_PX)
            ok &= np.where(ins, True, False)
            idx = np.nonzero(ok)[0]
            dark = g[np.clip(np.round(y[idx]).astype(int), 0, H - 1), np.clip(np.round(x[idx]).astype(int), 0, W - 1)] <= 2
            ok[idx[dark]] = False                          # the black corners undistortion leaves
        if not ok.any():
            continue
        j = int(np.nanargmin(np.where(ok, s_i, np.nan)))
        t = tj[j]
        short_j = max(END_PX, GAP_FRAC * L[j])
        ej = 0 if t < short_j else (1 if t > L[j] - short_j else -1)
        if ej >= 0 and cut[j, ej]:
            continue
        gap = max(s_i[j], -t if t < 0 else (t - L[j] if t > L[j] else 0.0))
        found.append((Xp[j], [(int(i), e), (j, ej)], float(gap)))
    out = [dict(o, lines=list(o["lines"]), gap=o.get("gap", 0.0)) for o in J]
    for X, ls, gap in found:
        for o in out:
            if np.linalg.norm(o["p"] - X) < 3.0:
                for l in ls:
                    if all(l[0] != m[0] for m in o["lines"]):
                        o["lines"].append(l)
                    elif l[1] >= 0:
                        o["lines"] = [(m[0], l[1]) if m[0] == l[0] and m[1] < 0 else m for m in o["lines"]]
                if o["gap"] > 0:                           # two inferred ones agreeing: keep the shorter carry
                    o["gap"] = min(o["gap"], gap)
                break
        else:
            out.append(dict(p=X, lines=list(ls), gap=gap))
    return out


def points_and_arms(g, extend_ends=True, up=2):
    """For the live map: junctions of picture g (found, plus inferred if extend_ends) as points
    (n, 2), and their arms as segments (m, 2, 2) from the junction to each edge's far end."""
    segs, cut = segments(g, up=up)
    J = find(segs, cut, g)
    if extend_ends:
        J = extend(segs, cut, J, g)
    P = np.array([j["p"] for j in J]).reshape(-1, 2)
    arms = [(j["p"], q) for j in J for _, q, _ in _arms(j, segs, cut)]
    return P, np.array(arms, float).reshape(-1, 2, 2)


def _arms(j, segs, cut):
    """A junction's edges as arms leaving it: (segment index, far point, far end cut?).
    A segment passing through gives two arms."""
    arms = []
    for s, e in j["lines"]:
        if e >= 0:
            arms.append((s, segs[s, 1 - e], bool(cut[s, 1 - e])))
        else:
            arms.append((s, segs[s, 0], bool(cut[s, 0])))
            arms.append((s, segs[s, 1], bool(cut[s, 1])))
    return arms


def _cover(F, p1, q1, open1, p2, q2, slack_px, n=9):
    """Fraction of camera 2's arm p2->q2 whose epipolar lines (in image 1) cross camera 1's
    arm line within the arm p1->q1 (beyond q1 without limit if open1: cut there), allowing
    slack_px for the placement's uncertainty. None when the arm runs along the epipolar
    lines (then the test can't tell)."""
    d1 = q1 - p1
    L1 = np.linalg.norm(d1)
    if L1 < 1:
        return None
    line1 = np.cross([*p1, 1.0], [*q1, 1.0])
    xs = p2 + np.linspace(0, 1, n)[:, None] * (q2 - p2)
    l = _hom(xs) @ F                                         # epipolar lines in image 1 (F^T x2)
    X = np.cross(l, line1)
    ok = np.abs(X[:, 2]) > 1e-9
    if ok.sum() < n // 2:
        return None
    Y = X[ok, :2] / X[ok, 2:]
    t = (Y - p1) @ d1 / L1 ** 2
    # an arm nearly along the epipolar direction maps its points to wild places: skip it
    if np.ptp(t) > 50:
        return None
    s = slack_px / L1
    return float(np.mean((t > -s) & (open1 | (t < 1 + s))))


def match_arms(F, arms1, arms2, p1, p2, slack_px, min_cover=0.5):
    """One-to-one pairing of two junctions' arms: list of (a, b) where arm a (camera 1) and
    arm b (camera 2) cover each other (both ways), best first. Arms the test can't judge
    are left unpaired."""
    sc = []
    for a, (sa, qa, ca) in enumerate(arms1):
        for b, (sb, qb, cb) in enumerate(arms2):
            c12 = _cover(F, p1, qa, ca, p2, qb, slack_px)
            c21 = _cover(F.T, p2, qb, cb, p1, qa, slack_px)
            if c12 is None or c21 is None or min(c12, c21) < min_cover:
                continue
            sc.append((min(c12, c21), a, b))
    sc.sort(reverse=True)
    used1, used2, out = set(), set(), []
    for s, a, b in sc:
        if a in used1 or b in used2:
            continue
        used1.add(a); used2.add(b); out.append((a, b))
    return out


def cover_batch(F, P1, Q1, O1, P2, Q2, slack_px, n=7):
    """_cover for many arm pairs at once (rows): NaN where the test can't tell."""
    d1 = Q1 - P1
    L1 = np.linalg.norm(d1, axis=1)
    l1 = np.stack([P1[:, 1] - Q1[:, 1], Q1[:, 0] - P1[:, 0], P1[:, 0] * Q1[:, 1] - P1[:, 1] * Q1[:, 0]], 1)
    ts = np.linspace(0, 1, n)
    xs = P2[:, None, :] + ts[None, :, None] * (Q2 - P2)[:, None, :]          # (m, n, 2)
    l = xs @ F[:2] + F[2][None, None]                                        # x2^T F: lines in image 1
    X0 = l[..., 1] * l1[:, None, 2] - l[..., 2] * l1[:, None, 1]
    X1 = l[..., 2] * l1[:, None, 0] - l[..., 0] * l1[:, None, 2]
    X2 = l[..., 0] * l1[:, None, 1] - l[..., 1] * l1[:, None, 0]
    good = np.abs(X2) > 1e-9
    X2s = np.where(good, X2, 1.0)
    Y = np.stack([X0 / X2s, X1 / X2s], -1)
    t = ((Y - P1[:, None]) * d1[:, None]).sum(-1) / np.maximum(L1, 1e-9)[:, None] ** 2
    t = np.where(good, t, np.nan)
    s = (slack_px / np.maximum(L1, 1e-9))[:, None]
    inside = (t > -s) & (O1[:, None] | (t < 1 + s))
    frac = np.where(good, inside, False).sum(1) / n
    spread = np.nanmax(t, 1) - np.nanmin(t, 1)
    bad = (L1 < 1) | (good.sum(1) < n // 2) | ~(spread <= 50)
    return np.where(bad, np.nan, frac)


def candidates(F, J1, J2, segs1, cut1, segs2, cut2, band, slack_px, per=3, min_cover=0.5):
    """Junction pairs within the epipolar band whose arms pair up (at least two pairs, one to
    one, each covering the other both ways). Returns i, j (junction indices), score (arms
    paired, less the epipolar distance as a fraction of the band: for ranking), and the arm
    pairings. All arm tests of all pairs run as one batch (cover_batch)."""
    if not J1 or not J2:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0), []
    P1 = np.array([j["p"] for j in J1]); P2 = np.array([j["p"] for j in J2])
    l = _hom(P1) @ F.T
    l /= np.linalg.norm(l[:, :2], axis=1, keepdims=True)
    D = np.abs(l @ _hom(P2).T)
    A1 = [_arms(j, segs1, cut1) for j in J1]
    A2 = [_arms(j, segs2, cut2) for j in J2]
    rows = []                                                  # (pair index, arm a, arm b)
    pa, pb = np.nonzero(D < band)
    for k, (a, b) in enumerate(zip(pa, pb)):
        for x in range(len(A1[a])):
            for y in range(len(A2[b])):
                rows.append((k, a, b, x, y))
    if not rows:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0), []
    R = np.array(rows)
    p1 = P1[R[:, 1]]; p2 = P2[R[:, 2]]
    q1 = np.array([A1[a][x][1] for _, a, _, x, _ in rows]); o1 = np.array([A1[a][x][2] for _, a, _, x, _ in rows])
    q2 = np.array([A2[b][y][1] for _, _, b, _, y in rows]); o2 = np.array([A2[b][y][2] for _, _, b, _, y in rows])
    c12 = cover_batch(F, p1, q1, o1, p2, q2, slack_px)
    c21 = cover_batch(F.T, p2, q2, o2, p1, q1, slack_px)
    c = np.fmin(c12, c21)
    ok = c >= min_cover                                        # NaN compares False
    I, Jx, S, M = [], [], [], []
    for k in np.unique(R[ok, 0]):
        sel = np.nonzero(ok & (R[:, 0] == k))[0]
        sel = sel[np.argsort(-c[sel])]
        u1, u2, m = set(), set(), []
        for r in sel:
            x, y = R[r, 3], R[r, 4]
            if x in u1 or y in u2:
                continue
            u1.add(x); u2.add(y); m.append((int(x), int(y)))
        if len(m) >= 2:
            a, b = pa[k], pb[k]
            I.append(a); Jx.append(b); S.append(len(m) - D[a, b] / band); M.append(m)
    I, Jx, S = np.array(I, int), np.array(Jx, int), np.array(S, float)
    keep = np.zeros(len(I), bool)
    for a in np.unique(I):
        k = np.nonzero(I == a)[0]
        keep[k[np.argsort(-S[k])[:per]]] = True
    return I[keep], Jx[keep], S[keep], [m for m, kk in zip(M, keep) if kk]


def _plane(cam, p, q):
    """The plane through camera centre and image line pq: (n, d) with n.X + d = 0 (world)."""
    r1, r2 = cam.ray(np.array([p, q], float))
    n = np.cross(r1, r2)
    n /= np.linalg.norm(n)
    return n, -n @ cam.centre


def _ray_plane(cam, p, plane):
    r = cam.ray(np.array([p], float))[0]
    n, d = plane
    den = n @ r
    if abs(den) < 1e-9:
        return None
    s = -(n @ cam.centre + d) / den
    return None if s <= 0 else cam.centre + s * r


def edges_between(c1, c2, J1, J2, segs1, cut1, segs2, cut2, pairs, arm_pairs, X):
    """3D edges from matched junctions. pairs: (i, j) kept junction pairs, arm_pairs their arm
    pairings, X their 3D points. For each paired arm: if its far ends are junctions that are
    themselves a kept pair, the edge runs between the two points; if the far end is a junction
    in one camera and cut in the other, it is extrapolated (the seeing camera's ray meets the
    other camera's edge plane) and shown only in the seeing camera; otherwise it is not
    returned. Returns list of dict(A, B (3D), seg1, seg2 (image pieces to draw, None where
    that end is out of view), ends=(k_a, k_b) indices into pairs or -1, shown=(bool, bool))."""
    A1 = [_arms(j, segs1, cut1) for j in J1]
    A2 = [_arms(j, segs2, cut2) for j in J2]
    at1 = {}                                                  # (segment, end) -> junction, camera 1
    for k, j in enumerate(J1):
        for s, e in j["lines"]:
            if e >= 0:
                at1[s, e] = k
    at2 = {}
    for k, j in enumerate(J2):
        for s, e in j["lines"]:
            if e >= 0:
                at2[s, e] = k
    pair_of = {(i, j): n for n, (i, j) in enumerate(pairs)}
    seen, out = set(), []
    for n, ((i, j), arms) in enumerate(zip(pairs, arm_pairs)):
        for a, b in arms:
            s1, q1, cut_1 = A1[i][a]
            s2, q2, cut_2 = A2[j][b]
            e1 = 0 if np.allclose(segs1[s1, 0], q1) else 1
            e2 = 0 if np.allclose(segs2[s2, 0], q2) else 1
            k1, k2 = at1.get((s1, e1)), at2.get((s2, e2))
            key = None
            if k1 is not None and k2 is not None and (k1, k2) in pair_of:
                m = pair_of[k1, k2]
                key = tuple(sorted((n, m)))
                if key in seen:
                    continue
                out.append(dict(A=X[n], B=X[m], seg1=(J1[i]["p"], J1[k1]["p"]), seg2=(J2[j]["p"], J2[k2]["p"]),
                                ends=(n, m), shown=(True, True)))
            elif k1 is not None and cut_2:
                B = _ray_plane(c1, J1[k1]["p"], _plane(c2, J2[j]["p"], q2))
                if B is None:
                    continue
                key = (n, "1", k1)
                out.append(dict(A=X[n], B=B, seg1=(J1[i]["p"], J1[k1]["p"]), seg2=(J2[j]["p"], q2),
                                ends=(n, -1), shown=(True, False)))
            elif k2 is not None and cut_1:
                B = _ray_plane(c2, J2[k2]["p"], _plane(c1, J1[i]["p"], q1))
                if B is None:
                    continue
                key = (n, "2", k2)
                out.append(dict(A=X[n], B=B, seg1=(J1[i]["p"], q1), seg2=(J2[j]["p"], J2[k2]["p"]),
                                ends=(n, -1), shown=(False, True)))
            if key is not None:
                seen.add(key)
    return out

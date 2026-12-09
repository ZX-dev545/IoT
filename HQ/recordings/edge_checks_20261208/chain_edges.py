"""Join neighbouring runs into edges, choosing heights jointly, then build each edge in 3D from both
cameras' edge pixels.

1. Neighbours: two runs are neighbours if an end pixel of one touches (within 1.5 px, i.e. the
   8 surrounding pixels) an end pixel of the other: they are consecutive pieces of one traced curve.
2. How far apart may neighbours' heights be? If the curve were a vertical edge in the room, moving
   d px along it in cam1 changes height by d / v, where v = px per cm that a vertical line
   moves in cam1 at that spot (from cam1's geometry). Any real edge changes height no faster than a
   vertical one, so |z_i - z_j| <= d / v + 1 cm (the sweep's step) is "compatible".
3. Each run has a score per height, log-likelihood -cost^2 / 2 sigma^2, plus a "not matched"
   state scored as a cost of 2 sigma (-2). Neighbouring runs in incompatible states (different
   heights beyond step 2, or one matched and one not) pay a break penalty B. Heights for all runs are
   chosen together to maximise the total (max-product belief propagation along the curves).
4. Chains = connected neighbours in compatible matched states. A chain's evidence = sum over its
   runs of (score at its height - score of "not matched").
5. B and the evidence needed are not picked by hand: the same is run on the control (cam2's edges
   shifted 37/23 px, where nothing can truly match), and the table shows how many runs survive in
   each, so the chance share is measured.
6. 3D: every pixel of a kept chain is put on its run's plane (height interpolated smoothly along the
   chain between run middles); its cam2 partner (the nearest cam2 edge pixel where it lands) is
   put on the same plane; the two positions are averaged. Then straightened to within the 3D
   uncertainty of a pixel (sigma px at that distance).
"""
import runpy, sys, os, io, contextlib, json
import numpy as np, cv2
from scipy.spatial import cKDTree
OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
sys.argv = ["x", os.environ["TMPJPG"]]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(OUT + "outline_match.py")
globals().update(g)
COST_REAL, COST_CTRL = COST.copy(), CS.copy()
E2, gx2, gy2 = edges(G[1])
dist2, lab2 = cv2.distanceTransformWithLabels((E2 == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
lab_xy = np.zeros((lab2.max() + 1, 2), np.float32); zy, zx = np.nonzero(E2 > 0); lab_xy[lab2[zy, zx]] = np.c_[zx, zy]
nZ = len(zs); U = nZ

# --- 1. neighbours ---
ends = np.array([[r[0], r[-1]] for r in runs], float)        # (n, 2, 2)
EP = ends.reshape(-1, 2); owner = np.repeat(np.arange(len(runs)), 2)
pairs = set()
for a, b in cKDTree(EP).query_pairs(1.5):
    i, j = owner[a], owner[b]
    if i != j: pairs.add((min(i, j), max(i, j)))
pairs = sorted(pairs)
nb = [[] for _ in runs]
for i, j in pairs: nb[i].append(j); nb[j].append(i)

# --- 2. how fast a vertical edge changes height in cam1, px per cm, at each run's middle ---
mid = np.array([r[len(r) // 2] for r in runs], float)
X = lift(mid, 0.10)
v = np.linalg.norm(c1.project(X + [0, 0, 0.01])[0] - c1.project(X)[0], axis=1)
dmax = {}
for i, j in pairs:
    d = np.linalg.norm(mid[i] - mid[j])
    dmax[(i, j)] = d / (0.5 * (v[i] + v[j])) / 100 + 0.01     # metres
# --- corners: a run's end that comes within CORNER_R px of another traced curve (not a neighbour).
# Canny's thinning leaves the pixels near a corner unreliable for about one blur width (2 x 1.5 px),
# so curves that meet at a corner in the room often stop up to ~3 px short of each other here.
CORNER_R = float(os.environ.get("CORNER_R", 3.0))
ptree = cKDTree(P1)
clinks = set()
if CORNER_R > 0:
    for i, r in enumerate(runs):
        for e in (r[0], r[-1]):
            for k in ptree.query_ball_point(e.astype(float), CORNER_R):
                j = int(RID[k])
                if j != i and j not in nb[i]: clinks.add((min(i, j), max(i, j)))
# ...and along the end's own direction up to the blur's full reach (3 x 1.5 px = 4.5 px): a curve that
# runs into a corner stops short along its own line, so only that line is searched that far.
CORNER_EXT = float(os.environ.get("CORNER_EXT", 4.5))
if CORNER_EXT > 0:
    for i, r in enumerate(runs):
        if len(r) < 4: continue
        for e, inner in ((r[0], r[3]), (r[-1], r[-4])):
            d = (e - inner).astype(float); d /= np.linalg.norm(d) + 1e-9
            for t in np.arange(1.0, CORNER_EXT + 1e-9, 0.5):
                hit = [int(RID[k]) for k in ptree.query_ball_point(e + t * d, 1.0)]
                hit = [j for j in hit if j != i and j not in nb[i]]
                if hit:
                    for j in set(hit): clinks.add((min(i, j), max(i, j)))
                    break
# ...and rounded / not-quite-meeting corners: two free run ends whose straight lines (fitted to each
# end run) cross at more than 30 degrees (the corner definition used throughout) at a point no more
# than JOIN_R px beyond either end. Blur rounds a corner off, so the traced curves stop before the
# true corner, which is where their straight parts would meet.
JOIN_R = float(os.environ.get("JOIN_R", 9))
EP_TOUCH = set()
for a, b in cKDTree(EP).query_pairs(1.5):
    if owner[a] != owner[b]: EP_TOUCH.update((a, b))


def end_line(r, w):
    P = r.astype(float); c = P.mean(0); u = np.linalg.svd(P - c)[2][0]
    o = (P[-1] - P[0]) if w == 1 else (P[0] - P[-1])
    if u @ o < 0: u = -u
    return (P[0] if w == 0 else P[-1]), u


joins = {}
if JOIN_R > 0:
    ENDS = [(i, w, *end_line(runs[i], w)) for i in range(len(runs)) if len(runs[i]) >= 5 for w in (0, 1) if 2 * i + w not in EP_TOUCH]
    et = cKDTree(np.array([e for _, _, e, _ in ENDS]))
    for a, b in et.query_pairs(2 * JOIN_R + 2):
        i, wi, ei, ui = ENDS[a]; j, wj, ej, uj = ENDS[b]
        if i == j or j in nb[i]: continue
        if abs(ui @ uj) > np.cos(np.radians(30)): continue
        s_, t_ = np.linalg.solve(np.array([ui, -uj]).T, ej - ei)
        if -1 <= s_ <= JOIN_R and -1 <= t_ <= JOIN_R:
            key = (min(i, j), max(i, j)); joins[key] = (ei + s_ * ui, {i: wi, j: wj})
            clinks.add(key)
print(f"corner joins (free ends whose lines cross within {JOIN_R:g} px past both): {len(joins)}")
clinks = sorted(clinks)
for i, j in clinks:
    if (i, j) not in dmax:
        dmax[(i, j)] = np.linalg.norm(mid[i] - mid[j]) / (0.5 * (v[i] + v[j])) / 100 + 0.01
print(f"corner links (an end within {CORNER_R:g} px of another curve): {len(clinks)}")
print(f"runs {len(runs)}, neighbour pairs {len(pairs)}; a vertical edge moves {np.median(v):.2f} px per cm in cam1 (median), "
      f"so neighbours may differ by up to {100 * np.median(list(dmax.values())):.0f} cm (median)")


def bp(COSTX, B, iters=12):
    L = np.zeros((len(runs), nZ + 1))
    L[:, :nZ] = -COSTX ** 2 / (2 * sigma ** 2); L[:, U] = -2.0
    msg = {}
    for i, j in pairs: msg[(i, j)] = np.zeros(nZ + 1); msg[(j, i)] = np.zeros(nZ + 1)

    def send(i, j):
        h = L[i] + sum(msg[(k, i)] for k in nb[i] if k != j)
        w = int(np.floor(dmax[(min(i, j), max(i, j))] / 0.01 + 1e-9))
        hz = h[:nZ]
        # best compatible height within +-w steps (sliding max), else best anything minus B
        pad = np.concatenate([np.full(w, -np.inf), hz, np.full(w, -np.inf)])
        win = np.lib.stride_tricks.sliding_window_view(pad, 2 * w + 1).max(1)
        out = np.empty(nZ + 1)
        out[:nZ] = np.maximum(win, h.max() - B)
        out[U] = max(h[U], h.max() - B)
        return out - out.max()
    for _ in range(iters):
        new = {(i, j): send(i, j) for (i, j) in msg}
        msg = new
    bel = L + np.array([sum((msg[(k, i)] for k in nb[i]), np.zeros(nZ + 1)) for i in range(len(runs))])
    st = bel.argmax(1)
    # chains: neighbours both matched and compatible
    parent = list(range(len(runs)))
    def f(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i, j in list(pairs) + list(clinks):
        if st[i] != U and st[j] != U and abs(zs[st[i]] - zs[st[j]]) <= dmax[(i, j)] + 1e-9:
            parent[f(i)] = f(j)
    root = np.array([f(i) for i in range(len(runs))])
    gain = np.where(st != U, L[np.arange(len(runs)), st] - L[:, U], 0.0)
    ev = {}
    for i in np.nonzero(st != U)[0]: ev[root[i]] = ev.get(root[i], 0.0) + gain[i]
    globals()['LAST_BEL'] = bel
    return st, root, ev, gain


def kept(st, root, ev, T):
    return np.array([st[i] != U and ev.get(root[i], 0) >= T for i in range(len(runs))])


print("\nHow many runs survive (real vs control, where every survivor is chance):")
print("B (break penalty) | evidence needed T | real runs kept | control runs kept | share genuine (1 - control/real)")
res = {}
for B in (1.0, 2.0, 4.0):
    sr = bp(COST_REAL, B); sc_ = bp(COST_CTRL, B); res[B] = sr
    for T in (0, 2, 4, 8, 16):
        kr, kc = kept(*sr[:3], T).sum(), kept(*sc_[:3], T).sum()
        print(f"{B:>4} | {T:>3} | {kr:>5} | {kc:>5} | {100 * (1 - kc / max(kr, 1)):.0f}%")
print(f"(for comparison, single runs with best cost <= 0.5 sigma: real {np.sum(COST_REAL.min(1) <= .5 * sigma)}, control {np.sum(COST_CTRL.min(1) <= .5 * sigma)})")

B, T = float(os.environ.get("CHAIN_B", 2.0)), float(os.environ.get("CHAIN_T", 8.0))


# --- 7. one cam2 edge, one cam1 edge (uniqueness) ---
# A point on a real edge shows up at one place in each picture, so one cam2 edge pixel can be the
# partner of only one cam1 edge. Where two kept chains claim the same cam2 pixels, one of them has
# its height wrong. Which one: the assignment with the lower total miss, i.e. compare
#   A keeps them + B's best miss without them   vs   B keeps them + A's best miss without them.
# The loser's runs may no longer use those pixels; heights are then chosen again. A conflict needs
# at least 5 shared cam2 pixels (half a run), so chains that merely meet at a corner don't count.
def cam2_set(E, gx, gy):
    ys, xs = np.nonzero(E); P = np.c_[xs, ys].astype(float)
    N = np.stack([gx[ys, xs], gy[ys, xs]], 1); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    return cKDTree(P), N


RUN_N = [N1[RID == i] for i in range(len(runs))]


def run_misses(i, z, tree, N2, forbid=frozenset()):
    """Per pixel of run i at height z: (miss in px, capped; partner cam2 pixel index or -1)."""
    r = runs[i].astype(float); H = floor_homography(c1, C2cam, z)
    Q = warp(H, r); Qn = warp(H, r + 2 * RUN_N[i]) - Q; Qn /= np.linalg.norm(Qn, axis=1, keepdims=True) + 1e-9
    d, j = tree.query(Q, k=8, distance_upper_bound=CAP)
    miss, part = np.full(len(r), CAP), np.full(len(r), -1)
    for k in range(len(r)):
        for dd, jj in zip(d[k], j[k]):
            if not np.isfinite(dd): break
            if jj in forbid: continue
            if Qn[k] @ N2[jj] > np.cos(np.radians(30)): miss[k], part[k] = dd, jj
            break
    return miss, part


def resolve(COSTX, Bx, tree, N2, rounds=4, verbose=False):
    COSTX = COSTX.copy(); forbid = [set() for _ in runs]; n_conf = 0
    for _ in range(rounds):
        st_, root_, ev_, _ = bp(COSTX, Bx)
        kp = kept(st_, root_, ev_, T)
        claims, cur = {}, {}
        for i in np.nonzero(kp)[0]:
            m, p = run_misses(i, zs[st_[i]], tree, N2, frozenset(forbid[i]))
            cur[i] = m.mean()
            for jj in p[(p >= 0) & (m <= 2 * sigma)]: claims.setdefault(int(jj), set()).add(i)
        shared = {}
        for jj, rs in claims.items():
            roots = {root_[i] for i in rs}
            if len(roots) < 2: continue
            for a in roots:
                for b in roots:
                    if a < b: shared.setdefault((a, b), set()).add(jj)
        changed = False
        for (a, b), px in sorted(shared.items(), key=lambda t: -len(t[1])):
            if len(px) < 5: continue
            ra = [i for i in np.nonzero(kp)[0] if root_[i] == a and any(jj in px for jj in run_misses(i, zs[st_[i]], tree, N2)[1])]
            rb = [i for i in np.nonzero(kp)[0] if root_[i] == b and any(jj in px for jj in run_misses(i, zs[st_[i]], tree, N2)[1])]
            if not ra or not rb: continue
            # each run's best miss and height if it may not use the shared pixels
            altc, altz = {}, {}
            for i in ra + rb:
                cz = [run_misses(i, z, tree, N2, frozenset(forbid[i] | px))[0].mean() for z in zs]
                altc[i], altz[i] = min(cz), zs[int(np.argmin(cz))]
            a_keeps = sum(cur[i] for i in ra) + sum(altc[i] for i in rb)
            b_keeps = sum(cur[i] for i in rb) + sum(altc[i] for i in ra)
            # how much more likely one explanation is than the other: same yardstick as the
            # height sweep, likelihood exp(-miss^2 / 2 sigma^2) per run, multiplied over the runs
            La = -(sum(cur[i] ** 2 for i in ra) + sum(altc[i] ** 2 for i in rb)) / (2 * sigma ** 2)
            Lb = -(sum(cur[i] ** 2 for i in rb) + sum(altc[i] ** 2 for i in ra)) / (2 * sigma ** 2)
            pa = 1 / (1 + np.exp(np.clip(Lb - La, -50, 50)))
            lose, win, p = (rb, ra, pa) if pa >= .5 else (ra, rb, 1 - pa)
            if verbose:
                print(f"  conflict: {len(px)} cam2 px claimed by chain of {len(ra)} runs at {100*np.median(zs[st_[ra]]):.0f} cm "
                      f"and chain of {len(rb)} runs at {100*np.median(zs[st_[rb]]):.0f} cm; total miss if first keeps {a_keeps:.1f} px, "
                      f"if second keeps {b_keeps:.1f} px -> {'second' if lose is rb else 'first'} gives way, "
                      f"probability that is right {p:.3f}{'  TOO CLOSE TO CALL' if p < P_CALL else ''}")
            if p < P_CALL:
                for i in win: flags[i] = (altz[i], p)            # where it would go if it gave way
                for i in lose: flags[i] = (zs[st_[i]], p)        # where it was before giving way
            for i in lose:
                if not px <= forbid[i]:
                    forbid[i] |= px; changed = True
                    COSTX[i] = [run_misses(i, z, tree, N2, frozenset(forbid[i]))[0].mean() for z in zs]
            n_conf += 1
        if not changed: break
    return COSTX, n_conf


# a conflict is "too close to call" when the likelier explanation has under 95% probability
# (the usual 2-standard-deviation level); both edges are then flagged and their other placement kept
P_CALL = 0.95
flags = {}


tree_r, N2_r = cam2_set(E2, gx2, gy2)
roll = lambda a: np.roll(np.roll(a, 37, 1), 23, 0)
tree_c, N2_c = cam2_set(roll(E2), roll(gx2), roll(gy2))
print("\nuniqueness (one cam2 edge pixel, one cam1 edge):")
COST_REAL_U, nr = resolve(COST_REAL, B, tree_r, N2_r, verbose=True)
real_flags = dict(flags); flags.clear()
COST_CTRL_U, nc = resolve(COST_CTRL, B, tree_c, N2_c)
ctrl_flags = dict(flags); flags.clear(); flags.update(real_flags)
sr = bp(COST_REAL_U, B); BEL_R = LAST_BEL
sc_ = bp(COST_CTRL_U, B); BEL_C = LAST_BEL
kr, kc = kept(*sr[:3], T).sum(), kept(*sc_[:3], T).sum()
print(f"conflicts settled: real {nr}, control {nc}. After: real runs kept {kr}, control {kc}, share genuine {100 * (1 - kc / max(kr, 1)):.0f}%")
res[B] = sr

st, root, ev, gain = res[B]
keep = kept(st, root, ev, T)
zrun = np.where(st != U, zs[np.minimum(st, nZ - 1)], np.nan)


# --- 8. face evidence ---
# A flat face (a box's top, the floor) at height z is bounded by edges at height z, and inside it
# the picture is even: the edge detector finds nothing there, in either camera. So a matched edge B
# too weak to keep on its own joins a kept edge A when, for most of B's pixels (more than half),
# the straight line from the pixel to the nearest pixel of A
#   - joins two heights that agree within 2 standard deviations of the two runs' height estimates,
#   - crosses no cam1 edge pixel, and
#   - warped into cam2 at those heights, crosses no cam2 edge pixel
# (the 2 px at each end, the edges themselves, are not checked).
def clean(E, a, b):
    n = int(np.ceil(np.linalg.norm(b - a)))
    if n < 5: return True
    t = np.linspace(0, 1, n + 1)[2:-2]
    q = np.round(a[None] + t[:, None] * (b - a)[None]).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < E.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < E.shape[0])
    if not ok.all(): return False
    return not E[q[:, 1], q[:, 0]].any()


def joint_sd(bel):
    """Height uncertainty after joining: spread of z under exp(belief), the belief being each run's
    own score plus what its neighbours pass on (so a run pinned by its neighbours gets a narrow one)."""
    b = bel[:, :nZ]; w = np.exp(b - b.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    m = (w * zs).sum(1)
    return np.sqrt((w * (zs - m[:, None]) ** 2).sum(1))


def face_support(st_, root_, ev_, keep_, E2map, bel):
    zr = np.where(st_ != U, zs[np.minimum(st_, nZ - 1)], np.nan)
    jsd = joint_sd(bel)
    kr = np.nonzero(keep_)[0]
    KP = np.concatenate([runs[i] for i in kr]).astype(float)
    KR = np.concatenate([np.full(len(runs[i]), i) for i in kr])
    kt = cKDTree(KP)
    keep2, root2 = keep_.copy(), root_.copy()
    weak = {}
    for i in np.nonzero((st_ != U) & ~keep_)[0]: weak.setdefault(root_[i], []).append(i)
    joined, links = 0, []
    for g_, ids in weak.items():
        votes = {}
        npx = 0
        for i in ids:
            for p in runs[i].astype(float):
                npx += 1
                d, k = kt.query(p, k=400)
                tried = set()
                for dd, kk in zip(d, k):
                    if not np.isfinite(dd): break
                    j = int(KR[kk])
                    if root_[j] in tried: continue          # each kept edge: its nearest pixel only
                    tried.add(root_[j])
                    if abs(zr[i] - zr[j]) > 2 * np.hypot(jsd[i], jsd[j]): continue
                    a2 = warp(floor_homography(c1, C2cam, zr[i]), p[None])[0]
                    b2 = warp(floor_homography(c1, C2cam, zr[j]), KP[kk][None])[0]
                    if clean(E1, p, KP[kk]) and clean(E2map, a2, b2):
                        votes[root_[j]] = votes.get(root_[j], 0) + 1
        if votes:
            best, nv = max(votes.items(), key=lambda t: t[1])
            if nv > npx / 2:
                for i in ids: keep2[i] = True; root2[i] = best
                joined += len(ids); links.append((ids, best, nv, npx))
    return keep2, root2, joined, links


keep, root, nj, flinks = face_support(st, root, ev, keep, E2, BEL_R)
stc, rootc, evc, _ = sc_
keepc = kept(stc, rootc, evc, T)
_, _, njc, _ = face_support(stc, rootc, evc, keepc, roll(E2), BEL_C)
print(f"face evidence: real {nj} runs joined to a kept edge across an even face (kept now {keep.sum()}); "
      f"control {njc} (kept now {keepc.sum() + njc}); share genuine {100 * (1 - (keepc.sum() + njc) / keep.sum()):.0f}%")
for ids, best, nv, npx in flinks:
    print(f"  joined runs {ids[:6]}{'...' if len(ids) > 6 else ''} at {100*np.median(zrun[ids]):.0f} cm: {nv} of {npx} pixels see an even face to the kept edge")
chains = {}
for i in np.nonzero(keep)[0]: chains.setdefault(root[i], []).append(i)
print(f"\nchosen B={B}, T={T}: {len(chains)} edges from {keep.sum()} runs")


# --- 6. order each chain's runs into paths, interpolate height, average both cameras ---
def order(ids):
    s = set(ids); adj = {i: [j for j in nb[i] if j in s] for i in ids}
    paths, used = [], set()
    starts = [i for i in ids if len(adj[i]) != 2] + list(ids)
    for a in starts:
        if a in used: continue
        p = [a]; used.add(a)
        while True:
            nx = [j for j in adj[p[-1]] if j not in used]
            if not nx: break
            p.append(nx[0]); used.add(nx[0])
        paths.append(p)
    return paths


def lift2(P, z):
    r = C2cam.ray(P.astype(float)); lam = (z - C2cam.centre[2]) / r[:, 2]
    return C2cam.centre + lam[:, None] * r


f1 = c1.K[0, 0]
edges3d, pix_edges, PATHS, PCHAIN = [], [], [], []
for cid, ids in enumerate(chains.values()):
    for p in order(ids):
        pts, zm, sm = [], [], []
        for k, i in enumerate(p):
            r = runs[i]
            if k > 0 and np.linalg.norm(pts[-1][-1] - r[0]) > np.linalg.norm(pts[-1][-1] - r[-1]): r = r[::-1]
            pts.append(r.astype(float))
        allp = np.concatenate(pts)
        # height: linear between run middles along the path (arc length)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(allp, axis=0), axis=1))]
        lens = np.cumsum([len(q) for q in pts]); mids = np.array([lens[k] - len(q) / 2 for k, q in enumerate(pts)]).astype(int)
        mids = np.clip(mids, 0, len(allp) - 1)
        zp = np.interp(arc, arc[mids], [zrun[i] for i in p])
        # beyond the middles of the path's end runs, follow those runs' own measured slope (a sloped
        # run's height changes along it; holding it flat would stop a vertical edge short of the floor)
        for end_run, sel in ((p[0], np.arange(len(allp)) < mids[0]), (p[-1], np.arange(len(allp)) > mids[-1])):
            rate = SLOPE[end_run, st[end_run]] * 0.01 / VPX[end_run]          # metres per px along the run
            if rate == 0 or not sel.any(): continue
            tmap = {tuple(q): t for q, t in zip(runs[end_run], T1[RID == end_run])}
            for k in np.nonzero(sel)[0]:
                t = tmap.get(tuple(allp[k].astype(int)))
                if t is not None: zp[k] = max(0.0, zrun[end_run] + rate * t)
        if 1176 in p:
            print(f"path with box 2's vertical edge: runs {p}; heights along it (cm) {np.round(100 * zp[::3], 1).tolist()}; "
                  f"slope of 1176: {SLOPE[1176, st[1176]]:+.0f} x vertical rate ({1 / VPX[1176]:.2f} cm per px)")
        PATHS.append([p, allp, zp]); PCHAIN.append(cid)
JSD = joint_sd(BEL_R)
# corners: where two kept edges join, both get the same 3D corner point. Height there: each side's
# height carried to the corner along its own trend (the change between its last two run middles,
# or its end run's slope), with its uncertainty growing with the distance carried; they must agree
# within 2 standard deviations, and the corner takes their inverse-variance mean (never below floor).
endof = {}
for pi, (p, allp, zp) in enumerate(PATHS):
    endof.setdefault(p[0], []).append((pi, 0)); endof.setdefault(p[-1], []).append((pi, 1))
pathof = {i: pi for pi, (p, _, _) in enumerate(PATHS) for i in p}


def carried(pi, side, X):
    """Height carried from the path's end run's middle to X along the change between its last two
    run middles (or, for a one-run path, the run's own slope); uncertainty grows with distance."""
    p, allp, zp = PATHS[pi]
    e = p[0] if side == 0 else p[-1]
    me = mid[e]; t = np.linalg.norm(X - me)
    if len(p) >= 2:
        e2 = p[1] if side == 0 else p[-2]
        dist = max(np.linalg.norm(me - mid[e2]), 1.0)
        g = (zrun[e] - zrun[e2]) / dist; sdg = np.hypot(JSD[e], JSD[e2]) / dist
    else:
        f = SLOPE[e, st[e]]
        r = runs[e].astype(float); tdir = (r[-1] - r[0]) / (np.linalg.norm(r[-1] - r[0]) + 1e-9)
        g = f * 0.01 / VPX[e] * np.sign((X - me) @ tdir) if f else 0.0; sdg = 0.0
    return zrun[e] + g * t, np.hypot(JSD[e], t * sdg)


add = {}
n_corner, n_reject = 0, 0
cand = []
for (i, j), (X, wh) in joins.items():
    ext = np.linalg.norm(X - EP[2 * i + wh[i]]) + np.linalg.norm(X - EP[2 * j + wh[j]])
    cand.append((ext, i, j, X, wh))
taken = set()
for ext, i, j, X, wh in sorted(cand, key=lambda c: c[0]):
    if i not in pathof or j not in pathof: continue
    sides = []
    for r_ in (i, j):
        hit = [(pi, sd_) for pi, sd_ in endof.get(r_, []) if (PATHS[pi][0][0] == r_ and sd_ == 0) or (PATHS[pi][0][-1] == r_ and sd_ == 1)]
        # the run's free end must be the path's end on that side
        best = None
        for pi, sd_ in hit:
            k = 0 if sd_ == 0 else len(PATHS[pi][1]) - 1
            if np.linalg.norm(PATHS[pi][1][k] - X) <= JOIN_R + 3: best = (pi, sd_)
        sides.append(best)
    if sides[0] is None or sides[1] is None or sides[0] in taken or sides[1] in taken: continue
    (za, sa), (zb, sb) = carried(*sides[0], X), carried(*sides[1], X)
    if abs(za - zb) > 2 * np.hypot(sa, sb) + 1e-9: n_reject += 1; continue
    wa, wb = 1 / max(sa, 1e-3) ** 2, 1 / max(sb, 1e-3) ** 2
    zX = max(0.0, (wa * za + wb * zb) / (wa + wb))
    for pi, sd_ in sides: add.setdefault((pi, sd_), (X, zX)); taken.add((pi, sd_))
    n_corner += 1
    if 1175 in (i, j) or 1191 in (i, j):
        print(f"box 2 top corner: joins runs {i} and {j} at cam1 px {np.round(X, 1).tolist()}: heights carried there "
              f"{100*za:.1f} +- {100*sa:.1f} and {100*zb:.1f} +- {100*sb:.1f} cm -> corner at {100*zX:.1f} cm")
print(f"corners drawn: {n_corner} (joins whose two heights disagreed, so not drawn: {n_reject})")

for pi, (p, allp, zp) in enumerate(PATHS):
    for sd_ in (0, 1):
        if (pi, sd_) in add:
            X, zX = add[(pi, sd_)]
            if sd_ == 0: allp = np.vstack([X[None], allp]); zp = np.r_[zX, zp]
            else: allp = np.vstack([allp, X[None]]); zp = np.r_[zp, zX]
    if True:
        X1 = np.array([lift(allp[k:k + 1], zp[k])[0] for k in range(len(allp))])
        # cam2 partner of each pixel: nearest cam2 edge pixel where it lands at that height
        X2 = np.full_like(X1, np.nan)
        for k in range(len(allp)):
            q = warp(floor_homography(c1, C2cam, zp[k]), allp[k:k + 1])[0]
            xi, yi = int(round(q[0])), int(round(q[1]))
            if 0 <= xi < W_ and 0 <= yi < H_ and dist2[yi, xi] <= 2 * sigma:
                X2[k] = lift2(lab_xy[lab2[yi, xi]][None], zp[k])[0]
        Xa = np.where(np.isnan(X2), X1, 0.5 * (X1 + X2))
        # straighten to within the 3D size of sigma px at this distance
        depth = np.median(np.linalg.norm(Xa - c1.centre, axis=1))
        tol = sigma * depth / f1
        simp = cv2.approxPolyDP((Xa[:, :2] * 1e4).astype(np.float32).reshape(-1, 1, 2), tol * 1e4, False).reshape(-1, 2) / 1e4
        idx = [int(np.argmin(np.linalg.norm(Xa[:, :2] - s, axis=1))) for s in simp]
        idx = sorted(set(idx))
        sd = float(np.mean([zsd[i] for i in p]))
        fl = [i for i in p if i in flags]
        ghost = [lift(runs[i][[0, len(runs[i]) // 2, -1]].astype(float), flags[i][0]).round(3).tolist() for i in fl]
        edges3d.append(dict(p=Xa[idx].round(3).tolist(), sd=round(sd, 3), n=len(p), both=float(np.mean(~np.isnan(X2[:, 0]))),
                            unc=round(min([flags[i][1] for i in fl], default=1.0), 3), nunc=len(fl), ghost=ghost,
                            chain=PCHAIN[pi], zsd=[round(float(JSD[i]), 4) for i in p]))
        pix_edges.append((allp, zp))
print(f"too close to call: {len(flags)} runs flagged (control: {len(ctrl_flags)}); edge paths containing them: {sum(1 for e in edges3d if e['nunc'])}")
print(f"{len(edges3d)} edge paths; {sum(len(e['p']) for e in edges3d)} corner points after straightening; "
      f"pixels with a cam2 partner averaged in: {100 * np.mean([e['both'] for e in edges3d]):.0f}% (mean over edges)")
hs = np.array([np.mean([q[2] for q in e["p"]]) for e in edges3d])
print(f"edges by mean height: floor 0-2 cm {np.sum(hs <= .02)}, 3-8 cm {np.sum((hs > .02) & (hs <= .08))}, 8-20 cm {np.sum((hs > .08) & (hs <= .2))}, over 20 cm {np.sum(hs > .2)}")
camfull = [dict(K=c.K.tolist(), R=c.R.tolist(), t=c.t.tolist()) for c in (c1, C2cam)]
json.dump(dict(edges=edges3d, cams=out3["cams"], camfull=camfull, run=run, tick=TICK, sigma=round(sigma, 2), B=B, T=T),
          open(os.environ.get("EDGE_JSON", OUT + "chain_edges_300.json"), "w"), separators=(",", ":"))
if os.environ.get("EDGE_NOPICS") == "1":     # HQ's live edge map: only the JSON is needed
    sys.exit(0)

# --- picture: kept chains in cam1 by height, everything else white ---
def col(z):
    return (255, 140, 40) if z <= .02 else ((60, 220, 60) if z <= .08 else ((0, 200, 255) if z <= .2 else (60, 60, 255)))
S_ = 1.5
for name, box, S_ in (("chain_edges_300.jpg", (0, 0, 800, 600), 1.5), ("chain_edges_300_box.jpg", (380, 280, 600, 420), 4), ("chain_edges_300_box2.jpg", (240, 235, 390, 315), 5)):
    x0, y0, x1, y1 = box
    v1 = cv2.resize((BGR[0][y0:y1, x0:x1] * .45).astype(np.uint8), None, fx=S_, fy=S_, interpolation=cv2.INTER_CUBIC)
    P = lambda Q: np.round((Q - [x0, y0]) * S_).astype(np.int32)
    for i, r in enumerate(runs):
        if not keep[i]: cv2.polylines(v1, [P(r.astype(float))], False, (255, 255, 255), 1)
    for allp, zp in pix_edges:
        for k in range(0, len(allp) - 1):
            cv2.line(v1, tuple(P(allp[k])), tuple(P(allp[k + 1])), col(zp[k]), max(2, int(S_ * .6)))
    for i in flags:
        for q in runs[i][::3]: cv2.circle(v1, tuple(P(q.astype(float))), max(2, int(S_ * .6)), (13, 85, 230), -1)
    b = np.full((54, v1.shape[1], 3), 30, np.uint8)
    cv2.putText(b, f"cam1. coloured = runs joined into edges (B={B}, T={T}), by height: blue floor 0-2 cm, green 3-8, yellow 8-20, red over 20",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(b, "white = runs not in any kept edge. orange dots = too close to call (the likelier of the two placements is under 95% probable)", (10, 42),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(OUT + name, np.vstack([v1, b]), [cv2.IMWRITE_JPEG_QUALITY, 90])

for i in (1254, 1255, 1256, 1175, 1176, 1177, 1191, 1199):
    print(f"box2 run {i}: joint sd {100*joint_sd(BEL_R)[i]:.1f} cm, chosen {'not matched' if st[i] == U else f'{100*zs[st[i]]:.0f} cm'}, group evidence {ev.get(root[i], 0):.1f}, kept {keep[i]}; corner links {[j for a, b in clinks for j in (a, b) if i in (a, b) and j != i]}")

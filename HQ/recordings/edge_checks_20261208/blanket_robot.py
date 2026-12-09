"""Blankets fired from the robot. The map (3D edges) comes from the fixed cameras; the blanket comes
from wherever the robot is, so it updates as the robot moves.

The blanket leaves a point at the robot (its centre, at the ToF sensor's height) and travels outward;
where it meets an object it is, locally, a sheet square-on to the robot's line of sight. An edge lying
across that line catches the sheet and the sheet wraps round it. An edge whose free end points along
the line of sight (towards or away from the robot) meets the sheet end-on and pokes straight through:
a spike (a cable, a rail). So, walking in from each free end of an edge, segments within ANGLE of the
robot's line of sight are spikes; everything else wraps. Spikes stick: once a segment has poked
through from a place the robot has been, starting from an end that touches no other edge at all, it
stays a spike from then on (no volume there). Spikes from ends that touch something (e.g. a box corner
seen end-on) only count from where the robot is now. ANGLE = 45 degrees: each piece is classed by
whichever it is closer to, along the line of sight or across it. (30 degrees, the corner tolerance, was
tried first: the cable by box 2 curves near the robot, where sight lines swing fast, and its last 15 cm
sat at 39 degrees, so it counted as "across" and held the cable's other side in place.)
An end counts as held only if something lying ACROSS the line of sight touches it (within 4.5 px in
cam1 at a compatible height): a cable's twin side, also pointing at the robot, does not hold it.

Closed form, as for the cameras: the region hidden from the robot behind the taut blanket is the convex
hull of the wrapping edge points plus each slid away from the robot along its line of sight.
  solid = hidden from the robot AND from both cameras AND above the floor
          (the robot's blanket shapes the side facing the robot; what the cameras see past the
          object clips its stream);
  fog   = hidden from both cameras but in front of the robot's taut blanket (nothing has seen
          whether it is empty).
Usage (from HQ/): python recordings/edge_checks_20261208/blanket_robot.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blanket_common import *
import manifold3d as m3d
from scipy.spatial import Delaunay
from scipy.spatial import cKDTree

ANGLE = float(os.environ.get("ANGLE", 45))
STICKY = os.environ.get("STICKY", "1") == "1"   # once a spike, always a spike
SPIKES_SEEN = set()                                 # (edge, segment) found to be spikes so far
TRAIL = os.environ.get("TRAIL", "fog")   # the stream behind each object counts as fog ("solid": old rule, it blocked most paths)
TOUCH = 4.5          # px in cam1: an edge end within one blur reach of another edge is joined, not free
STEP, FAR = 0.01, 10.0
CFG = json.load(open(HQ + "/config.json"))
EYE_H = CFG["tof"]["mount_mm"][2] / 1000           # 0.17 m
BODY = np.array(CFG["robot"]["body_mm"]) / 1000      # 0.23 x 0.168 x 0.16 m
rows = [json.loads(l) for l in open(f"{HQ}/{J['run']}/scene.jsonl")]
RB = rows[min(J["tick"], len(rows) - 1)].get("robot") or dict(centre=[0.0, 0.0], yaw=0.0)   # live map: may be unseen
ROBOT = np.array(RB.get("centre", RB.get("pos", [0, 0]))[:2]); YAW = RB["yaw"]
YAW_NOW = YAW

# --- the robot's own body is not an obstacle: cut it out of the edge map ---
# The edge map is made from pictures with the robot in them. Parked by the coffee jar (9 Dec), its
# outline joined the jar's into one object; fired from the robot, its own outline was cut away as
# "over the robot" and the jar went with it, and the robot drove into the jar. So every edge is cut
# where it passes through the robot's box at the pose the cameras saw it in when the pictures were
# taken, grown by 2 sd of the edges' own height spread (their position is that unsure), and up to
# the body's top plus the same. A chain the robot alone held together comes apart: what is left of
# it is regrouped by which pieces still touch (ends within the same reach).
def trim_robot(E, RB):
    if not RB or "yaw" not in RB:
        return E, 0
    O = np.array(RB.get("centre", RB.get("pos"))[:2], float); yaw = float(RB["yaw"])
    body = np.array(json.load(open(HQ + "/config.json"))["robot"]["body_mm"]) / 1000
    m = 2 * float(np.median([np.median(e["zsd"]) for e in E])) if E else 0.03
    c, s_ = np.cos(yaw), np.sin(yaw)
    def inside(X):
        d = X[:, :2] - O
        return (np.abs(d @ [c, s_]) <= body[0] / 2 + m) & (np.abs(d @ [-s_, c]) <= body[1] / 2 + m) & (X[:, 2] <= body[2] + m)
    out, cut = [], 0
    for e in E:
        P = dense(np.array(e["p"], float), 0.005); k = inside(P)
        if not k.any():
            out.append(e); continue
        cut += 1
        runs, cur = [], []
        for q, kin in zip(P, k):                  # the parts outside the box, in order
            if kin:
                if len(cur) >= 2: runs.append(np.array(cur))
                cur = []
            else:
                cur.append(q)
        if len(cur) >= 2: runs.append(np.array(cur))
        for R in runs:
            if np.linalg.norm(R[-1] - R[0]) >= 0.02:
                idx = np.unique(np.r_[np.linspace(0, len(R) - 1, min(len(R), 12)).round().astype(int)])
                out.append(dict(e, p=R[idx].round(4).tolist(), cut_by_robot=True))
    # regroup each chain the cut touched: pieces whose ends come within reach stay together
    reach = max(m, 0.02)
    by = {}
    for i, e in enumerate(out): by.setdefault(e["chain"], []).append(i)
    nxt = max([e["chain"] for e in out], default=0) + 1
    for cid, ids in by.items():
        if not any(out[i].get("cut_by_robot") for i in ids) or len(ids) < 2: continue
        par = {i: i for i in ids}
        def r_(i):
            while par[i] != i: i = par[i]
            return i
        ends = {i: np.array(out[i]["p"], float)[[0, -1]] for i in ids}
        for a in ids:
            for b in ids:
                if a < b and np.min(np.linalg.norm(ends[a][:, None] - ends[b][None], axis=2)) <= reach:
                    par[r_(a)] = r_(b)
        roots = sorted({r_(i) for i in ids})
        for j, rt in enumerate(roots[1:]):
            for i in ids:
                if r_(i) == rt: out[i] = dict(out[i], chain=nxt)
            nxt += 1
    return out, cut
E, N_CUT_ROBOT = trim_robot(E, RB)
P3 = [np.array(e["p"]) for e in E]

# --- objects: chains, nested outlines merged (as in blanket.py) ---
ch = np.array([e["chain"] for e in E])
uv1 = {c: CAMS[0].project(np.concatenate([dense(P3[i], STEP) for i in np.nonzero(ch == c)[0]]))[0] for c in sorted(set(ch))}
par = {c: c for c in uv1}
def root(c):
    while par[c] != c: c = par[c]
    return c
zr = {c: (min(P3[i][:, 2].min() for i in np.nonzero(ch == c)[0]), max(P3[i][:, 2].max() for i in np.nonzero(ch == c)[0])) for c in uv1}
for a in uv1:
    for b in uv1:
        if a == b or min(zr[a][1], zr[b][1]) < max(zr[a][0], zr[b][0]): continue
        try: inside = (Delaunay(uv1[b]).find_simplex(uv1[a]) >= 0).mean()
        except Exception: inside = 0
        if inside > 0.5: par[root(a)] = root(b)
OBJ = np.array([root(c) for c in ch])

# --- what touches each edge end: another edge passing within TOUCH px of it in cam1 at a compatible
# height (within 2 sd of the two heights combined, the rule used for joining throughout). Whether that
# touch HOLDS the end depends on the robot: only a segment lying across its line of sight does.
def dense_seg(P, step=0.003):
    out, sid = [P[:1]], [0]
    for k, (a_, b_) in enumerate(zip(P[:-1], P[1:])):
        n = max(1, int(np.ceil(np.linalg.norm(b_ - a_) / step)))
        out.append(a_ + (b_ - a_) * np.linspace(0, 1, n + 1)[1:, None]); sid += [k] * n
    return np.concatenate(out), np.array(sid)
DS = [dense_seg(P) for P in P3]
SD = [float(np.median(e["zsd"])) for e in E]
owner = np.concatenate([np.full(len(d[0]), i) for i, d in enumerate(DS)])
segof = np.concatenate([d[1] for d in DS]); zof = np.concatenate([d[0][:, 2] for d in DS])
tree = cKDTree(np.concatenate([CAMS[0].project(d[0])[0] for d in DS]))
TOUCHES = []
for i, P in enumerate(P3):
    ends = []
    for X in (P[0], P[-1]):
        u = CAMS[0].project(X[None])[0][0]
        hit = {(int(owner[k]), int(segof[k])) for k in tree.query_ball_point(u, TOUCH)
               if owner[k] != i and abs(zof[k] - X[2]) <= 2 * np.hypot(SD[i], SD[owner[k]])}
        ends.append(sorted(hit))
    TOUCHES.append(ends)


def in_robot(X, O, yaw):
    c, s = np.cos(yaw), np.sin(yaw); d = X[:, :2] - O
    lx, ly = d @ [c, s], d @ [-s, c]
    return (np.abs(lx) <= BODY[0] / 2 + 0.02) & (np.abs(ly) <= BODY[1] / 2 + 0.02) & (X[:, 2] <= BODY[2] + 0.02)


def classify(O3):
    """Per edge: a label per straightened segment: 'wrap', 'spike' or 'robot' (the robot's own edges)."""
    ALONG = []
    for P in P3:
        mid = (P[:-1] + P[1:]) / 2
        t = P[1:] - P[:-1]; t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
        d = mid - O3; d /= np.linalg.norm(d, axis=1, keepdims=True)
        ALONG.append(np.abs(np.sum(t * d, 1)) >= np.cos(np.radians(ANGLE)))
    lab = []
    for i, P in enumerate(P3):
        seg = ["wrap"] * (len(P) - 1)
        mid = (P[:-1] + P[1:]) / 2
        rob = in_robot(mid, O3[:2], YAW_NOW)
        along = ALONG[i]; stick = set()
        for end, order in ((0, range(len(seg))), (1, range(len(seg) - 1, -1, -1))):
            if any(not ALONG[j][k] for j, k in TOUCHES[i][end]): continue      # held by something across the line
            for k in order:
                if not along[k]: break
                seg[k] = "spike"
                # sticky only if the walk began at an end touching nothing at all: free from every
                # viewpoint. An end touching other edges (a box corner) is held from some other place.
                if not TOUCHES[i][end]: stick.add(k)
        if STICKY:
            # once a spike, always a spike: from some place the robot has been, this segment met the
            # blanket end-on and poked through, which shows there is no volume there; moving does not
            # bring that volume back
            for k in range(len(seg)):
                if k in stick: SPIKES_SEEN.add((i, k))
                elif (i, k) in SPIKES_SEEN: seg[k] = "spike"
        lab.append(["robot" if r else s for s, r in zip(seg, rob)])
    # a whole object with at least half its edge points inside the robot's box is the robot (its own
    # outline pokes a little past the box margin, and must not count as something beside it)
    for o in set(OBJ):
        ids = np.nonzero(OBJ == o)[0]
        Q = np.concatenate([dense(P3[i], STEP) for i in ids])
        if in_robot(Q, O3[:2], YAW_NOW).mean() >= 0.5:
            for i in ids: lab[i] = ["robot"] * len(lab[i])
    return lab


def hidden(P, C):
    d = P - C; return m3d.Manifold.hull_points(np.vstack([P, C + d / np.linalg.norm(d, axis=1, keepdims=True) * FAR]))


def one_side(P, C):
    """The closed form needs the object entirely on one side of some plane through the viewpoint."""
    u = (P - C) / np.linalg.norm(P - C, axis=1, keepdims=True); m = u.mean(0); m /= np.linalg.norm(m)
    return (u @ m).min() > 0.05


def by_direction(P, C):
    """(Indices into P.) A group of edges the robot stands among (one chain can run past it: box 2, the jar, the
    skirting line and the clutter behind the robot were one chain, 9 Dec) is cut into pieces by
    direction from the robot, each on one side of it, so each piece's blanket (the hull of its
    wrapping edges) stays in front of the robot instead of the whole group being dropped. Cuts go
    at the widest gaps in direction first, so a group is only cut where it is thinnest."""
    b = np.arctan2(P[:, 1] - C[1], P[:, 0] - C[0])
    o = np.argsort(b); b = b[o]
    gaps = np.diff(np.r_[b, b[0] + 2 * np.pi])
    s = (int(np.argmax(gaps)) + 1) % len(b)                  # start after the widest gap: no piece crosses it
    o = np.r_[o[s:], o[:s]]; b = np.unwrap(np.r_[b[s:], b[:s]])
    todo, out = [(0, len(o))], []
    while todo:
        i, j = todo.pop()
        if j - i < 4: continue
        if one_side(P[o[i:j]], C): out.append(o[i:j]); continue
        k = i + 1 + int(np.argmax(np.diff(b[i:j])))          # widest gap inside this piece
        todo += [(i, k), (k, j)]
    return out


above = m3d.Manifold.cube((40, 40, 20)).translate((-20, -20, 0))
mesh = lambda M: (lambda m: (np.asarray(m.vert_properties)[:, :3].round(4).tolist(), np.asarray(m.tri_verts).tolist()))(M.simplify(0.002).to_mesh())
CAM_H = {}                                            # camera hidden regions don't depend on the robot


def blankets(O2, yaw):
    global YAW_NOW
    YAW_NOW = yaw
    O3 = np.r_[O2, EYE_H]
    lab = classify(O3)
    lines, objs = [], []
    for o in sorted(set(OBJ)):
        pts, run = [], 0
        for i in np.nonzero(OBJ == o)[0]:
            P = P3[i]
            run += 1
            for k, s in enumerate(lab[i]):
                lines.append(dict(p=P[k:k + 2].round(4).tolist(), k=s, o=int(o)))
                if s == "wrap":
                    d = dense(P[k:k + 2], STEP); pts.append((d, np.full(len(d), run)))
                else:
                    run += 1                       # a spike or the robot breaks the run
        if not pts: continue
        P, ix = np.unique(np.concatenate([d for d, _ in pts]).round(4), axis=0, return_index=True)
        R = np.concatenate([r for _, r in pts])[ix]
        if len(P) < 4 or np.linalg.matrix_rank(P - P.mean(0), tol=1e-3) < 2: continue
        # points over the robot itself (within its half-diagonal, at any height) are not in front of it,
        # so they cannot shape a blanket fired from it (e.g. a stray 1 cm piece of box 2's group, 22 cm
        # up and 5 cm from the robot at one stop, made the group surround the robot and vanish)
        keep = np.linalg.norm(P[:, :2] - O3[:2], axis=1) > np.hypot(*BODY[:2]) / 2
        P, R = P[keep], R[keep]
        if len(P) < 4 or np.linalg.matrix_rank(P - P.mean(0), tol=1e-3) < 2: continue
        pieces = [np.arange(len(P))] if one_side(P, O3) else by_direction(P, O3)
        if len(pieces) > 1:
            print(f"  object {o}: runs past the robot at ({O3[0]:+.2f}, {O3[1]:+.2f}); cut into {len(pieces)} pieces by direction")
        for ix in pieces:
            Q = P[ix]
            if len(Q) < 4 or np.linalg.matrix_rank(Q - Q.mean(0), tol=1e-3) < 2: continue
            fire(o, Q, R[ix], O3, objs)
    return lines, objs


# Edge positions are unsure by about their own height spread (median sd); edges at floor height
# (within 2 sd of it) say where the floor is, not where something stands.
SD_E = float(np.median(SD)); FLOOR_H = 2 * SD_E
_JIT = np.array([[dx, dy, dz] for dx in (-SD_E, SD_E) for dy in (-SD_E, SD_E) for dz in (-SD_E, SD_E)])


def fat(Q):
    """Q's points, each grown to a small box of its position spread: a straight run still has a volume."""
    return (Q[:, None, :] + _JIT[None]).reshape(-1, 3)


def runs_of(P, R):
    return [P[R == r] for r in np.unique(R)]


def fire(o, P, R, O3, objs):
    """The blanket over one group of wrapping-edge points P (all on one side of the robot), R: which
    run of edge each point is on (a stretch of one chain between spikes).

    Before 9 Dec (18:40 run) the solid was the convex hull of the whole group and the cameras' hidden
    region the hull's shadows. A group is whatever touches: box 1, box 2 and the edges joining them
    were one group 1.0 x 0.5 m across, and its hull filled the floor between them, gaps the robot fits
    through included (41.5 L of the 50 L of solid; 76% of the room floor blocked). Now each run stands
    for itself: what is hidden from a camera is the union of each run's shadow, and solid is the union
    of the columns under each raised run (its points with their floor projections): a box's top
    outline still stands for the box, and nothing fills the space between two runs unless both
    cameras' views of it are blocked."""
    runs = runs_of(P, R)
    key = (int(o), P.tobytes(), R.tobytes())
    if key not in CAM_H:
        hid = []
        for C in (CAMS[0].centre, CAMS[1].centre):
            hid.append(m3d.Manifold.batch_boolean([hidden(fat(Q), C) for Q in runs], m3d.OpType.Add))
        CAM_H[key] = hid[0] ^ hid[1] ^ above
    HC = CAM_H[key]
    if TRAIL == "fog":
        # the stream behind the object is hidden from the robot's blanket, which is no
        # observation: only what the blanket wraps (the columns under the wrapping edges) is solid
        cols = []
        for Q in runs:
            Qr = Q[Q[:, 2] > FLOOR_H]
            if len(Qr):
                cols.append(m3d.Manifold.hull_points(fat(np.vstack([Qr, Qr * [1, 1, 0]]))))
        core = m3d.Manifold.batch_boolean(cols, m3d.OpType.Add) if cols else m3d.Manifold()
        solid = HC ^ core; fog = HC - solid
    else:
        solid = HC ^ hidden(P, O3); fog = HC - solid
    if HC.volume() < 1e-6: return
    (sv, sf), (fv, ff) = mesh(solid), mesh(fog)
    objs.append(dict(o=int(o), top=float(P[:, 2].max()), solid=round(solid.volume() * 1e3, 3), fog=round(fog.volume() * 1e3, 3),
                     sv=sv, sf=sf, fv=fv, ff=ff))


# robot positions: where it really is at this tick, then a drive round box 1 over open floor (stops
# picked in cam1's picture and dropped onto the floor), facing along the drive. Each stop's clearance
# to the nearest raised edge point (not the robot's own) is printed.
STOPS_PX = [(370, 350), (480, 280), (580, 270), (545, 405)]
def floor_pt(u, v):
    r = CAMS[0].ray(np.array([[u, v]], float))[0]; C = CAMS[0].centre
    return (C + (-C[2] / r[2]) * r)[:2]
raised = np.concatenate([dense(P, 0.02) for P in P3]); raised = raised[raised[:, 2] > 0.02]
raised = raised[~in_robot(raised, ROBOT, YAW)]
POS = [(ROBOT, YAW)]
for u, v in STOPS_PX:
    q = floor_pt(u, v); POS.append((q, float(np.arctan2(*(q - POS[-1][0])[::-1]))))
for q, _ in POS:
    print(f"stop ({q[0]:+.2f}, {q[1]:+.2f}) m: nearest raised edge point {100 * np.linalg.norm(raised[:, :2] - q, axis=1).min():.0f} cm away")
OUT = []
for q, yaw in POS:
    lines, objs = blankets(q, yaw)
    ns = sum(1 for l in lines if l["k"] == "spike")
    print(f"robot at ({q[0]:+.2f}, {q[1]:+.2f}) m: {len(objs)} objects, spike segments {ns}/{len(lines)}; "
          + "; ".join(f"obj {b['o']} solid {b['solid']:.2f} L fog {b['fog']:.2f} L" for b in sorted(objs, key=lambda b: -b['solid'])[:6]))
    OUT.append(dict(robot=[round(float(q[0]), 4), round(float(q[1]), 4), EYE_H], yaw=float(yaw), lines=lines, objs=objs))
json.dump(dict(positions=OUT, cams=J["cams"], body=BODY.tolist(), angle=ANGLE), open(D + "blanket_robot_300.json", "w"), separators=(",", ":"))

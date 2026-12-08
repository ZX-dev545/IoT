"""Edge rules scored on REAL frames, without labels. The robot is off and nothing moves, so a
true corner triangulates to the same 3D place every tick; a false match (two unrelated corners
that happen to share an epipolar line) lands somewhere new. For each rule, the map step
(DynamicObstacles.update, as HQ runs it) is run on the recorded frames and the accepted 3D
points are scored by how often they come back (within 2 cm) in the other ticks.
Usage: real_eval.py RUN FIRST LAST STEP"""
import sys, json, functools, time
import cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import cornerfilters as cf
from hq.geometry import Camera
from hq.dynamic_obstacles import DynamicObstacles

run, first, last, step = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rows = {}
for l in open(f"{run}/scene.jsonl"):
    d = json.loads(l)
    rows[d.get("i", len(rows))] = d
ORIG = cf.edges_at_many


def line_rule(segs, P, off_px=1.5, frac=0.15, min_gap=4.0, max_gap=15.0, **_):
    """A segment counts at P if P lies on its line (within off_px) at or past one of its
    ends, no further than max(min_gap, frac x its length) (capped): the edge, carried on
    along its own direction, reaches the corner. Returns far endpoints, like edges_at_many."""
    P = np.asarray(P, float).reshape(-1, 2)
    if len(segs) == 0 or len(P) == 0:
        return [np.zeros((0, 2)) for _ in range(len(P))]
    a, b = segs[:, 0], segs[:, 1]
    L = np.linalg.norm(b - a, axis=1); u = (b - a) / L[:, None]; nrm = np.c_[-u[:, 1], u[:, 0]]
    G = np.minimum(np.maximum(min_gap, frac * L), max_gap)
    out = []
    for blk in range(0, len(P), 256):
        Q = P[blk:blk + 256, None, :]
        t = ((Q - a[None]) * u[None]).sum(-1)
        off = np.abs(((Q - a[None]) * nrm[None]).sum(-1))
        near_a = (t <= 2.0) & (t >= -G[None])                 # at or before end a
        near_b = (t >= L[None] - 2.0) & (t <= L[None] + G[None])
        ok = (off < off_px) & (near_a | near_b)
        for r in range(len(Q)):
            m = ok[r]
            out.append(np.where(near_a[r, m][:, None], b[m], a[m]))
    return out


RULES = {"end within 4 px (now), poses FROZEN": functools.partial(ORIG, near=4.0)}


def cam_of(c):
    return Camera(c["name"], np.array(c["K"]), np.zeros(5), (800, 600), np.array(c["R"]), np.array(c["t"]))


ticks = [k for k in range(first, last + 1, step) if k in rows and len(rows[k].get("cameras") or []) == 2]
res = {}
import itertools
C = [np.array(rows[k]["cameras"][1]["R"]) @ np.array(rows[k]["cameras"][0]["R"]).T for k in ticks]
ang = [np.degrees(np.arccos(np.clip((np.trace(C[0].T @ c) - 1) / 2, -1, 1))) for c in C]
print("relative rotation cam1->cam2, change from the first tick (deg): median %.2f, max %.2f" % (np.median(ang), max(ang)))
for name, rule in RULES.items():
    cf.edges_at_many = rule
    X_all, counts, t0 = [], [], time.perf_counter()
    for k in ticks:
        d = rows[k]
        c1, c2 = (cam_of(c) for c in rows[ticks[0]]["cameras"])     # the same poses every tick
        sp = d["space"]
        lo = np.r_[sp["lo"][:2], 0.0]; hi = np.r_[np.array(sp["lo"][:2]) + sp["cell"] * np.array([sp["nx"], sp["ny"]]), 0.6]
        g1, g2 = (cv2.cvtColor(cv2.imread(f"{run}/{n}/raw_{k:06d}.jpg"), cv2.COLOR_BGR2GRAY) for n in ("cam1", "cam2"))
        sg = d["livecal"]["sigma"]
        mid = np.r_[(lo[:2] + hi[:2]) / 2, 0.0]
        pose_px = [c.K[0, 0] * (np.radians(sg[c.name]["angle_deg"]) + sg[c.name]["pos_cm"] / 100 /
                                max(np.linalg.norm(c.centre - mid), 0.3)) for c in (c1, c2)]
        dyn = DynamicObstacles(lo, hi)
        X = dyn.update(c1, c2, g1, g2, float(k), version=0, lo=lo, hi=hi, pose_px=pose_px,
                       segs=(cf.segments(g1), cf.segments(g2)))
        X_all.append(np.hstack([np.asarray(dyn.last["matched"][0]).reshape(-1, 2), np.asarray(dyn.last["matched"][1]).reshape(-1, 2)]))
        counts.append(dyn.filter_counts)
    # repeat score: for each accepted match, the share of OTHER ticks with the same pixel pair
    # (both views within 2 px). The cameras and the scene are still, so a true match recurs.
    rep = []
    for a, Xa in enumerate(X_all):
        for x in Xa:
            hits = sum(1 for b, Xb in enumerate(X_all) if b != a and len(Xb) and np.min(np.maximum(np.linalg.norm(Xb[:, :2] - x[:2], axis=1), np.linalg.norm(Xb[:, 2:] - x[2:], axis=1))) < 2.0)
            rep.append(hits / max(len(X_all) - 1, 1))
    rep = np.array(rep)
    res[name] = dict(X=X_all)
    cnt = np.array(counts, float).mean(0).round(0).astype(int).tolist()
    print(f"\n{name}  ({len(ticks)} ticks, {1000 * (time.perf_counter() - t0) / len(ticks):.0f} ms/tick)")
    print(f"  survivors per tick: candidates, floor, edges, ncc, mutual = {cnt}")
    if len(rep):
        print(f"  accepted points: {len(rep) / len(ticks):.1f} per tick; come back in >=30% of other ticks: "
              f"{np.mean(rep >= 0.3) * 100:.0f}%  (>=50%: {np.mean(rep >= 0.5) * 100:.0f}%, never: {np.mean(rep == 0) * 100:.0f}%)")
        print(f"  repeatable points per tick (>=30%): {np.sum(rep >= 0.3) / len(ticks):.1f}")
np.save(f"{sys.argv[1]}/../edge_checks_20261208/real_eval_frozen.npy",
        {k: [x for x in v["X"]] for k, v in res.items()}, allow_pickle=True)

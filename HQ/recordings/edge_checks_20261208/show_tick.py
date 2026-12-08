"""One tick of the map step on real frames, drawn: edges (thin yellow), corners (red: no edge
ends within 4 px, so the edge filter can't pass it; cyan: an edge ends there), and the
matches accepted onto the map (green, numbered the same in both views). Usage: RUN TICK OUT"""
import sys, json, cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import cornerfilters as cf
from hq.geometry import Camera
from hq.dynamic_obstacles import DynamicObstacles
run, k, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
d = [json.loads(l) for i, l in enumerate(open(f"{run}/scene.jsonl")) if i == k][0]
cams = [Camera(c["name"], np.array(c["K"]), np.zeros(5), (800, 600), np.array(c["R"]), np.array(c["t"])) for c in d["cameras"]]
sp = d["space"]; lo = np.r_[sp["lo"][:2], 0.0]; hi = np.r_[np.array(sp["lo"][:2]) + sp["cell"] * np.array([sp["nx"], sp["ny"]]), 0.6]
imgs = [cv2.imread(f"{run}/{c.name}/raw_{k:06d}.jpg") for c in cams]
gs = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs]
sg = d["livecal"]["sigma"]; mid = np.r_[(lo[:2] + hi[:2]) / 2, 0.0]
pose_px = [c.K[0, 0] * (np.radians(sg[c.name]["angle_deg"]) + sg[c.name]["pos_cm"] / 100 / max(np.linalg.norm(c.centre - mid), 0.3)) for c in cams]
segs = [cf.segments(g) for g in gs]
dyn = DynamicObstacles(lo, hi)
X = dyn.update(cams[0], cams[1], gs[0], gs[1], float(k), version=k, lo=lo, hi=hi, pose_px=pose_px, segs=tuple(segs))
L = dyn.last
print("survivors: candidates, floor, edges, ncc, mutual =", dyn.filter_counts)
views = []
for v_, (im, s, P, M, search) in enumerate(zip(imgs, segs, L["corners"], L["matched"], L["masks"])):
    v = (im * 0.55).astype(np.uint8)
    v[search == 0] = (v[search == 0] * 0.5).astype(np.uint8)          # outside the "not floor" search area: darker
    for a, b in s.astype(int):
        cv2.line(v, tuple(a), tuple(b), (0, 220, 255), 1, cv2.LINE_AA)
    near = [len(e) > 0 for e in cf.edges_at_many(s, P)]
    for p, ok in zip(np.asarray(P).astype(int), near):
        cv2.circle(v, tuple(p), 2, (255, 255, 0) if ok else (0, 0, 255), -1)
    for n, p in enumerate(np.asarray(M).astype(int)):
        cv2.circle(v, tuple(p), 9, (0, 255, 0), 2)
        cv2.putText(v, str(n + 1), (p[0] + 10, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    nn = int(np.sum(near))
    cv2.putText(v, f"{cams[v_].name}: {len(P)} corners, {nn} with an edge ending <=4 px (cyan), {len(P)-nn} without (red)",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    cv2.putText(v, f"{len(s)} edges (yellow); {len(M)} matches kept (green); dark = outside the not-floor search area",
                (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    views.append(v)
cv2.imwrite(out, np.hstack(views))

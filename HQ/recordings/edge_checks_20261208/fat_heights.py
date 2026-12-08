"""Fat edges and edge heights on real frames (robot-off recording). Mean of 8 frames per camera,
sensitive LSD (junctions.segments), parallel bands clustered (fatedges.bands), edges matched
and triangulated (fatedges.heights) with the poses HQ had at the last tick.
Picture: both cameras side by side; thick translucent = band; colour = height
(blue ~ floor, then green 3-8 cm, yellow 8-20, red > 20); grey = no partner; magenta = ambiguous.
Usage: fat_heights.py RUN TICK OUT"""
import sys, json
import cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import junctions as JN, fatedges as FE
from hq.geometry import Camera
run, k, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
rows = [json.loads(l) for l in open(f"{run}/scene.jsonl")]
ref = [r for r in rows if len(r.get("cameras") or []) == 2][-1]
cam_of = lambda c: Camera(c["name"], np.array(c["K"]), np.zeros(5), (800, 600), np.array(c["R"]), np.array(c["t"]))
c1, c2 = (cam_of(c) for c in ref["cameras"])
sp = ref["space"]
lo = np.r_[sp["lo"][:2], 0.0]; hi = np.r_[np.array(sp["lo"][:2]) + sp["cell"] * np.array([sp["nx"], sp["ny"]]), 0.6]
print("tick", ref["i"], "sigma", ref["livecal"]["sigma"], "region", lo[:2].round(2), hi[:2].round(2))


def mean8(cam):
    fs = [cv2.imread(f"{run}/{cam}/raw_{i:06d}.jpg").astype(np.float32) for i in range(k, k + 8)]
    return np.clip(np.mean(fs, 0) + 0.5, 0, 255).astype(np.uint8)


B = [mean8("cam1"), mean8("cam2")]
G = [cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) for b in B]
S = [JN.segments(g)[0] for g in G]
FB = [FE.bands(s) for s in S]
for cam, s, (E, W, M) in zip(("cam1", "cam2"), S, FB):
    nb = sum(1 for m in M if len(m) > 1)
    print(f"{cam}: {len(s)} segments -> {len(E)} edges, {nb} bands of {sum(len(m) for m in M if len(m) > 1)} segments; "
          f"median band width {np.median(W[W > 0]) if (W > 0).any() else 0:.1f} px; edges >= 25 px: {np.sum(np.linalg.norm(S[0][:,1]-S[0][:,0],axis=1)>=25) if cam=='cam1' else np.sum(np.linalg.norm(s[:,1]-s[:,0],axis=1)>=25)} thin -> {np.sum(np.linalg.norm(E[:,1]-E[:,0],axis=1)>=25)} with bands")
res, amb = FE.heights(c1, c2, FB[0][0], FB[1][0], lo, hi, g1=G[0], g2=G[1])
z = np.array([r["z"].mean() for r in res]) if res else np.zeros(0)
print(f"matched {len(res)}, ambiguous {len(amb)}; heights: floor (<3 cm) {np.sum(np.abs(z) < .03)}, 3-8 cm {np.sum((z >= .03) & (z < .08))}, "
      f"8-20 cm {np.sum((z >= .08) & (z < .2))}, >20 cm {np.sum(z >= .2)}, below floor (< -3 cm) {np.sum(z < -.03)}")


def col(zz):
    if zz < -0.03: return (255, 0, 255)
    if zz < 0.03: return (255, 140, 40)
    if zz < 0.08: return (60, 220, 60)
    if zz < 0.20: return (0, 220, 255)
    return (40, 40, 255)


S_ = 1.5
views = []
for v, (E, W, M) in enumerate(FB):
    im = cv2.resize((B[v] * 0.5).astype(np.uint8), None, fx=S_, fy=S_)
    P = lambda p: tuple(int(round(x * S_)) for x in p)
    ov = im.copy()
    for e, w in zip(E, W):
        if w > 0:
            cv2.line(ov, P(e[0]), P(e[1]), (255, 255, 0), max(2, int(round(w * S_))), cv2.LINE_AA)
    im = cv2.addWeighted(ov, 0.35, im, 0.65, 0)
    for e in E:
        cv2.line(im, P(e[0]), P(e[1]), (110, 110, 110), 1, cv2.LINE_AA)
    key = "i" if v == 0 else "j"
    for r in res:
        e = E[r[key]]
        cv2.line(im, P(e[0]), P(e[1]), col(r["z"].mean()), 2, cv2.LINE_AA)
        if np.linalg.norm(e[1] - e[0]) > 45:
            m = (e[0] + e[1]) / 2
            cv2.putText(im, f"{100 * r['z'].mean():.0f}", P(m + [3, -3]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if v == 0:
        for i in amb:
            e = E[i]; cv2.line(im, P(e[0]), P(e[1]), (255, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(im, f"cam{v + 1}: height in cm; blue floor, green 3-8, yellow 8-20, red >20, magenta below floor/ambiguous",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    views.append(im)
cv2.imwrite(out, np.hstack([views[0], np.full((views[0].shape[0], 6, 3), 255, np.uint8), views[1]]), [cv2.IMWRITE_JPEG_QUALITY, 85])

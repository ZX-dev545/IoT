"""Are edge heights stable? Same poses, 8 windows of 8 frames (nothing moves). An edge's height
is stable if, in the other windows, the same edge (both ends within 3 px in camera 1) is
matched again at a height within 3 cm."""
import sys, json
import cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import junctions as JN, fatedges as FE
from hq.geometry import Camera
run = "recordings/20261208_170105"
rows = [json.loads(l) for l in open(f"{run}/scene.jsonl")]
ref = [r for r in rows if len(r.get("cameras") or []) == 2][-1]
cam_of = lambda c: Camera(c["name"], np.array(c["K"]), np.zeros(5), (800, 600), np.array(c["R"]), np.array(c["t"]))
c1, c2 = (cam_of(c) for c in ref["cameras"])
sp = ref["space"]
lo = np.r_[sp["lo"][:2], 0.0]; hi = np.r_[np.array(sp["lo"][:2]) + sp["cell"] * np.array([sp["nx"], sp["ny"]]), 0.6]
def mean8(cam, k):
    fs = [cv2.cvtColor(cv2.imread(f"{run}/{cam}/raw_{i:06d}.jpg"), cv2.COLOR_BGR2GRAY).astype(np.float32) for i in range(k, k + 8)]
    return np.clip(np.mean(fs, 0) + 0.5, 0, 255).astype(np.uint8)
for use_bands in (False, True):
    W = []
    for k in range(150, 571, 60):
        g = [mean8("cam1", k), mean8("cam2", k)]
        S = [JN.segments(x)[0] for x in g]
        E = [FE.bands(s)[0] for s in S] if use_bands else S
        res, amb = FE.heights(c1, c2, E[0], E[1], lo, hi, g1=g[0], g2=g[1])
        W.append([(E[0][r["i"]], r["z"].mean()) for r in res])
    st, n = 0, 0
    for a, Wa in enumerate(W):
        for e, z in Wa:
            hits = sum(1 for b, Wb in enumerate(W) if b != a and any(
                min(np.linalg.norm(e - e2, axis=1).max(), np.linalg.norm(e - e2[::-1], axis=1).max()) < 3 and abs(z - z2) < 0.03 for e2, z2 in Wb))
            n += 1; st += hits / (len(W) - 1) >= 0.5
    print(f"{'fat edges' if use_bands else 'thin edges'}: matched {n / len(W):.1f} per window; same height (3 cm) in >= half the other windows: {100 * st / max(n, 1):.0f}% -> {st / len(W):.1f} per window")

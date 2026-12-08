"""How far apart may two collinear pieces be and still be joined as one edge? Real frames,
robot-off recording: free ends per tick, junctions (found + inferred) and how many recur."""
import sys
import cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import junctions as JN
run = sys.argv[1]; ticks = list(range(100, 581, 40)); TOL = 2.0
for cam in ("cam1", "cam2"):
    print(cam)
    gs = [cv2.cvtColor(cv2.imread(f"{run}/{cam}/raw_{k:06d}.jpg"), cv2.COLOR_BGR2GRAY) for k in ticks]
    for gap in (20, 40):
        P, F, N, S, Q = [], [], [], [], []
        for g in gs:
            segs, cut = JN.segments(g, join_gap=gap)
            J = JN.extend(segs, cut, JN.find(segs, cut, g), g)
            P.append(np.array([j["p"] for j in J]).reshape(-1, 2)); F.append(len(JN.free_ends(segs, cut, J))); N.append((~cut).sum()); S.append(len(segs))
        rep = [sum(1 for b, Pb in enumerate(P) if b != a and len(Pb) and np.min(np.linalg.norm(Pb - x, axis=1)) < TOL) / (len(P) - 1) for a, Pa in enumerate(P) for x in Pa]
        rep = np.array(rep)
        print(f"  join gap {gap:3d} px: segments {np.mean(S):5.0f}, free ends {np.mean(F):5.0f} ({100 * sum(F) / sum(N):3.0f}%), "
              f"junctions {len(rep) / len(P):5.1f}, recurring >=30%: {100 * np.mean(rep >= .3):3.0f}% -> {np.sum(rep >= .3) / len(P):5.1f}/tick")

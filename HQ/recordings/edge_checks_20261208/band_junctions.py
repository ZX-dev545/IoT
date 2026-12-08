"""Do fat edges end at junctions more often? Mean of 8 frames, sensitive LSD; junctions found
and carried on, with thin segments vs with bands in place of their members."""
import sys
import cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import junctions as JN, fatedges as FE
run = "recordings/20261208_170105"
def mean8(cam, k):
    fs = [cv2.cvtColor(cv2.imread(f"{run}/{cam}/raw_{i:06d}.jpg"), cv2.COLOR_BGR2GRAY).astype(np.float32) for i in range(k, k + 8)]
    return np.clip(np.mean(fs, 0) + 0.5, 0, 255).astype(np.uint8)
for cam in ("cam1", "cam2"):
    out = {}
    gs = [mean8(cam, k) for k in range(150, 571, 60)]
    for mode in ("thin", "bands"):
        P, F, N = [], [], []
        for g in gs:
            segs, cut = JN.segments(g)
            if mode == "bands":
                E, W, M = FE.bands(segs)
                cut = np.array([[cut[m, 0].any() if len(m) == 1 else False, cut[m, 1].any() if len(m) == 1 else False] for m in M]).reshape(-1, 2)
                # a band's end is cut if it comes near the picture's edge
                h, w = g.shape
                for q in range(len(E)):
                    for e in (0, 1):
                        x, y = E[q, e]
                        cut[q, e] |= x < JN.BORDER_PX or y < JN.BORDER_PX or x > w - JN.BORDER_PX or y > h - JN.BORDER_PX
                segs = E
            J = JN.extend(segs, cut, JN.find(segs, cut, g), g)
            P.append(np.array([j["p"] for j in J]).reshape(-1, 2)); F.append(len(JN.free_ends(segs, cut, J))); N.append((~cut).sum())
        rep = np.array([sum(1 for b, Pb in enumerate(P) if b != a and len(Pb) and np.min(np.linalg.norm(Pb - x, axis=1)) < 2.0) / (len(P) - 1) for a, Pa in enumerate(P) for x in Pa])
        print(f"{cam} {mode:5s}: ends meeting nothing {100 * sum(F) / sum(N):3.0f}% ({np.mean(F):.0f}/frame); junctions {len(rep) / len(P):.0f}/frame, recurring {100 * np.mean(rep >= .3):.0f}% -> {np.sum(rep >= .3) / len(P):.0f}/frame")

import sys
import cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import junctions as JN
run = sys.argv[1]; ticks = list(range(100, 581, 60))
for cam in ("cam1", "cam2"):
    kinds = {"continuation": 0, "band": 0, "alone": 0}; Ls = {k: [] for k in kinds}; offs = []; angs = []
    for k in ticks:
        g = cv2.cvtColor(cv2.imread(f"{run}/{cam}/raw_{k:06d}.jpg"), cv2.COLOR_BGR2GRAY)
        segs, cut = JN.segments(g)
        J = JN.extend(segs, cut, JN.find(segs, cut, g), g)
        a, b = segs[:, 0], segs[:, 1]; L = np.linalg.norm(b - a, axis=1); u = (b - a) / L[:, None]; nrm = np.c_[-u[:, 1], u[:, 0]]
        for i, e in JN.free_ends(segs, cut, J):
            P = segs[i, e]; fwd = u[i] if e else -u[i]
            par = np.abs(u @ u[i]) > np.cos(np.radians(6)); par[i] = False
            # offset of the other segment's midpoint from i's line; along-position of its nearer end
            m = (a + b) / 2
            off = np.abs((m - a[i]) @ nrm[i])
            ta = (a - P) @ fwd; tb = (b - P) @ fwd
            near_t = np.minimum(ta, tb); far_t = np.maximum(ta, tb)
            cont = par & (off < 3) & (near_t > -3) & (near_t < 80)
            band = par & (off >= 3) & (off < 15) & (far_t > -L[i]) & (near_t < 20)
            kind = "continuation" if cont.any() else ("band" if band.any() else "alone")
            kinds[kind] += 1; Ls[kind].append(L[i])
            if cont.any():
                jj = np.nonzero(cont)[0][np.argmin(near_t[cont])]
                offs.append(off[jj]); angs.append(np.degrees(np.arccos(min(1, abs(u[jj] @ u[i])))))
    n = sum(kinds.values())
    print(cam, {k: f"{100 * v / n:.0f}% (median length {np.median(Ls[k]):.0f} px)" for k, v in kinds.items()})
    print("   continuation: offset median %.1f px, angle median %.1f deg, 90%% under %.1f px / %.1f deg" % (np.median(offs), np.median(angs), np.percentile(offs, 90), np.percentile(angs, 90)))

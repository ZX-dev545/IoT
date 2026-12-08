"""How far short of the corners do the detected edges stop? For every detected corner (the
same detector and settings as the map), the nearest segment END, and the nearest segment whose
LINE passes within 1.5 px of the corner beyond its end (how far beyond). Usage: corner_gap.py RUN TICK"""
import sys, cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq.sparse3d import detect_corners
from hq import cornerfilters as cf

run, tick = sys.argv[1], int(sys.argv[2])
for cam in ("cam1", "cam2"):
    g = cv2.cvtColor(cv2.imread(f"{run}/{cam}/raw_{tick:06d}.jpg"), cv2.COLOR_BGR2GRAY)
    P = np.asarray(detect_corners(g, np.full(g.shape, 255, np.uint8), 2000, 0.005, 4), float).reshape(-1, 2)
    S = cf.segments(g)
    a, b = S[:, 0], S[:, 1]
    L = np.linalg.norm(b - a, axis=1); u = (b - a) / L[:, None]; nrm = np.c_[-u[:, 1], u[:, 0]]
    dend = np.minimum(np.linalg.norm(P[:, None] - a[None], axis=2), np.linalg.norm(P[:, None] - b[None], axis=2)).min(1)
    t = ((P[:, None] - a[None]) * u[None]).sum(-1)                  # along each line
    off = np.abs(((P[:, None] - a[None]) * nrm[None]).sum(-1))     # across it
    beyond = np.maximum(-t, t - L[None])                             # how far past an end (<=0: alongside)
    online = (off < 1.5) & (beyond > -2)                             # on the line, at/after an end
    gap = np.where(online, np.maximum(beyond, 0), np.inf).min(1)
    frac_ok = lambda x: f"{(dend < x).mean()*100:4.0f}%"
    print(f"{cam}: {len(P)} corners, {len(S)} segments")
    print(f"  corners with a segment END within  4 px: {frac_ok(4)}   8 px: {frac_ok(8)}   12 px: {frac_ok(12)}")
    has = np.isfinite(gap)
    print(f"  corners on some segment's LINE (within 1.5 px, past its end): {has.mean()*100:.0f}%;"
          f" of those, the end stops short by: median {np.median(gap[has]):.1f} px,"
          f" <4 px {np.mean(gap[has] < 4)*100:.0f}%, 4-12 px {np.mean((gap[has] >= 4) & (gap[has] < 12))*100:.0f}%,"
          f" 12-30 px {np.mean((gap[has] >= 12) & (gap[has] < 30))*100:.0f}%")

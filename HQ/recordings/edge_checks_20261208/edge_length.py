"""How long are the detected edges? Raw LSD vs the placement's detector (CLAHE, x2, join) vs a
looser join. Draws each segment coloured by length. Usage: edge_length.py OUTDIR"""
import sys, json
import cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq.__main__ import load_config
from hq.calibrate import load_cameras
from hq import cornerfilters as cf, junctions as JN

out = sys.argv[1]
cfg = load_config(HQ + "/config.json")
cams = load_cameras(cfg, need_pose=False)
BINS = [12, 25, 50, 100, 200, 10000]
COL = [(80, 80, 80), (0, 160, 255), (0, 255, 255), (0, 255, 0), (255, 0, 255)]

def hist(s):
    L = np.linalg.norm(s[:, 1] - s[:, 0], axis=1) if len(s) else np.zeros(0)
    return [int(((L >= a) & (L < b)).sum()) for a, b in zip(BINS[:-1], BINS[1:])], L

def draw(g, s, title):
    v = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) // 2
    h, L = hist(s)
    for (a, b), l in zip(s.astype(int), L):
        k = np.searchsorted(BINS, l, side="right") - 1
        cv2.line(v, tuple(a), tuple(b), COL[min(k, 4)], 1 + (l >= 100), cv2.LINE_AA)
    cv2.putText(v, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(v, f"<25:{h[0]}  25-50:{h[1]}  50-100:{h[2]}  100-200:{h[3]}  200+:{h[4]}",
                (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return v, h

rows, rep = [], {}
for c in cams:
    img = cv2.imread(f"{out}/live_{c.name}.jpg")
    g = cv2.cvtColor(c.undistort(img), cv2.COLOR_BGR2GRAY)
    variants = {
        "raw LSD (edge filter, verticals)": cf.segments(g),
        "placement: CLAHE x2 + join": JN.detect(g),
        "looser join (2 deg, 3 px, 40 px gap)": JN._join(JN.detect(g, join=False), ang_deg=2.0, off_px=3.0, gap_px=40.0),
    }
    row = []
    for name, s in variants.items():
        v, h = draw(g, s, f"{c.name}: {name}")
        rep[f"{c.name} | {name}"] = h
        row.append(v)
    rows.append(np.hstack(row))
cv2.imwrite(f"{out}/edge_length_live.jpg", np.vstack(rows))
print("length bins px: <25, 25-50, 50-100, 100-200, 200+")
for k, v in rep.items():
    print(f"{k:55s} {v}")

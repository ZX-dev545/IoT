"""Picture of one tick, both cameras side by side: segments (grey), junctions found where
edges meet (green), junctions inferred by carrying a free end on to a crossing (yellow,
with the carried part drawn), and ends still meeting nothing (red). Doubled in size."""
import sys
import cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import junctions as JN
run, k, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
crop = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else None
S = 2
views = []
for cam in ("cam1", "cam2"):
    bgr = cv2.imread(f"{run}/{cam}/raw_{k:06d}.jpg"); g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    segs, cut = JN.segments(g)
    J0 = JN.find(segs, cut, g); J = JN.extend(segs, cut, J0, g)
    im = cv2.resize((bgr * 0.55).astype(np.uint8), None, fx=S, fy=S)
    P = lambda p: tuple(int(round(v * S)) for v in p)
    for s in segs:
        cv2.line(im, P(s[0]), P(s[1]), (200, 200, 200), 1, cv2.LINE_AA)
    for j in J:
        if j.get("gap", 0) > 0:
            for s_, e in j["lines"]:
                if e >= 0:
                    cv2.line(im, P(segs[s_, e]), P(j["p"]), (0, 220, 255), 1, cv2.LINE_AA)
    for j in J:
        c = (0, 220, 255) if j.get("gap", 0) > 0 else (60, 230, 60)
        cv2.circle(im, P(j["p"]), 4, c, 1 if j.get("gap", 0) > 0 else -1, cv2.LINE_AA)
    for i, e in JN.free_ends(segs, cut, J):
        cv2.circle(im, P(segs[i, e]), 3, (40, 40, 255), -1, cv2.LINE_AA)
    cv2.putText(im, f"{cam}: {sum(1 for j in J if not j.get('gap'))} found, {sum(1 for j in J if j.get('gap'))} inferred, "
                f"{len(JN.free_ends(segs, cut, J))} ends meet nothing", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if crop:
        x0, y0, x1, y1 = [v * S for v in crop]
        im = im[y0:y1, x0:x1]
    views.append(im)
cv2.imwrite(out, np.hstack([views[0], np.full((views[0].shape[0], 8, 3), 255, np.uint8), views[1]]), [cv2.IMWRITE_JPEG_QUALITY, 88])

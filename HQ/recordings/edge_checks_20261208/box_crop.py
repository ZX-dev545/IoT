"""The long box and its shadow, both cameras, mean of 8 frames, enlarged 3x: edges found by
each detector setting. Rows: settings; columns: cam1 | cam2."""
import sys
import cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import junctions as JN, cornerfilters as cf
run, k, out = "recordings/20261208_170105", 300, sys.argv[1]
CROP = {"cam1": (380, 280, 600, 420), "cam2": (430, 300, 640, 440)}
B = {c: np.clip(np.mean([cv2.imread(f"{run}/{c}/raw_{i:06d}.jpg").astype(np.float32) for i in range(k, k + 8)], 0) + .5, 0, 255).astype(np.uint8) for c in CROP}


def lsd(g, up, quant, density, scale=0.8, sigma=0.6, min_len=12):
    h = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    if up != 1:
        h = cv2.resize(h, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC if up > 1 else cv2.INTER_AREA)
    d = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, scale, sigma, quant, 22.5, 0.0, density, 1024)
    s = d.detect(h)[0]
    s = np.zeros((0, 2, 2)) if s is None else s.reshape(-1, 2, 2).astype(float) / up
    return s[np.linalg.norm(s[:, 1] - s[:, 0], axis=1) >= min_len]


SET = [("sensitive now: x2, quant 1.0, density 0.5", lambda g: lsd(g, 2, 1.0, 0.5)),
       ("more: x2, quant 0.5, density 0.3", lambda g: lsd(g, 2, 0.5, 0.3)),
       ("coarse (soft edges): x0.5, quant 1.0, density 0.5", lambda g: lsd(g, 0.5, 1.0, 0.5, scale=1.0, min_len=10)),
       ("both scales together", lambda g: np.concatenate([lsd(g, 2, 1.0, 0.5), lsd(g, 0.5, 1.0, 0.5, scale=1.0, min_len=10)]))]
S_ = 3
rows = []
for name, f in SET:
    tiles = []
    for c, (x0, y0, x1, y1) in CROP.items():
        g = cv2.cvtColor(B[c], cv2.COLOR_BGR2GRAY)
        s = f(g)
        im = cv2.resize(B[c][y0:y1, x0:x1], None, fx=S_, fy=S_, interpolation=cv2.INTER_CUBIC)
        for a, b in s:
            pa = tuple(np.round((a - [x0, y0]) * S_).astype(int)); pb = tuple(np.round((b - [x0, y0]) * S_).astype(int))
            cv2.line(im, pa, pb, (60, 230, 255), 1, cv2.LINE_AA)
        cv2.putText(im, f"{c}: {name}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        tiles.append(im)
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    rows.append(np.hstack([tiles[0], np.full((h, 6, 3), 255, np.uint8), tiles[1]]))
w = max(r.shape[1] for r in rows)
cv2.imwrite(out, np.vstack([np.hstack([r, np.zeros((r.shape[0], w - r.shape[1], 3), np.uint8)]) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 85])

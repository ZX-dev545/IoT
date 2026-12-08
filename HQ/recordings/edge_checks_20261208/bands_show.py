"""Fat edges overlay, both cameras side by side (mean of 8 frames, sensitive LSD). Each band:
a translucent strip as wide as the band, its member edges in the band's colour. Edges left
alone: thin grey."""
import sys
import cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import junctions as JN, fatedges as FE
run, k, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
S_ = 1.5
rng = np.random.default_rng(3)
views = []
for cam in ("cam1", "cam2"):
    bgr = np.clip(np.mean([cv2.imread(f"{run}/{cam}/raw_{i:06d}.jpg").astype(np.float32) for i in range(k, k + 8)], 0) + .5, 0, 255).astype(np.uint8)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    segs = JN.segments(g)[0]
    E, W, M = FE.bands(segs)
    im = cv2.resize((bgr * 0.5).astype(np.uint8), None, fx=S_, fy=S_)
    P = lambda p: tuple(int(round(x * S_)) for x in p)
    ov = im.copy()
    cols = []
    for e, w, m in zip(E, W, M):
        c = tuple(int(x) for x in rng.integers(80, 256, 3)) if len(m) > 1 else None
        cols.append(c)
        if c:
            cv2.line(ov, P(e[0]), P(e[1]), c, max(3, int(round((w + 4) * S_))), cv2.LINE_AA)
    im = cv2.addWeighted(ov, 0.35, im, 0.65, 0)
    for e, m, c in zip(E, M, cols):
        if c is None:
            s = segs[m[0]]; cv2.line(im, P(s[0]), P(s[1]), (120, 120, 120), 1, cv2.LINE_AA)
    for e, m, c in zip(E, M, cols):
        if c:
            for i in m:
                cv2.line(im, P(segs[i, 0]), P(segs[i, 1]), c, 1, cv2.LINE_AA)
    nb = sum(1 for m in M if len(m) > 1)
    cv2.putText(im, f"{cam}: {len(segs)} edges; {nb} fat edges made of {sum(len(m) for m in M if len(m) > 1)}; {len(E) - nb} left alone (grey)",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    views.append(im)
cv2.imwrite(out, np.hstack([views[0], np.full((views[0].shape[0], 6, 3), 255, np.uint8), views[1]]), [cv2.IMWRITE_JPEG_QUALITY, 88])

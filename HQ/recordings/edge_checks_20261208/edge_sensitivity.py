"""How sensitive is edge detection, and at what cost? Real frames, robot-off recording, nothing
moving. Each variant's segments are drawn as 1 px lines; an edge pixel is real if an edge is
drawn within 1 px of it in >=30% of the other samples (a real edge is there every time, noise
isn't). Reports real and one-off edge length (px) per sample, and time.
Samples: single frames (live map), or the mean of 8 consecutive frames (cameras still)."""
import sys, time
import cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import junctions as JN
run = sys.argv[1]
starts = list(range(150, 571, 35))


def load(cam, k, n):
    fs = [cv2.cvtColor(cv2.imread(f"{run}/{cam}/raw_{i:06d}.jpg"), cv2.COLOR_BGR2GRAY).astype(np.float32) for i in range(k, k + n)]
    return np.clip(np.mean(fs, 0) + 0.5, 0, 255).astype(np.uint8)


def lsd(g, up=1, clahe=False, quant=2.0, log_eps=0.0, density=0.7, min_len=12, join=False, scale=0.8):
    h = cv2.createCLAHE(2.0, (8, 8)).apply(g) if clahe else g
    if up > 1:
        h = cv2.resize(h, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    d = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, scale, 0.6, quant, 22.5, log_eps, density, 1024)
    s = d.detect(h)[0]
    s = np.zeros((0, 2, 2)) if s is None else s.reshape(-1, 2, 2).astype(float) / up
    s = s[np.linalg.norm(s[:, 1] - s[:, 0], axis=1) >= min_len]
    return JN._join(s) if join and len(s) else s


sys.path.insert(0, HQ + "/recordings/edge_checks_20261208")
from contour_edges import outlines
V = [("live map now: LSD, 1 frame", 1, dict()),
     ("placement now: CLAHE x2 joined, 1 frame", 1, dict(up=2, clahe=True, join=True)),
     ("CLAHE x2 joined, quant 1.0 density 0.5", 1, dict(up=2, clahe=True, join=True, quant=1.0, density=0.5)),
     ("CLAHE x2 joined, mean of 8 frames", 8, dict(up=2, clahe=True, join=True)),
     ("CLAHE x2 joined, quant 1.0 density 0.5, mean of 8", 8, dict(up=2, clahe=True, join=True, quant=1.0, density=0.5)),
     ("CLAHE x2 joined, quant 0.7 density 0.4, mean of 8", 8, dict(up=2, clahe=True, join=True, quant=0.7, density=0.4)),
     ("q1.0 d0.5 mean8, LSD scale 1.0", 8, dict(up=2, clahe=True, join=True, quant=1.0, density=0.5, scale=1.0)),
     ("q1.0 d0.5 mean8, log_eps -1", 8, dict(up=2, clahe=True, join=True, quant=1.0, density=0.5, log_eps=-1.0)),
     ("q1.0 d0.5 mean8, no x2", 8, dict(up=1, clahe=True, join=True, quant=1.0, density=0.5, scale=1.0)),
     ("outlines (Canny 55/85 + polygons), mean of 8", 8, dict(outl=True)),
     ("outlines + LSD sensitive, mean of 8", 8, dict(outl=True, both=True))]
if len(sys.argv) > 2:
    V = [V[int(i)] for i in sys.argv[2].split(",")]
for cam in ("cam1", "cam2"):
    print(cam)
    for name, n, kw in V:
        imgs = [load(cam, k, n) for k in starts]
        t0 = time.perf_counter()
        S = [(np.concatenate([outlines(g)[0], lsd(g, up=2, clahe=True, join=True, quant=1.0, density=0.5)]) if kw.get("both") else outlines(g)[0]) if kw.get("outl") else lsd(g, **kw) for g in imgs]
        dt = (time.perf_counter() - t0) / len(S)
        M = []
        for s in S:
            m = np.zeros(imgs[0].shape, np.uint8)
            for a, b in s:
                cv2.line(m, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), 1, 1)
            M.append(m)
        D = [cv2.dilate(m, np.ones((3, 3), np.uint8)) for m in M]
        Dsum = np.sum(D, 0)
        real = one = 0
        for m, d in zip(M, D):
            others = (Dsum - d) / (len(M) - 1)
            real += np.sum(m & (others >= 0.3)); one += np.sum(m & (others < 0.3))
        print(f"  {name:52s} segments {np.mean([len(s) for s in S]):5.0f}; edge px real {real / len(M):6.0f}, one-off {one / len(M):5.0f} ({100 * one / (real + one):3.0f}%); {1000 * dt:4.0f} ms")

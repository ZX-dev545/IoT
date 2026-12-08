"""Edges as connected outlines: Canny (hysteresis keeps a faint edge joined to a strong one) on the
mean of 8 frames, outlines traced and straightened into polygons (approxPolyDP); polygon sides
are the segments, polygon corners are where edges meet. Crop around the box, both cameras,
LSD (sensitive) vs outlines, and the polygon corners."""
import sys
import cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import junctions as JN


def outlines(g, sigma=1.5, lo_pct=80, hi_pct=93, eps=1.5, min_len=6):
    b = cv2.GaussianBlur(g.astype(np.float32), (0, 0), sigma)
    gm = np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1))
    hi, lo = np.percentile(gm, hi_pct), np.percentile(gm, lo_pct)
    e = cv2.Canny(np.clip(b, 0, 255).astype(np.uint8), lo, hi, L2gradient=True) if False else \
        cv2.Canny(cv2.Sobel(b, cv2.CV_16S, 1, 0), cv2.Sobel(b, cv2.CV_16S, 0, 1), lo, hi, L2gradient=True)
    cs, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    segs, corners = [], []
    for c in cs:
        if len(c) < 2 * min_len:
            continue
        p = cv2.approxPolyDP(c, eps, False).reshape(-1, 2).astype(float)
        for a, q in zip(p[:-1], p[1:]):
            if np.linalg.norm(q - a) >= min_len:
                segs.append((a, q))
        corners.extend(p[1:-1])
    segs = np.array(segs).reshape(-1, 2, 2)
    # an outline is traced along both sides of a thin edge: drop repeats (both ends within 2 px)
    keep = []
    for s in segs:
        if not any(min(np.abs(s - t).max(), np.abs(s - t[::-1]).max()) < 2.0 for t in keep):
            keep.append(s)
    return np.array(keep).reshape(-1, 2, 2), np.array(corners).reshape(-1, 2), e


if __name__ == "__main__":
    run, k, out = "recordings/20261208_170105", 300, sys.argv[1]
    CROP = {"cam1": (380, 280, 600, 420), "cam2": (430, 300, 640, 440)}
    rows = []
    MODES = [("outlines", dict(lo_pct=55, hi_pct=85)), ("outlines", dict(lo_pct=40, hi_pct=75))]
    for mode, kw in MODES:
        tiles = []
        for c, (x0, y0, x1, y1) in CROP.items():
            bgr = np.clip(np.mean([cv2.imread(f"{run}/{c}/raw_{i:06d}.jpg").astype(np.float32) for i in range(k, k + 8)], 0) + .5, 0, 255).astype(np.uint8)
            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            if mode == "lsd":
                s = JN.segments(g, **JN.LSD_SENSITIVE)[0]; cn = np.zeros((0, 2))
            else:
                s, cn, _ = outlines(g, **kw)
            im = cv2.resize(bgr[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            P = lambda q: tuple(np.round((q - [x0, y0]) * 3).astype(int))
            for a, b in s:
                cv2.line(im, P(a), P(b), (60, 230, 255), 1, cv2.LINE_AA)
            for q in cn:
                cv2.circle(im, P(q), 3, (60, 255, 60), -1)
            cv2.putText(im, f"{c}: {'LSD sensitive' if mode == 'lsd' else f'outlines, Canny thresholds at percentiles {kw}'}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
            tiles.append(im)
        h = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
        rows.append(np.hstack([tiles[0], np.full((h, 6, 3), 255, np.uint8), tiles[1]]))
    w = max(r.shape[1] for r in rows)
    cv2.imwrite(out, np.vstack([np.hstack([r, np.zeros((r.shape[0], w - r.shape[1], 3), np.uint8)]) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 85])

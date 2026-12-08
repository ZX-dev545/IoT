"""Gradient strength around the box (mean of 8 frames), smoothed at sigma 1, 2.5 and 5 px,
each contrast-stretched: does the shadow's outline stand out from the floor grain at a coarser
scale? Rows: sigma; columns cam1 | cam2."""
import cv2, numpy as np, sys
run, k, out = "recordings/20261208_170105", 300, sys.argv[1]
CROP = {"cam1": (380, 280, 600, 420), "cam2": (430, 300, 640, 440)}
rows = []
for sg in (1.0, 2.5, 5.0):
    tiles = []
    for c, (x0, y0, x1, y1) in CROP.items():
        b = np.mean([cv2.imread(f"{run}/{c}/raw_{i:06d}.jpg").astype(np.float32) for i in range(k, k + 8)], 0)
        g = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (0, 0), sg)
        m = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))[y0:y1, x0:x1] * sg   # scale-normalised
        m = np.clip(255 * m / np.percentile(m, 99), 0, 255).astype(np.uint8)
        t = cv2.resize(cv2.applyColorMap(m, cv2.COLORMAP_INFERNO), None, fx=2.5, fy=2.5)
        cv2.putText(t, f"{c}: gradient, sigma {sg} px", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        tiles.append(t)
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    rows.append(np.hstack([tiles[0], np.full((h, 4, 3), 255, np.uint8), tiles[1]]))
w = max(r.shape[1] for r in rows)
cv2.imwrite(out, np.vstack([np.hstack([r, np.zeros((r.shape[0], w - r.shape[1], 3), np.uint8)]) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 85])

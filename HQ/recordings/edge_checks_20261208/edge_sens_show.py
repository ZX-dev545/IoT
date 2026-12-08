import sys
import cv2, numpy as np
sys.path.insert(0, r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ/recordings/edge_checks_20261208")
sys.argv = [sys.argv[0], sys.argv[1], "0"] + sys.argv[2:]
import importlib.util
spec = importlib.util.spec_from_file_location("es", sys.path[0] + "/edge_sensitivity.py")
run, k, out = sys.argv[1], int(sys.argv[3]), sys.argv[4]
src = open(sys.path[0] + "/edge_sensitivity.py").read().split("V = [")[0]
ns = {}; exec(src.replace("run = sys.argv[1]", f"run = {run!r}"), ns)
rows = []
for cam in ("cam1", "cam2"):
    tiles = []
    for title, n, kw in (("before: 1 frame, default LSD", 1, dict(up=2, clahe=True, join=True)),
                         ("now: mean of 8 frames, quant 1.0, density 0.5", 8, dict(up=2, clahe=True, join=True, quant=1.0, density=0.5))):
        g = ns["load"](cam, k, n); s = ns["lsd"](g, **kw)
        im = cv2.cvtColor((g * 0.45).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        im = cv2.resize(im, None, fx=1.5, fy=1.5)
        for a, b in s:
            cv2.line(im, tuple(np.round(a * 1.5).astype(int)), tuple(np.round(b * 1.5).astype(int)), (60, 230, 255), 1, cv2.LINE_AA)
        cv2.putText(im, f"{cam} {title}: {len(s)} edges, {int(np.linalg.norm(s[:,1]-s[:,0],axis=1).sum())} px", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(im)
    rows.append(np.hstack([tiles[0], np.full((tiles[0].shape[0], 6, 3), 255, np.uint8), tiles[1]]))
cv2.imwrite(out, np.vstack([rows[0], np.full((6, rows[0].shape[1], 3), 255, np.uint8), rows[1]]), [cv2.IMWRITE_JPEG_QUALITY, 85])

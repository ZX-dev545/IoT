"""Box 2 (left of the long box, next to the keyboard): for every run in its patch, where it drops out."""
import runpy, sys, os, io, contextlib
import numpy as np, cv2
OUT = "recordings/edge_checks_20261208/"
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(OUT + "chain_edges.py")
globals().update(g)
B1 = tuple(int(v) for v in os.environ.get("B1", "255,245,380,310").split(","))
sel = [i for i in range(len(runs)) if B1[0] <= mid[i][0] <= B1[2] and B1[1] <= mid[i][1] <= B1[3]]
C = COST_REAL_U
for i in sel:
    c = C[i]; b = c.argmin()
    stt = "not matched" if st[i] == U else f"{100*zs[st[i]]:.0f} cm"
    why = "KEPT" if keep[i] else ("best miss over 2 sigma" if c.min() > 2 * sigma else ("chain evidence %.1f < T" % ev.get(root[i], 0) if st[i] != U else "neighbours outvoted it"))
    print(f"run {i} mid {tuple(mid[i].astype(int))}: best alone {100*zs[b]:.0f} cm miss {c[b]:.2f} px ({c[b]/sigma:.1f} sigma); chosen {stt}; {why}")
S = 5
x0, y0, x1, y1 = B1
a = cv2.resize(BGR[0][y0:y1, x0:x1], None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
a = (a * .7).astype(np.uint8)
for i in sel:
    cc = col(zrun[i]) if keep[i] else ((255, 255, 255) if C[i].min() <= 2 * sigma else (0, 0, 255))
    cv2.polylines(a, [np.round((runs[i] - [x0, y0] + .5) * S).astype(np.int32)], False, cc, 2)
    cv2.putText(a, str(i), tuple(np.round((mid[i] - [x0, y0]) * S + [2, -4]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .35, (255, 255, 255), 1)
Q = np.concatenate([warp(floor_homography(c1, C2cam, z), runs[i].astype(float)) for i in sel for z in (0, .3)])
bx0, by0 = np.maximum(np.floor(Q.min(0) - 15).astype(int), 0); bx1, by1 = np.minimum(np.ceil(Q.max(0) + 15).astype(int), [800, 600])
b = (cv2.resize(BGR[1][by0:by1, bx0:bx1], None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC) * .7).astype(np.uint8)
ys, xs = np.nonzero(E2[by0:by1, bx0:bx1])
for x, y in zip(xs, ys): cv2.rectangle(b, (x * S + 1, y * S + 1), ((x + 1) * S - 2, (y + 1) * S - 2), (150, 150, 150), -1)
for i in sel:
    z = zrun[i] if keep[i] else zs[C[i].argmin()]
    q = warp(floor_homography(c1, C2cam, z), runs[i].astype(float))
    cc = col(z) if keep[i] else ((255, 255, 255) if C[i].min() <= 2 * sigma else (0, 0, 255))
    cv2.polylines(b, [np.round((q - [bx0, by0] + .5) * S).astype(np.int32)], False, cc, 2)
cv2.imwrite(OUT + "box2_cam1.jpg", a); cv2.imwrite(OUT + "box2_cam2.jpg", b)
print("cam2 patch", bx0, by0, bx1, by1)

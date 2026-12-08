"""The red line along the bottom of the door frame: which runs, which heights fit, and where they land in cam2."""
import runpy, sys, os, io, contextlib
import numpy as np, cv2
OUT = "recordings/edge_checks_20261208/"
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(OUT + "chain_edges.py")
globals().update(g)
B1 = (230, 120, 480, 200)   # cam1 patch: the door threshold lines
sel = [i for i in np.nonzero(keep)[0] if B1[0] <= mid[i][0] <= B1[2] and B1[1] <= mid[i][1] <= B1[3]]
for i in sel:
    c = COST_REAL[i]; L = -c ** 2 / (2 * sigma ** 2)
    print(f"run {i} mid {tuple(mid[i].astype(int))} chosen {100 * zrun[i]:.0f} cm | cost there {c[st[i]]:.2f} px, at 0 cm {c[0]:.2f} px, best alone {100 * zs[c.argmin()]:.0f} cm ({c.min():.2f} px)")
np.save(OUT + "door_sel.npy", np.array(sel))
# picture: cam1 patch with chain colours, cam2 patch with its edges and the runs warped at the chosen height (red) and at 0 cm (cyan)
S = 4
x0, y0, x1, y1 = B1
a = cv2.resize((BGR[0][y0:y1, x0:x1] * .5).astype(np.uint8), None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
for i in sel:
    cv2.polylines(a, [np.round((runs[i] - [x0, y0]) * S).astype(np.int32)], False, (60, 60, 255) if zrun[i] > .2 else (255, 140, 40), 3)
    cv2.putText(a, str(i), tuple(np.round((mid[i] - [x0, y0]) * S + [0, -6]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
Q = np.concatenate([warp(floor_homography(c1, C2cam, zrun[i]), runs[i].astype(float)) for i in sel] + [warp(floor_homography(c1, C2cam, 0), runs[i].astype(float)) for i in sel])
bx0, by0 = np.floor(Q.min(0) - 25).astype(int); bx1, by1 = np.ceil(Q.max(0) + 25).astype(int)
bx0, by0 = max(bx0, 0), max(by0, 0)
b = cv2.resize((BGR[1][by0:by1, bx0:bx1] * .5).astype(np.uint8), None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
ys, xs = np.nonzero(E2[by0:by1, bx0:bx1])
for x, y in zip(xs, ys): cv2.rectangle(b, (x * S, y * S), ((x + 1) * S - 1, (y + 1) * S - 1), (120, 120, 120), -1)
for i in sel:
    for z, cc in ((zrun[i], (60, 60, 255)), (0.0, (255, 255, 0))):
        q = warp(floor_homography(c1, C2cam, z), runs[i].astype(float))
        cv2.polylines(b, [np.round((q - [bx0, by0]) * S).astype(np.int32)], False, cc, 2)
cv2.imwrite(OUT + "door_cam1.jpg", a); cv2.imwrite(OUT + "door_cam2.jpg", b)
print("cam2 patch", bx0, by0, bx1, by1)

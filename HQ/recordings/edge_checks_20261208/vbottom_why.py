"""Bottom of box 2's right-hand vertical edge: its pixels, where they land in cam2, and why it misses."""
import runpy, sys, os, io, contextlib
import numpy as np, cv2
OUT = "recordings/edge_checks_20261208/"
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(OUT + "chain_edges.py")
globals().update(g)
ids = [i for i in range(len(runs)) if 350 <= mid[i][0] <= 375 and 270 <= mid[i][1] <= 320]
for i in ids:
    print(f"run {i}: pixels {runs[i][0].tolist()}..{runs[i][-1].tolist()} (n={len(runs[i])}), aligned with vertical {bool(ALIGNED[i])}, "
          f"best {COST_REAL_U[i].min():.2f} px at {100*zs[COST_REAL_U[i].argmin()]:.0f} cm, chosen {'-' if st[i]==U else f'{100*zs[st[i]]:.0f} cm'}, kept {keep[i]}, nb {nb[i]}")
# where every pixel of these runs would land in cam2 if the edge were exactly vertical through the
# kept part: height along the image direction of the vertical, from the top corner (1191's end, 11 cm)
S = 6
x0, y0, x1, y1 = 340, 260, 385, 320
a = (cv2.resize(BGR[0][y0:y1, x0:x1], None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC) * .75).astype(np.uint8)
ys, xs = np.nonzero(E1[y0:y1, x0:x1])
for x, y in zip(xs, ys): cv2.rectangle(a, (x * S + 1, y * S + 1), ((x + 1) * S - 2, (y + 1) * S - 2), (150, 150, 150), -1)
for i in ids:
    cc = col(zrun[i]) if keep[i] else (255, 255, 255)
    cv2.polylines(a, [np.round((runs[i] - [x0, y0] + .5) * S).astype(np.int32)], False, cc, 2)
    cv2.putText(a, str(i), tuple(np.round((mid[i] - [x0, y0]) * S + [6, 0]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
# cam2: lift each pixel at heights from 0..11 cm along the run, show at chosen or best
pts2 = []
for i in ids:
    z = zrun[i] if st[i] != U else zs[COST_REAL_U[i].argmin()]
    pts2.append((i, warp(floor_homography(c1, C2cam, z), runs[i].astype(float)), keep[i], z))
allq = np.concatenate([q for _, q, _, _ in pts2])
bx0, by0 = np.maximum(np.floor(allq.min(0) - 25).astype(int), 0); bx1, by1 = np.ceil(allq.max(0) + 25).astype(int)
b = (cv2.resize(BGR[1][by0:by1, bx0:bx1], None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC) * .75).astype(np.uint8)
ys, xs = np.nonzero(E2[by0:by1, bx0:bx1])
for x, y in zip(xs, ys): cv2.rectangle(b, (x * S + 1, y * S + 1), ((x + 1) * S - 2, (y + 1) * S - 2), (150, 150, 150), -1)
for i, q, k, z in pts2:
    cv2.polylines(b, [np.round((q - [bx0, by0] + .5) * S).astype(np.int32)], False, col(z) if k else (255, 255, 255), 2)
    cv2.putText(b, f"{i}@{100*z:.0f}", tuple(np.round((q[len(q)//2] - [bx0, by0]) * S + [6, 0]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
cv2.imwrite(OUT + "vbottom_cam1.jpg", a); cv2.imwrite(OUT + "vbottom_cam2.jpg", b)

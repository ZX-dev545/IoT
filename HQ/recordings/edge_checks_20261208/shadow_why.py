"""Why the left end of the box's shadow isn't matched: per run, the best miss with and without the
bright/dark direction check, and where it lands in cam2."""
import runpy, sys, os, io, contextlib
import numpy as np, cv2
sys.argv = ["x", os.environ["TMPJPG"]]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path("recordings/edge_checks_20261208/outline_match.py")
globals().update(g)
# undo the control's shifted maps
E2, gx2, gy2 = edges(G[1])
dist2, lab2 = cv2.distanceTransformWithLabels((E2 == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
lab_xy = np.zeros((lab2.max() + 1, 2), np.float32); zy, zx = np.nonzero(E2 > 0); lab_xy[lab2[zy, zx]] = np.c_[zx, zy]
n2 = np.stack([gx2, gy2], -1); n2 /= np.linalg.norm(n2, axis=-1, keepdims=True) + 1e-9
g.update(dist2=dist2, lab2=lab2, lab_xy=lab_xy, n2=n2)

def costs(r, z, use_dir=True):
    P = r.astype(np.float32); H = floor_homography(c1, C2cam, z); Q = warp(H, P)
    x, y = Q[:, 0], Q[:, 1]
    d = cv2.remap(dist2, x.astype(np.float32).reshape(1, -1), y.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR).ravel()
    if not use_dir: return np.minimum(d, CAP).mean(), Q
    N = np.stack([gx1[r[:, 1], r[:, 0]], gy1[r[:, 1], r[:, 0]]], 1); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    Qn = warp(H, P + 2 * N) - Q; Qn /= np.linalg.norm(Qn, axis=1, keepdims=True) + 1e-9
    xi, yi = np.clip(np.round(x).astype(int), 0, W_ - 1), np.clip(np.round(y).astype(int), 0, H_ - 1)
    nb = lab_xy[lab2[yi, xi]].astype(int); m2 = n2[nb[:, 1], nb[:, 0]]
    ang = np.degrees(np.arccos(np.clip((Qn * m2).sum(1), -1, 1)))
    return np.where(ang < 30, np.minimum(d, CAP), CAP).mean(), Q, ang, d

sel = [i for i, r in enumerate(runs) if 405 <= r[len(r)//2][0] <= 440 and 325 <= r[len(r)//2][1] <= 390 and not seen2[i]]
print(f"sigma {sigma:.2f}; unmatched runs at the shadow's left end in cam1: {len(sel)}")
for i in sel:
    r = runs[i]
    cd = [costs(r, z) for z in zs]; cn = [costs(r, z, False)[0] for z in zs]
    jb = int(np.argmin([c[0] for c in cd])); jn = int(np.argmin(cn))
    c0, Q0, ang0, d0 = costs(r, 0.0)
    print(f"run mid cam1 {tuple(r[len(r)//2])}: with direction check best {cd[jb][0]:.2f} px at {zs[jb]*100:.0f} cm; "
          f"without it best {cn[jn]:.2f} px at {zs[jn]*100:.0f} cm. At 0 cm: lands at cam2 {tuple(Q0[len(r)//2].round(0))}, "
          f"distance to nearest cam2 edge px median {np.median(d0):.1f}, direction mismatch median {np.median(ang0):.0f} deg")
np.save("recordings/edge_checks_20261208/shadow_sel.npy", np.array(sel))

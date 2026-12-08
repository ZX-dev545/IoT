"""Pair edges between the cameras by warping, one frame (tick 300, mean of 8 frames).
1. Every cam1 edge (fat and thin) is warped into cam2 through the floor (z = 0) with the poses.
2. The warp is corrected from the edges themselves: a small homography on top of it, fitted so
   that warped cam1 edges lie on the cam2 edges nearest them (robust loss: standing edges,
   which don't fit the floor, are outliers), with the search tolerance shrinking 25 -> 12 -> 6 px.
3. Each cam1 edge is swept through horizontal planes z = 0..60 cm (corrected warp) and paired
   with the cam2 edge it lands on best; that z is its height. Ambiguous if another cam2 edge
   fits within 1 px at a height more than 3 cm away."""
import sys, json
import cv2, numpy as np
from scipy.optimize import least_squares
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import junctions as JN, fatedges as FE
from hq.geometry import Camera
from hq.parallax import floor_homography
run, k, out = "recordings/20261208_170105", 300, sys.argv[1]
rows = [json.loads(l) for l in open(f"{run}/scene.jsonl")]
ref = [r for r in rows if len(r.get("cameras") or []) == 2][-1]
cam_of = lambda c: Camera(c["name"], np.array(c["K"]), np.zeros(5), (800, 600), np.array(c["R"]), np.array(c["t"]))
c1, c2 = (cam_of(c) for c in ref["cameras"])
B = [np.clip(np.mean([cv2.imread(f"{run}/{c}/raw_{i:06d}.jpg").astype(np.float32) for i in range(k, k + 8)], 0) + .5, 0, 255).astype(np.uint8) for c in ("cam1", "cam2")]
G = [cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) for b in B]
OUTL = "outl" in sys.argv
if OUTL:
    sys.path.insert(0, HQ + "/recordings/edge_checks_20261208")
    from contour_edges import outlines
    EW = [(lambda s_: (s_, np.zeros(len(s_)), None))(np.concatenate([outlines(g)[0], JN.segments(g, **JN.LSD_SENSITIVE)[0]])) for g in G]
else:
    EW = [FE.bands(JN.segments(g, **JN.LSD_SENSITIVE)[0]) for g in G]
E1, W1 = EW[0][0], EW[0][1]
E2, W2 = EW[1][0], EW[1][1]
L1 = np.linalg.norm(E1[:, 1] - E1[:, 0], axis=1); L2 = np.linalg.norm(E2[:, 1] - E2[:, 0], axis=1)
MINL = 15 if OUTL else 20
E1, W1 = E1[L1 >= MINL], W1[L1 >= MINL]; E2, W2 = E2[L2 >= MINL], W2[L2 >= MINL]
L2 = np.linalg.norm(E2[:, 1] - E2[:, 0], axis=1)
u2 = (E2[:, 1] - E2[:, 0]) / L2[:, None]; n2 = np.c_[-u2[:, 1], u2[:, 0]]


def hw(H, P):
    q = np.c_[P.reshape(-1, 2), np.ones(len(P.reshape(-1, 2)))] @ H.T
    return (q[:, :2] / q[:, 2:]).reshape(P.shape)


def corr(Hm, tol, ang=5.0):
    """For each cam1 edge, the cam2 edge its warp lies along: (i, j, perp offset of each end)."""
    W = hw(Hm, E1)
    d = W[:, 1] - W[:, 0]; Lw = np.linalg.norm(d, axis=1); uw = d / Lw[:, None]
    cosang = np.abs(uw @ u2.T)
    off = np.maximum(np.abs(((W[:, None, 0] - E2[None, :, 0]) * n2[None]).sum(-1)), np.abs(((W[:, None, 1] - E2[None, :, 0]) * n2[None]).sum(-1)))
    t0 = ((W[:, None, 0] - E2[None, :, 0]) * u2[None]).sum(-1); t1 = ((W[:, None, 1] - E2[None, :, 0]) * u2[None]).sum(-1)
    overlap = np.minimum(np.maximum(t0, t1), L2[None]) - np.maximum(np.minimum(t0, t1), 0)
    ok = (cosang > np.cos(np.radians(ang))) & (off < tol) & (overlap > 0.3 * np.minimum(Lw[:, None], L2[None]))
    off = np.where(ok, off, np.inf)
    j = np.argmin(off, 1)
    i = np.nonzero(np.isfinite(off[np.arange(len(E1)), j]))[0]
    return i, j[i], off[i, j[i]]


H0 = floor_homography(c1, c2)
i, j, o = corr(H0, 50)
print(f"{len(E1)} cam1 / {len(E2)} cam2 edges >= 20 px. Floor warp from the poses: {len(i)} edges land within 50 px of a parallel cam2 edge, offset median {np.median(o):.1f} px")
# correct cam2's pose relative to cam1 (3 rotation + 3 position numbers), so that warps at every
# height follow from one physically consistent pair of cameras
MODE = sys.argv[2] if len(sys.argv) > 2 else "pose"
def cam2_of(p):
    w = p[:3]; th = np.linalg.norm(w)
    Kx = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / max(th, 1e-12)
    Rd = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
    R = Rd @ c2.R; C = c2.centre + p[3:]
    return Camera(c2.name, c2.K, np.zeros(5), (800, 600), R, -R @ C)
A_of = lambda p: np.array([[1 + p[0], p[1], p[2]], [p[3], 1 + p[4], p[5]], [p[6] * 1e-4, p[7] * 1e-4, 1.0]])
if MODE == "pose":
    p = np.zeros(6); Hz = lambda p, z=0.0: floor_homography(c1, cam2_of(p), z)
else:
    p = np.zeros(8); Hz = lambda p, z=0.0: A_of(p) @ floor_homography(c1, c2, z)
for tol in (25, 12, 6):
    i, j, _ = corr(Hz(p), tol)
    def res(p):
        W = hw(Hz(p), E1[i])
        return np.r_[((W[:, 0] - E2[j, 0]) * n2[j]).sum(-1), ((W[:, 1] - E2[j, 0]) * n2[j]).sum(-1)]
    p = least_squares(res, p, loss="soft_l1", f_scale=2.0).x
    i, j, o = corr(Hz(p), tol)
    print(f"  [{MODE}] corrected with {len(i)} pairs within {tol} px: offsets median {np.median(o):.1f} px, {np.sum(o < 3)} under 3 px")
if MODE == "pose":
    print(f"cam2 turned {np.degrees(np.linalg.norm(p[:3])):.2f} deg, moved {100 * np.linalg.norm(p[3:]):.1f} cm")
sh = hw(Hz(p), np.array([[400., 300.]])) - hw(H0, np.array([[400., 300.]]))
print(f"correction moves the picture centre by {np.linalg.norm(sh):.1f} px")
# height sweep
FACE = "face" in sys.argv
mids = (E1[:, 0] + E1[:, 1]) / 2
DBG = int(np.argmin(np.linalg.norm(mids - [481, 323], axis=1)))
zs = np.arange(0, 0.605, 0.01)
best = [(np.inf, -1, 0.0)] * len(E1); second = [(np.inf, -1, 0.0)] * len(E1)
for z in zs:
    ii, jj, oo = corr(Hz(p, z), 4.0)
    C2 = cam2_of(p) if MODE == "pose" else c2
    for a, b, o_ in zip(ii, jj, oo):
        # the same face on the same side in both pictures: cam1's edge put on plane z, seen by both
        r = c1.ray(E1[a]); lam = (z - c1.centre[2]) / r[:, 2]; X = c1.centre + lam[:, None] * r
        if FACE and not FE.same_face(c1, C2, G[0], G[1], X):
            continue
        if False and a == DBG:
            print(f"   box top edge at z={100 * z:.0f} cm -> cam2 edge {b} (mid {np.round(E2[b].mean(0)).astype(int).tolist()}), offset {o_:.1f} px")
        if o_ < best[a][0]:
            if best[a][1] != b and abs(best[a][2] - z) > 0.03: second[a] = best[a]
            best[a] = (o_, b, z)
        elif o_ < second[a][0] and b != best[a][1] and abs(best[a][2] - z) > 0.03:
            second[a] = (o_, b, z)
match = [(a, best[a][1], best[a][2], best[a][0]) for a in range(len(E1)) if best[a][1] >= 0 and not (second[a][0] < best[a][0] + 1.0)]
amb = [a for a in range(len(E1)) if best[a][1] >= 0 and second[a][0] < best[a][0] + 1.0]
# how sharply each pairing pins the height: how far the warped edge moves across its partner
# per cm of height (signed offset of the warped midpoint at z +- 5 cm); sigma_z = leftover warp
# error (median offset of the floor fit) / that slope
SIG_PX = float(np.median(o))
def soff(a, b, z):
    W = hw(Hz(p, z), E1[a]); m = W.mean(0)
    return float((m - E2[b, 0]) @ n2[b])
sig = {}
for a, b, zz, _ in match:
    slope = abs(soff(a, b, zz + 0.05) - soff(a, b, max(zz - 0.05, -0.05))) / ((zz + 0.05 - max(zz - 0.05, -0.05)) * 100)
    sig[a] = SIG_PX / max(slope, 1e-6) / 100                     # metres
print(f"leftover warp error {SIG_PX:.1f} px -> height uncertainty per edge (cm): median {100 * np.median(list(sig.values())):.0f}, "
      f"under 3 cm: {sum(v < .03 for v in sig.values())}, under 5 cm: {sum(v < .05 for v in sig.values())}, over 20 cm: {sum(v > .2 for v in sig.values())} of {len(sig)}")
z = np.array([m[2] for m in match])
print(f"paired {len(match)} (ambiguous {len(amb)}): floor (0-2 cm) {np.sum(z <= .02)}, 3-8 cm {np.sum((z > .02) & (z <= .08))}, 8-20 cm {np.sum((z > .08) & (z <= .2))}, >20 cm {np.sum(z > .2)}")
# 3D wireframe: each paired cam1 edge put on its plane z (cam1 rays), with its uncertainty
segs3 = []
for a, b, zz, _ in match:
    r = c1.ray(E1[a]); lam = (zz - c1.centre[2]) / r[:, 2]; X = c1.centre + lam[:, None] * r
    segs3.append(dict(a=X[0].round(4).tolist(), b=X[1].round(4).tolist(), z=round(float(zz), 3), sig=round(float(sig[a]), 3)))
C2f = cam2_of(p) if MODE == "pose" else c2
json.dump(dict(segs=segs3, cams=[dict(name="cam1", c=c1.centre.round(3).tolist(), look=(c1.R[2]).round(3).tolist()),
                                 dict(name="cam2", c=C2f.centre.round(3).tolist(), look=(C2f.R[2]).round(3).tolist())]),
          open(out.rsplit(".", 1)[0] + ".json", "w"))
box = [m for m in match if 420 <= (E1[m[0]][0][0] + E1[m[0]][1][0]) / 2 <= 540 and 300 <= (E1[m[0]][0][1] + E1[m[0]][1][1]) / 2 <= 390 and np.linalg.norm(E1[m[0]][1] - E1[m[0]][0]) > 40]
print("long edges in the box's area (cam1):", [(np.round((E1[a][0] + E1[a][1]) / 2).astype(int).tolist(), f"{100 * zz:.0f} +- {100 * sig[a]:.0f} cm") for a, b, zz, _ in box])
# picture: cam1 edges coloured by height | cam2 with its edges (grey) and cam1 edges warped at their height
def col(zz): return (255, 140, 40) if zz <= .02 else ((60, 220, 60) if zz <= .08 else ((0, 220, 255) if zz <= .2 else (40, 40, 255)))
S_ = 1.5; P = lambda q: tuple(int(round(x * S_)) for x in q)
v1 = cv2.resize((B[0] * .5).astype(np.uint8), None, fx=S_, fy=S_); v2 = cv2.resize((B[1] * .5).astype(np.uint8), None, fx=S_, fy=S_)
for e in E1: cv2.line(v1, P(e[0]), P(e[1]), (110, 110, 110), 1, cv2.LINE_AA)
for e in E2: cv2.line(v2, P(e[0]), P(e[1]), (110, 110, 110), 1, cv2.LINE_AA)
for a in amb: cv2.line(v1, P(E1[a][0]), P(E1[a][1]), (255, 0, 255), 1, cv2.LINE_AA)
for a, b, zz, _ in match:
    c = col(zz)
    cv2.line(v1, P(E1[a][0]), P(E1[a][1]), c, 2, cv2.LINE_AA)
    cv2.line(v2, P(E2[b][0]), P(E2[b][1]), c, 2, cv2.LINE_AA)
    if np.linalg.norm(E1[a][1] - E1[a][0]) > 45:
        cv2.putText(v1, f"{100 * zz:.0f}+-{min(100 * sig[a], 99):.0f}", P((E1[a][0] + E1[a][1]) / 2 + [3, -3]), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
for v, t in ((v1, "cam1: height +- uncertainty (cm) where the warp lands; blue = floor, green 3-8, yellow 8-20, red >20, magenta ambiguous"), (v2, "cam2: the edge each one landed on")):
    cv2.putText(v, t, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
cv2.imwrite(out, np.hstack([v1, np.full((v1.shape[0], 6, 3), 255, np.uint8), v2]), [cv2.IMWRITE_JPEG_QUALITY, 85])

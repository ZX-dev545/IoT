"""Which edges and corners are the same in both cameras, and how high are they? One frame
(tick 300, mean of 8 frames), whole traced edges compared with the other camera's edge pixels.

1. Edge pixels: Canny on each camera's picture (smoothed 1.5 px), thresholds at the 55th and
   85th percentile of gradient strength (hysteresis: a weak edge pixel is kept if it connects
   to a strong one).
2. Runs: cam1's edge pixels are traced along their curves and cut into consecutive runs of
   about 10 pixels. No straightening and no length limit (only specks under 3 pixels are left
   out: they have no direction).
3. Corners: points where a traced curve turns by more than 30 degrees (found on the curve
   straightened to within 1.5 px, only to locate the turns).
4. cam2's pose relative to cam1 is fitted so that cam1's edge pixels, warped into cam2 through
   the floor plane, land on cam2's edge pixels. Each pixel's miss is capped at 8 px (robust:
   pixels of standing things don't fit the floor and shouldn't pull the fit).
   sigma = the median miss after the fit = how far a correctly warped pixel still lands from its
   partner: the measurement noise everything else is judged against.
5. Each run is swept through horizontal planes z = 0..60 cm (1 cm steps): warp its pixels into
   cam2 at that height, look up each pixel's distance to the nearest cam2 edge pixel (a
   distance map, computed once), counting it as a full miss (8 px) unless the brightness
   step across the edge points the same way in both pictures. Run cost(z) = mean over its
   pixels. Likelihood(z) = exp(-cost^2 / 2 sigma^2). Height = best z; uncertainty = spread of z
   under that likelihood; "two heights" if a second, separate peak (>5 cm away) has at least
   half the best one's likelihood. A run is "not seen by cam2" if even its best cost is over
   2 sigma.
6. Corners: the same sweep, distance from the warped cam1 corner to the nearest cam2 corner,
   with sigma_corner = 1.5 sigma (a corner's position is less certain than an edge's).
Writes a picture, a JSON for the wireframe, and prints counts.
"""
import sys, json, os
import cv2, numpy as np
from scipy.optimize import least_squares
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq.geometry import Camera
from hq.parallax import floor_homography

# EDGE_RUN / EDGE_TICK: any recording-style folder (HQ's live edge map writes one per refresh)
run = os.environ.get("EDGE_RUN", "recordings/20261208_170105"); k = int(os.environ.get("EDGE_TICK", 300)); out = sys.argv[1]
TICK = k                     # k is reused as a loop variable below
rows = [json.loads(l) for l in open(f"{run}/scene.jsonl")]
ref = [r for r in rows if len(r.get("cameras") or []) == 2][-1]
cam_of = lambda c: Camera(c["name"], np.array(c["K"]), np.zeros(5), (800, 600), np.array(c["R"]), np.array(c["t"]))
c1, c2 = (cam_of(c) for c in ref["cameras"])
# average the 8 frames from tick k (whichever exist: a live refresh may have fewer)
BGR = [np.clip(np.mean([cv2.imread(f"{run}/{c}/raw_{i:06d}.jpg").astype(np.float32) for i in range(k, k + 8)
                        if os.path.exists(f"{run}/{c}/raw_{i:06d}.jpg")], 0) + .5, 0, 255).astype(np.uint8) for c in ("cam1", "cam2")]
G = [cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32) for b in BGR]
CAP = 8.0


EDGE_SIGMA = float(os.environ.get("EDGE_SIGMA", "1.5"))


def edges(g, sigma=EDGE_SIGMA, lo_pct=55, hi_pct=85):
    b = cv2.GaussianBlur(g, (0, 0), sigma)
    gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)
    gm = np.hypot(gx, gy)
    lo, hi = np.percentile(gm, lo_pct), np.percentile(gm, hi_pct)
    e = cv2.Canny(cv2.Sobel(b, cv2.CV_16S, 1, 0), cv2.Sobel(b, cv2.CV_16S, 0, 1), lo, hi, L2gradient=True)
    return e, gx, gy


E1, gx1, gy1 = edges(G[0])
E2, gx2, gy2 = edges(G[1])
H_, W_ = E1.shape
# cam2 distance map, with the nearest edge pixel's position (for its brightness-step direction)
dist2, lab2 = cv2.distanceTransformWithLabels((E2 == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
ys2, xs2 = np.nonzero(E2 == 0 if False else E2 > 0)
lab_xy = np.zeros((lab2.max() + 1, 2), np.float32)
# labels of edge pixels are assigned in raster order over the zero pixels of the input
zy, zx = np.nonzero((E2 == 0).astype(np.uint8) == 0)
lab_xy[lab2[zy, zx]] = np.c_[zx, zy]
n2 = np.stack([gx2, gy2], -1); n2 /= np.linalg.norm(n2, axis=-1, keepdims=True) + 1e-9

# --- runs: trace cam1's edge pixels, each pixel used once, cut into ~10 px runs ---
cs, _ = cv2.findContours(E1, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
seen = np.zeros_like(E1, bool)
runs, RC = [], []   # RC: which traced curve each run came from
for ci_, c in enumerate(cs):
    pts = c.reshape(-1, 2)
    cur = []
    for x, y in pts:
        if seen[y, x]:
            if len(cur) >= 3: runs.append(np.array(cur)); RC.append(ci_)
            cur = []
            continue
        seen[y, x] = True
        cur.append((x, y))
        if len(cur) == 10:
            runs.append(np.array(cur)); RC.append(ci_); cur = []
    if len(cur) >= 3:
        runs.append(np.array(cur)); RC.append(ci_)
n_px = sum(len(r) for r in runs)
# --- corners: where a traced curve turns by more than 30 degrees ---
corners = []
for c in cs:
    if len(c) < 8: continue
    p = cv2.approxPolyDP(c, 1.5, False).reshape(-1, 2).astype(float)
    for a, b, d in zip(p[:-2], p[1:-1], p[2:]):
        u, v = b - a, d - b
        if np.linalg.norm(u) < 3 or np.linalg.norm(v) < 3: continue
        ang = np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
        if ang > 30: corners.append(b)
C1 = np.array(corners).reshape(-1, 2)
keep = []
for q in C1:
    if all(np.linalg.norm(q - r) >= 3 for r in keep): keep.append(q)
C1 = np.array(keep).reshape(-1, 2)
cs2, _ = cv2.findContours(E2, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
corners2 = []
for c in cs2:
    if len(c) < 8: continue
    p = cv2.approxPolyDP(c, 1.5, False).reshape(-1, 2).astype(float)
    for a, b, d in zip(p[:-2], p[1:-1], p[2:]):
        u, v = b - a, d - b
        if np.linalg.norm(u) < 3 or np.linalg.norm(v) < 3: continue
        if np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))) > 30: corners2.append(b)
C2 = np.array(corners2).reshape(-1, 2)
keep = []
for q in C2:
    if all(np.linalg.norm(q - r) >= 3 for r in keep): keep.append(q)
C2 = np.array(keep).reshape(-1, 2)
print(f"edge pixels: cam1 {int((E1 > 0).sum())}, cam2 {int((E2 > 0).sum())}; cam1 traced into {len(runs)} runs ({n_px} px); "
      f"corners: cam1 {len(C1)}, cam2 {len(C2)}")

# brightness-step direction at each cam1 run pixel
P1 = np.concatenate(runs).astype(np.float32)
RID = np.concatenate([np.full(len(r), i) for i, r in enumerate(runs)])
N1 = np.stack([gx1[P1[:, 1].astype(int), P1[:, 0].astype(int)], gy1[P1[:, 1].astype(int), P1[:, 0].astype(int)]], 1)
N1 /= np.linalg.norm(N1, axis=1, keepdims=True) + 1e-9


def warp(H, P):
    q = np.c_[P, np.ones(len(P))] @ H.T
    return q[:, :2] / q[:, 2:3]


def pix_cost(H, P, N):
    """Distance (px, capped) from each warped pixel to the nearest cam2 edge pixel; a full miss
    unless the brightness step across the edge points the same way in both pictures."""
    Q = warp(H, P)
    Qn = warp(H, P + 2.0 * N) - Q
    Qn /= np.linalg.norm(Qn, axis=1, keepdims=True) + 1e-9
    x, y = Q[:, 0], Q[:, 1]
    inside = (x >= 0) & (x <= W_ - 1) & (y >= 0) & (y <= H_ - 1)
    xi, yi = np.clip(np.round(x).astype(int), 0, W_ - 1), np.clip(np.round(y).astype(int), 0, H_ - 1)
    d = cv2.remap(dist2, x.astype(np.float32).reshape(1, -1), y.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR).ravel()
    nb = lab_xy[lab2[yi, xi]].astype(int)
    m2 = n2[nb[:, 1], nb[:, 0]]
    same = (Qn * m2).sum(1) > np.cos(np.radians(30))
    return np.where(inside & same, np.minimum(d, CAP), CAP)


def cam2_of(p):
    w = p[:3]; th = np.linalg.norm(w)
    Kx = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / max(th, 1e-12)
    R = (np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx) @ c2.R
    C = c2.centre + p[3:]
    return Camera(c2.name, c2.K, np.zeros(5), (800, 600), R, -R @ C)


# --- fit cam2's pose: cam1's edge pixels through the floor onto cam2's edge pixels ---
rng = np.random.default_rng(0)
sub = rng.choice(len(P1), min(4000, len(P1)), replace=False)
before = pix_cost(floor_homography(c1, c2), P1[sub], N1[sub])
fit = least_squares(lambda p: pix_cost(floor_homography(c1, cam2_of(p)), P1[sub], N1[sub]), np.zeros(6),
                    loss="soft_l1", f_scale=2.0, diff_step=1e-3)
p = fit.x
C2cam = cam2_of(p)
after = pix_cost(floor_homography(c1, C2cam), P1[sub], N1[sub])
on_floor = after < CAP
sigma = float(np.median(after[on_floor]))
print(f"cam2 pose fitted: turned {np.degrees(np.linalg.norm(p[:3])):.2f} deg, moved {100 * np.linalg.norm(p[3:]):.1f} cm. "
      f"cam1 edge pixels landing within 2 px of a cam2 edge pixel through the floor: {100 * np.mean(before < 2):.0f}% before, "
      f"{100 * np.mean(after < 2):.0f}% after. sigma (median miss of those that land) = {sigma:.2f} px")

# --- sweep every run through heights ---
zs = np.round(np.arange(0, 0.601, 0.01), 2)
COST = np.zeros((len(runs), len(zs)))
cnt = np.bincount(RID, minlength=len(runs))
# A run may also slope: its pixels' heights change linearly along it, z_k = z + s * t_k, with t_k the
# pixel's distance (px) from the run's middle. The steepest real edge is a vertical one, which
# changes height by 1/v cm per px, v = px per cm a vertical line moves in cam1 at that spot; so s is
# swept from -1/v to +1/v in SLOPE_STEPS steps (1 = flat runs only, as before).
SLOPE_STEPS = int(os.environ.get("SLOPE_STEPS", "9"))
T1 = np.concatenate([np.r_[0, np.cumsum(np.linalg.norm(np.diff(r.astype(float), axis=0), axis=1))] for r in runs])
T1 -= np.concatenate([np.full(len(r), np.r_[0, np.cumsum(np.linalg.norm(np.diff(r.astype(float), axis=0), axis=1))][-1] / 2) for r in runs])
R1a, R1b = c1.ray(P1.astype(float)), c1.ray((P1 + 2.0 * N1).astype(float))
_mid = np.array([r[len(r) // 2] for r in runs], float)
_r = c1.ray(_mid); _X = c1.centre + ((0.10 - c1.centre[2]) / _r[:, 2])[:, None] * _r
VPX = np.linalg.norm(c1.project(_X + [0, 0, 0.01])[0] - c1.project(_X)[0], axis=1)   # px per cm, per run
SMAX = (0.01 / VPX)[RID]                                                               # metres per px, per pixel


def pix_cost_z(zk):
    """pix_cost with a height per pixel (cam1 pixel -> its plane -> cam2)."""
    Xa = c1.centre + ((zk - c1.centre[2]) / R1a[:, 2])[:, None] * R1a
    Xb = c1.centre + ((zk - c1.centre[2]) / R1b[:, 2])[:, None] * R1b
    Q, Qb = C2cam.project(Xa)[0], C2cam.project(Xb)[0]
    Qn = Qb - Q; Qn /= np.linalg.norm(Qn, axis=1, keepdims=True) + 1e-9
    x, y = Q[:, 0], Q[:, 1]
    inside = (x >= 0) & (x <= W_ - 1) & (y >= 0) & (y <= H_ - 1)
    xi, yi = np.clip(np.round(x).astype(int), 0, W_ - 1), np.clip(np.round(y).astype(int), 0, H_ - 1)
    d = cv2.remap(dist2, x.astype(np.float32).reshape(1, -1), y.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR).ravel()
    nb = lab_xy[lab2[yi, xi]].astype(int)
    m2 = n2[nb[:, 1], nb[:, 0]]
    same = (Qn * m2).sum(1) > np.cos(np.radians(30))
    return np.where(inside & same, np.minimum(d, CAP), CAP)


SL = np.linspace(-1, 1, SLOPE_STEPS) if SLOPE_STEPS > 1 else np.zeros(1)
# Rooms are mostly horizontal and vertical edges. A sloped run is only tried where the run points the
# way a vertical edge would appear in cam1 at that spot (w), within the run's own direction
# uncertainty: its ends are each known to about sigma px, so over its length L the direction is
# known to atan(2 sigma / L). Then the height changes at the vertical rate, up or down along it.
VERT_ONLY = os.environ.get("SLOPE_MODE", "vertical") == "vertical"
_w = c1.project(_X + [0, 0, 0.01])[0] - c1.project(_X)[0]; _w /= np.linalg.norm(_w, axis=1, keepdims=True)
_u = np.array([r[-1] - r[0] for r in runs], float); _L = np.linalg.norm(_u, axis=1); _u /= _L[:, None] + 1e-9
ALIGNED = np.degrees(np.arccos(np.clip(np.abs((_u * _w).sum(1)), 0, 1))) <= np.degrees(np.arctan(2 * sigma / np.maximum(_L, 1)))
if VERT_ONLY:
    SL = np.array([0.0, -1.0, 1.0])


# Pixels within the blur's reach (3 x 1.5 = 4.5 px) of a turn in the traced curve (a corner, > 30 deg)
# are placed unreliably by Canny's thinning, so they don't count toward a run's miss. A run with no
# pixels left gives no evidence either way (it scores like "not matched", 2 sigma).
CORNER_TRIM = float(os.environ.get("CORNER_TRIM", "0"))   # 4.5 tried: control 81 -> 149, so off
if CORNER_TRIM > 0 and len(C1):
    from scipy.spatial import cKDTree as _KD
    W1 = (_KD(C1).query(P1.astype(float))[0] > CORNER_TRIM).astype(float)
else:
    W1 = np.ones(len(P1))
CNTW = np.bincount(RID, weights=W1, minlength=len(runs))


def sweep():
    C = np.full((len(runs), len(zs)), np.inf); S = np.zeros((len(runs), len(zs)))
    for zi, z in enumerate(zs):
        for f in SL:
            if VERT_ONLY and f != 0:
                c = np.where(CNTW > 0, np.bincount(RID, weights=W1 * pix_cost_z(z + f * SMAX * T1), minlength=len(runs)) / np.maximum(CNTW, 1e-9), 2 * sigma)
                c[~ALIGNED] = np.inf
            else:
                c = np.where(CNTW > 0, np.bincount(RID, weights=W1 * pix_cost_z(z + f * SMAX * T1), minlength=len(runs)) / np.maximum(CNTW, 1e-9), 2 * sigma)
            better = c < C[:, zi]
            C[better, zi] = c[better]; S[better, zi] = f
    return C, S


COST, SLOPE = sweep()
print(f"pixels within {CORNER_TRIM:g} px of a corner, left out of the miss: {int((W1 == 0).sum())} of {len(W1)}; runs with none left: {int((CNTW == 0).sum())}")
print(f"runs pointing like a vertical edge (slope allowed): {ALIGNED.sum()} of {len(runs)}")
LIK = np.exp(-COST ** 2 / (2 * sigma ** 2))
best = np.argmin(COST, 1)
zbest = zs[best]
w = LIK / LIK.sum(1, keepdims=True)
zmean = (w * zs).sum(1)
zsd = np.sqrt((w * (zs - zmean[:, None]) ** 2).sum(1))
seen2 = COST[np.arange(len(runs)), best] <= 2 * sigma
two = np.zeros(len(runs), bool)
for i in np.nonzero(seen2)[0]:
    L = LIK[i]
    peaks = [j for j in range(len(zs)) if L[j] >= L[max(j - 1, 0)] and L[j] >= L[min(j + 1, len(zs) - 1)] and L[j] > 0.5 * L.max()]
    two[i] = any(abs(zs[j] - zbest[i]) > 0.05 for j in peaks)
print(f"runs: {len(runs)}; seen by cam2 (best cost within 2 sigma = {2 * sigma:.1f} px): {seen2.sum()}; "
      f"of those, two separate heights fit about equally: {(seen2 & two).sum()}; one clear height: {(seen2 & ~two).sum()}")
one = seen2 & ~two
print(f"  one clear height: floor 0-2 cm {np.sum(one & (zbest <= .02))}, 3-8 cm {np.sum(one & (zbest > .02) & (zbest <= .08))}, "
      f"8-20 cm {np.sum(one & (zbest > .08) & (zbest <= .2))}, over 20 cm {np.sum(one & (zbest > .2))}; "
      f"uncertainty (1 sd) median {100 * np.median(zsd[one]):.1f} cm, under 3 cm: {np.sum(one & (zsd < .03))}")

# --- corners ---
sc = 1.5 * sigma
CC = np.zeros((len(C1), len(zs))); CJ = np.zeros((len(C1), len(zs)), int)
for zi, z in enumerate(zs):
    Q = warp(floor_homography(c1, C2cam, z), C1)
    D = np.linalg.norm(Q[:, None] - C2[None], axis=2)
    CJ[:, zi] = np.argmin(D, 1); CC[:, zi] = np.minimum(D.min(1), CAP)
CL = np.exp(-CC ** 2 / (2 * sc ** 2))
cb = np.argmin(CC, 1); cz = zs[cb]
cw = CL / CL.sum(1, keepdims=True); czm = (cw * zs).sum(1); czsd = np.sqrt((cw * (zs - czm[:, None]) ** 2).sum(1))
cseen = CC[np.arange(len(C1)), cb] <= 2 * sc
# a corner's height should agree with the runs that pass within 3 px of it
agree = []
for i in np.nonzero(cseen)[0]:
    near = [r for r in np.nonzero(one)[0] if np.min(np.linalg.norm(runs[r] - C1[i], axis=1)) < 3]
    if near:
        agree.append(abs(cz[i] - np.median(zbest[near])) <= max(0.03, 2 * czsd[i]))
print(f"corners: cam1 {len(C1)}; a cam2 corner lands within 2 sigma_corner = {2 * sc:.1f} px at some height: {cseen.sum()}; "
      f"with runs of one clear height through them: {len(agree)}, height agreeing with those runs: {sum(agree)}")


# --- 3D: each run's pixels put on its plane, seen from cam1 ---
def lift(P, z):
    r = c1.ray(P.astype(float)); lam = (z - c1.centre[2]) / r[:, 2]
    return c1.centre + lam[:, None] * r


out3 = dict(runs=[], corners=[], cams=[dict(c=c1.centre.round(3).tolist(), l=c1.R[2].round(3).tolist()),
                                       dict(c=C2cam.centre.round(3).tolist(), l=C2cam.R[2].round(3).tolist())])
for i in np.nonzero(seen2)[0]:
    X = lift(runs[i][[0, len(runs[i]) // 2, -1]], zbest[i])
    out3["runs"].append([*X.ravel().round(3).tolist(), round(float(zbest[i]), 2), round(float(zsd[i]), 3), int(two[i]), round(float(COST[i, best[i]] / sigma), 2)])
for i in np.nonzero(cseen)[0]:
    out3["corners"].append([*lift(C1[i:i + 1], cz[i])[0].round(3).tolist(), round(float(czsd[i]), 3)])
json.dump(out3, open(out.rsplit(".", 1)[0] + ".json", "w"), separators=(",", ":"))

# --- picture: cam1 runs coloured by height | cam2 with cam1's runs warped at their heights ---
def col(z):
    return (255, 140, 40) if z <= .02 else ((60, 220, 60) if z <= .08 else ((0, 200, 255) if z <= .2 else (60, 60, 255)))
S_ = 1.5
v1 = cv2.resize((BGR[0] * .45).astype(np.uint8), None, fx=S_, fy=S_)
v2 = cv2.resize((BGR[1] * .45).astype(np.uint8), None, fx=S_, fy=S_)
v2[cv2.resize(E2, None, fx=S_, fy=S_) > 0] = (150, 150, 150)
for i, r in enumerate(runs):
    if not seen2[i]:
        cv2.polylines(v1, [np.round(r * S_).astype(np.int32)], False, (110, 110, 110), 1)
        continue
    c = (255, 0, 255) if two[i] else col(zbest[i])
    cv2.polylines(v1, [np.round(r * S_).astype(np.int32)], False, c, 2)
    Q = warp(floor_homography(c1, C2cam, zbest[i]), r.astype(float))
    cv2.polylines(v2, [np.round(Q * S_).astype(np.int32)], False, c, 2)
for i in np.nonzero(cseen)[0]:
    cv2.circle(v1, tuple(np.round(C1[i] * S_).astype(int)), 4, (255, 255, 255), 1)
for v, t in ((v1, "cam1: runs coloured by height; grey = not seen by cam2; magenta = two heights fit; circles = corners found in cam2"),
             (v2, "cam2: its edge pixels (grey) and cam1's runs warped in at their heights")):
    cv2.putText(v, t, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
cv2.imwrite(out, np.hstack([v1, np.full((v1.shape[0], 6, 3), 255, np.uint8), v2]), [cv2.IMWRITE_JPEG_QUALITY, 85])

def perp(i):
    """How far run i's middle moves in cam2, per cm of height, across the run (sideways to it):
    only that part changes its distance to a matching edge; motion along the edge is invisible."""
    r = runs[i].astype(float); m = r[len(r) // 2:len(r) // 2 + 1]
    a0, a1 = warp(floor_homography(c1, C2cam, 0), m)[0], warp(floor_homography(c1, C2cam, .10), m)[0]
    q = warp(floor_homography(c1, C2cam, zbest[i]), r[[0, -1]]); d = q[1] - q[0]; d /= np.linalg.norm(d) + 1e-9
    v = (a1 - a0) / 10
    return abs(v[0] * d[1] - v[1] * d[0])


# --- the box: runs whose middle pixel lies in its patch of cam1's picture ---
mid = np.array([r[len(r) // 2] for r in runs])
inbox = (mid[:, 0] >= 425) & (mid[:, 0] <= 540) & (mid[:, 1] >= 305) & (mid[:, 1] <= 385)
print(f"box patch: {inbox.sum()} runs, seen by cam2 {np.sum(inbox & seen2)}, one clear height {np.sum(inbox & one)}, two heights {np.sum(inbox & seen2 & two)}")
for i in np.nonzero(inbox & seen2)[0]:
    alt = ""
    if two[i]:
        L = LIK[i]; far = np.abs(zs - zbest[i]) > 0.05
        alt = f"  also fits at {100 * zs[far][np.argmax(L[far])]:.0f} cm"
    print(f"  run at cam1 ({mid[i][0]},{mid[i][1]}): {100 * zbest[i]:.0f} cm +- {100 * zsd[i]:.1f}, cost {COST[i, best[i]]:.2f} px, "
          f"moves across itself {perp(i):.2f} px per cm{alt}")

# --- control: the same sweep against cam2's edge map shifted by 37 px right and 23 px down.
# Same density and directions of edge pixels, but no true partners: whatever "matches" now is
# chance. This is what the 2-sigma "seen" test and the "one clear height" test have to beat.
E2s = np.roll(np.roll(E2, 37, 1), 23, 0)
gx2, gy2 = np.roll(np.roll(gx2, 37, 1), 23, 0), np.roll(np.roll(gy2, 37, 1), 23, 0)
dist2, lab2 = cv2.distanceTransformWithLabels((E2s == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
lab_xy = np.zeros((lab2.max() + 1, 2), np.float32)
zy, zx = np.nonzero(E2s > 0); lab_xy[lab2[zy, zx]] = np.c_[zx, zy]
n2 = np.stack([gx2, gy2], -1); n2 /= np.linalg.norm(n2, axis=-1, keepdims=True) + 1e-9
CS = np.zeros_like(COST)
CS, _ = sweep()
LS = np.exp(-CS ** 2 / (2 * sigma ** 2)); bs = np.argmin(CS, 1); zbs = zs[bs]
seen_s = CS[np.arange(len(runs)), bs] <= 2 * sigma
two_s = np.zeros(len(runs), bool)
for i in np.nonzero(seen_s)[0]:
    L = LS[i]
    pk = [j for j in range(len(zs)) if L[j] >= L[max(j - 1, 0)] and L[j] >= L[min(j + 1, len(zs) - 1)] and L[j] > 0.5 * L.max()]
    two_s[i] = any(abs(zs[j] - zbs[i]) > 0.05 for j in pk)
ws = LS / LS.sum(1, keepdims=True); zms = (ws * zs).sum(1); zsds = np.sqrt((ws * (zs - zms[:, None]) ** 2).sum(1))
print(f"CONTROL (cam2 edges shifted, no true partners): seen {seen_s.sum()} (real: {seen2.sum()}), one clear height {np.sum(seen_s & ~two_s)} (real: {one.sum()}), "
      f"one clear height with sd < 3 cm {np.sum(seen_s & ~two_s & (zsds < .03))} (real: {np.sum(one & (zsd < .03))})")
for th in (0.5, 1.0, 1.5, 2.0):
    print(f"  best cost <= {th:.1f} sigma ({th * sigma:.2f} px): real {np.sum(COST[np.arange(len(runs)), best] <= th * sigma)}, control {np.sum(CS[np.arange(len(runs)), bs] <= th * sigma)}")
# corners control: cam2's corners shifted the same way
C2s = C2 + [37, 23]
CCs = np.zeros_like(CC)
for zi, z in enumerate(zs):
    Q = warp(floor_homography(c1, C2cam, z), C1)
    CCs[:, zi] = np.minimum(np.linalg.norm(Q[:, None] - C2s[None], axis=2).min(1), CAP)
for th in (0.5, 1.0, 2.0):
    print(f"corners, best distance <= {th:.1f} sigma_corner ({th * sc:.2f} px): real {np.sum(CC.min(1) <= th * sc)}, control {np.sum(CCs.min(1) <= th * sc)}")

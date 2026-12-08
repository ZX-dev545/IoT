import sys
sys.argv = [sys.argv[0], "recordings/20261208_170105", "300", "/dev/null"]
src = open("recordings/edge_checks_20261208/fat_heights.py").read().split("res, amb =")[0]
exec(src)
from hq.parallax import floor_homography
from hq.geometry import fundamental
H = floor_homography(c1, c2)
E1, E2 = FB[0][0], FB[1][0]
L1 = np.linalg.norm(E1[:, 1] - E1[:, 0], axis=1); L2 = np.linalg.norm(E2[:, 1] - E2[:, 0], axis=1)
def warp(P):
    q = np.c_[P, np.ones(len(P))] @ H.T; return q[:, :2] / q[:, 2:]
F = fundamental(c1, c2)
n_pairs = 0; why = {}
for i in np.nonzero(L1 >= 25)[0]:
    w = warp(E1[i]); d = w[1] - w[0]; nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    off = np.abs((E2 - w[0]) @ nrm).max(1)
    ang = np.degrees(np.arccos(np.clip(np.abs(((E2[:, 1] - E2[:, 0]) / L2[:, None]) @ (d / np.linalg.norm(d))), 0, 1)))
    j = np.nonzero((off < 6) & (ang < 5) & (L2 >= 25))[0]
    if not len(j): continue
    n_pairs += 1
    j = j[0]
    X = FE.triangulate(c1, E1[i], c2, E2[j])
    o = np.zeros(1, bool)
    cov = min(JN.cover_batch(F, E1[i:i+1, 0], E1[i:i+1, 1], o, E2[j:j+1, 0], E2[j:j+1, 1], 3.0)[0], JN.cover_batch(F.T, E2[j:j+1, 0], E2[j:j+1, 1], o, E1[i:i+1, 0], E1[i:i+1, 1], 3.0)[0])
    face = None if X is None else FE.same_face(c1, c2, G[0], G[1], X)
    k = "no triangulation (along epipolar)" if X is None else ("cover<0.6" if not cov >= 0.6 else ("not same face" if not face else "ok"))
    why[k] = why.get(k, 0) + 1
    if X is not None and k == "ok": why.setdefault("z_ok", []).append(round(float(X[:, 2].mean()) * 100, 1))
print("cam1 edges >=25 px with a cam2 edge where the floor mapping puts them:", n_pairs, why)
# how far off is the floor mapping? residual from the poses vs the sheet
print("centres", c1.centre.round(2), c2.centre.round(2), "baseline %.2f m" % np.linalg.norm(c1.centre - c2.centre))
angs = []
for i in np.nonzero(L1 >= 25)[0]:
    w = warp(E1[i]); d = w[1] - w[0]; nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    off = np.abs((E2 - w[0]) @ nrm).max(1)
    j = np.nonzero((off < 6) & (L2 >= 25))[0]
    for jj in j[:1]:
        p1, p2 = FE._plane(c1, E1[i]), FE._plane(c2, E2[jj])
        angs.append(np.degrees(np.arccos(np.clip(abs(p1[:3] @ p2[:3]), -1, 1))))
print("plane angles of floor pairs (deg):", np.round(sorted(angs), 1))
rs = {}
for i in np.nonzero(L1 >= 25)[0]:
    w = warp(E1[i]); d = w[1] - w[0]; nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    off = np.abs((E2 - w[0]) @ nrm).max(1)
    ang = np.degrees(np.arccos(np.clip(np.abs(((E2[:, 1] - E2[:, 0]) / L2[:, None]) @ (d / np.linalg.norm(d))), 0, 1)))
    j = np.nonzero((off < 6) & (ang < 5) & (L2 >= 25))[0]
    if not len(j): continue
    j = j[0]; s1, s2 = E1[i], E2[j]
    p1, p2 = FE._plane(c1, s1), FE._plane(c2, s2)
    pa = np.degrees(np.arccos(np.clip(abs(p1[:3] @ p2[:3]), -1, 1)))
    A = FE._hit(c1, s1, p2); B = FE._hit(c2, s2, p1)
    k = f"angle {pa:.1f}" if pa < 4 else ("nan A" if np.isnan(A).any() else ("nan B" if np.isnan(B).any() else "overlap?"))
    if k == "overlap?":
        dd = (A[1] - A[0]) / np.linalg.norm(A[1] - A[0]); ta = np.sort((A - A[0]) @ dd); tb = np.sort((B - A[0]) @ dd)
        k = "no overlap" if min(ta[1], tb[1]) <= max(ta[0], tb[0]) else "fine"
    rs[k] = rs.get(k, 0) + 1
print(rs)

import sys
sys.argv = [sys.argv[0], "recordings/20261208_170105", "300", "/dev/null"]
exec(open("recordings/edge_checks_20261208/fat_heights.py").read().split("res, amb =")[0])
from hq.parallax import floor_homography
H = floor_homography(c1, c2)
E1, E2 = FB[0][0], FB[1][0]
L1 = np.linalg.norm(E1[:, 1] - E1[:, 0], axis=1); L2 = np.linalg.norm(E2[:, 1] - E2[:, 0], axis=1)
warp = lambda P: (lambda q: q[:, :2] / q[:, 2:])(np.c_[P, np.ones(len(P))] @ H.T)
rows = []
for i in np.nonzero(L1 >= 25)[0]:
    w = warp(E1[i]); d = (w[1] - w[0]) / np.linalg.norm(w[1] - w[0]); nrm = np.array([-d[1], d[0]])
    ang = np.degrees(np.arccos(np.clip(np.abs(((E2[:, 1] - E2[:, 0]) / L2[:, None]) @ d), 0, 1)))
    mid2 = E2.mean(1); off = (mid2 - w.mean(0)) @ nrm; along = np.abs((mid2 - w.mean(0)) @ d)
    j = np.nonzero((ang < 4) & (np.abs(off) < 50) & (along < (np.linalg.norm(w[1]-w[0]) + L2) / 2) & (L2 >= 25))[0]
    if len(j):
        k = j[np.argmin(np.abs(off[j]))]
        rows.append((w.mean(0)[0], w.mean(0)[1], off[k] * nrm[0], off[k] * nrm[1], abs(off[k]), len(j)))
r = np.array(rows)
print(len(r), "cam1 edges with a parallel cam2 edge within 50 px of the floor mapping")
print("nearest offset |px|: percentiles 10/25/50/75/90:", np.percentile(r[:, 4], [10, 25, 50, 75, 90]).round(1))
print("candidates per edge median", np.median(r[:, 5]))
h = np.histogram(r[:, 4], bins=[0, 2, 4, 6, 8, 12, 16, 25, 50])[0]; print("histogram 0-2,2-4,4-6,6-8,8-12,12-16,16-25,25-50:", h)

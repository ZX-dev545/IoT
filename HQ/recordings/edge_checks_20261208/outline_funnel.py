"""Where do cam1's outline edges (Canny + polygons) drop out before the wireframe? Tick 300,
same pipeline as warp_match.py (pose fitted, sweep 0-60 cm, 4 px, same face, ambiguity)."""
import sys, re
src = open("recordings/edge_checks_20261208/warp_match.py").read()
sys.argv = [sys.argv[0], "/dev/null", "pose", "face", "outl"]
# keep everything up to the picture; tag cam1 edges by source before the length filter
src = src.replace('''MINL = 15 if OUTL else 20''', '''NOUT1 = len(outlines(G[0])[0]); SRC1 = np.r_[np.ones(NOUT1, bool), np.zeros(len(E1) - NOUT1, bool)]
LEN1 = L1.copy()
MINL = 15 if OUTL else 20
SRC1 = SRC1[L1 >= MINL]''')
src = src.split("# 3D wireframe")[0]
exec(src)
import numpy as np
o = SRC1
Lk = np.linalg.norm(E1[:, 1] - E1[:, 0], axis=1)
ever = np.zeros(len(E1), bool); faced = np.zeros(len(E1), bool)
mids = (E1[:, 0] + E1[:, 1]) / 2
d1 = (E1[:, 1] - E1[:, 0]) / Lk[:, None]
# direction of the epipolar lines in cam1 at each edge: how much can height move it?
from hq.geometry import fundamental
F = fundamental(c1, cam2_of(p))
ep = np.cross(np.c_[mids, np.ones(len(mids))], (F.T @ np.c_[mids, np.ones(len(mids))].T).T * 0 + np.array([0, 0, 1.0]))
for z in zs:
    ii, jj, oo = corr(Hz(p, z), 4.0)
    ever[ii] = True
    for a, b in zip(ii, jj):
        r = c1.ray(E1[a]); lam = (z - c1.centre[2]) / r[:, 2]; X = c1.centre + lam[:, None] * r
        if FE.same_face(c1, cam2_of(p), G[0], G[1], X): faced[a] = True
paired = np.zeros(len(E1), bool); paired[[m[0] for m in match]] = True
ambig = np.zeros(len(E1), bool); ambig[amb] = True
print(f"cam1 outline edges: {NOUT1} traced; {np.sum(LEN1[:NOUT1] >= MINL)} at least {MINL} px long ({NOUT1 - np.sum(LEN1[:NOUT1] >= MINL)} shorter, dropped)")
print(f"  of those: a parallel, overlapping cam2 edge within 4 px at some height 0-60 cm: {np.sum(ever & o)}")
print(f"            and the same brightness step in both pictures: {np.sum(faced & o)}")
print(f"            left ambiguous (another cam2 edge fits as well at a different height): {np.sum(ambig & o)}")
print(f"            paired -> in the wireframe: {np.sum(paired & o)}")
# among those never finding a partner: how vertical are they in 3D? (a vertical edge has no single height)
r0 = c1.ray(E1[:, 0]); r1 = c1.ray(E1[:, 1])
vert = np.abs(np.cross(r0, r1) @ np.array([0, 0, 1.0])) / np.linalg.norm(np.cross(r0, r1), axis=1) < np.sin(np.radians(25))
print(f"  never found a partner: {np.sum(o & ~ever)}, of which could be vertical in the room (their plane nearly contains the vertical): {np.sum(o & ~ever & vert)}")
print(f"  length of outline edges kept: median {np.median(Lk[o]):.0f} px; of those never partnered: {np.median(Lk[o & ~ever]):.0f} px; of paired: {np.median(Lk[o & paired]):.0f} px")

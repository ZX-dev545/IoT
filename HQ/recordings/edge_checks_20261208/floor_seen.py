"""Where do both cameras see the same floor? cam2 is warped into cam1's picture as if everything were
on the floor (z = 0); where the two agree in a 9x9 patch (normalised correlation) and the patch has
texture, both cameras see that bit of floor, so nothing stands in front of it along either sight line.
Agreement threshold: the 99th percentile of the same score with cam2 shifted 37 px right, 23 px down
(the chance control used for edges), so at most 1% of chance agreements pass.
Usage (from HQ/): python recordings/edge_checks_20261208/floor_seen.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blanket_common import *
from hq.parallax import floor_homography
c1, c2 = CAMS
H = floor_homography(c1, c2, 0.0)
G1 = cv2.cvtColor(BGR[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
G2 = cv2.cvtColor(BGR[1], cv2.COLOR_BGR2GRAY).astype(np.float32)
W2 = cv2.warpPerspective(G2, H, (800, 600), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderValue=-1)
valid = cv2.warpPerspective(np.ones_like(G2), H, (800, 600), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) > 0
valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9))) > 0
WIN = 9
def ncc(a, b):
    m = lambda x: cv2.boxFilter(x, -1, (WIN, WIN))
    ma, mb = m(a), m(b); va = m(a * a) - ma ** 2; vb = m(b * b) - mb ** 2
    return (m(a * b) - ma * mb) / np.sqrt(np.maximum(va * vb, 1e-6)), np.sqrt(np.maximum(va, 0)), np.sqrt(np.maximum(vb, 0))
S, s1, s2 = ncc(G1, W2)
Wc = np.roll(np.roll(W2, 37, 1), 23, 0)
Sc, _, _ = ncc(G1, Wc)
# texture: patch spread above the image-noise level. Noise: the median absolute difference between
# neighbouring pixels in an 8-frame average is a robust estimate; require 3x it in both pictures.
noise = 1.4826 * np.median(np.abs(np.diff(G1, axis=1)))
tex = (s1 > 3 * noise) & (s2 > 3 * noise) & valid
thr = np.percentile(Sc[tex], 99)
seen = tex & (S > thr)
print(f"noise {noise:.2f} grey levels; textured & in both views: {tex.mean()*100:.0f}% of cam1; "
      f"agreement threshold (99th pct of control) {thr:.2f}; floor seen by both: {seen.mean()*100:.1f}% of cam1 "
      f"(control would pass {np.mean(tex & (Sc > thr))*100:.1f}%)")
np.save(D + "floor_seen_cam1.npy", seen)
img = (BGR[0] * 0.6).astype(np.uint8); img[seen] = (0.4 * img[seen] + 0.6 * np.array([60, 220, 60])).astype(np.uint8)
cv2.imwrite(D + "floor_seen_300.jpg", img)

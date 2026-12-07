"""Obstacle masks from floor-plane parallax: no empty-floor background needed.

With both cameras' poses, the floor induces a fixed pixel mapping between the two images
(a 3x3 homography, H): for floor points, x_j ~ H x_i with

    H = K_j (R + t n^T / d) K_i^-1

where X_j = R X_i + t maps camera i's coordinates to camera j's, n is the floor's unit
normal in camera i's coordinates and n . X_i = d for floor points. Warp image i through
H and anything ON the floor (scuffs, tape, plates, a printed marker) lands where camera j
sees it; anything ABOVE the floor lands displaced along its epipolar line by about
f * b * height / depth^2 px. So "pixels that don't line up after warping" = not floor.

The mapping from the poses is good to a few px (the marker-based poses have a small scale
error). It is refined on the floor's own texture: warp with the pose mapping, match SIFT
features between the warped image and the other camera, and fit a small correction with
RANSAC (obstacles are outliers). Tested on the real rig: two independent texture methods
agreed to 1.8 px, against 5-6 px for the pose-only mapping.
"""
import cv2
import numpy as np


def floor_homography(ci, cj, z=0.0):
    """Pixel mapping camera i -> camera j for points on the horizontal plane at height z."""
    R = cj.R @ ci.R.T
    t = cj.t - R @ ci.t
    n = ci.R @ np.array([0.0, 0.0, 1.0])              # plane normal in camera i coords
    # a point on the plane, in camera i coords: world (0, 0, z)
    d = n @ (ci.R @ np.array([0.0, 0.0, z]) + ci.t)
    H = cj.K @ (R + np.outer(t, n) / d) @ np.linalg.inv(ci.K)
    return H / H[2, 2]


def overlap_mask(H, size_i, size_j, margin=10):
    """Pixels of camera j that camera i also sees (on the floor), minus a margin where the
    warped image blends into its black border."""
    m = cv2.warpPerspective(np.full((size_i[1], size_i[0]), 255, np.uint8), H, size_j)
    m[[0, -1], :] = 0
    m[:, [0, -1]] = 0
    return cv2.erode(m, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)) > 0


def floor_from_pairs(H0, pi, pj, size_i, gate_px, thr_px=3.0, min_inliers=12):
    """The floor mapping i -> j fitted to matched point pairs (pi in camera i, pj in j), for
    when the cameras see the floor from too different sides for SIFT. The pairs come from
    the placement search (consensus.py: matched corners and the sheet's corners), so they
    lie on any surface; the plane they mostly lie on is taken as the floor ONLY if it maps
    the overlap within gate_px of the pose-based floor H0 (gate = 3 sigma of how far the
    placements' uncertainty can move a floor point in the picture). A box top or a wall
    is further from the predicted floor than that unless the placement is too unsure to
    tell them apart, and then nothing is known anyway. Returns (H, n_inliers) or (H0, 0)."""
    pi, pj = np.asarray(pi, np.float64).reshape(-1, 2), np.asarray(pj, np.float64).reshape(-1, 2)
    if len(pi) < min_inliers:
        return H0, 0
    # only pairs the prediction already puts near each other can be floor
    pred = cv2.perspectiveTransform(pi[:, None], H0)[:, 0]
    near = np.linalg.norm(pred - pj, axis=1) < gate_px
    if near.sum() < min_inliers:
        return H0, 0
    H, inl = cv2.findHomography(pi[near], pj[near], cv2.RANSAC, thr_px)
    n = 0 if inl is None else int(inl.sum())
    if H is None or n < min_inliers:
        return H0, 0
    w, h = size_i
    g = np.float64([[x, y] for x in np.linspace(0, w, 9) for y in np.linspace(0, h, 7)])
    a, b = cv2.perspectiveTransform(g[:, None], H0)[:, 0], cv2.perspectiveTransform(g[:, None], H)[:, 0]
    # compare only where camera i's view lands inside a generous frame around camera j's
    ok = np.isfinite(a).all(1) & (np.abs(a).max(1) < 4 * max(w, h))
    if not ok.any() or np.median(np.linalg.norm(a[ok] - b[ok], axis=1)) > gate_px:
        return H0, 0
    return H / H[2, 2], n


import threading
_tls = threading.local()      # one SIFT per thread (scene.py runs alongside the loop)


def refine_floor_homography(gi, gj, H0, max_shift_px=40, min_inliers=25):
    """Refine the pose-based floor mapping H0 (i -> j) on floor texture.
    gi, gj: grey, undistorted images. Returns (H, n_inliers); H0 unchanged if it fails."""
    _sift = getattr(_tls, 'sift', None)
    if _sift is None:
        _sift = _tls.sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.02)
    size = (gj.shape[1], gj.shape[0])
    valid = cv2.erode(overlap_mask(H0, (gi.shape[1], gi.shape[0]), size).astype(np.uint8) * 255,
                      np.ones((15, 15), np.uint8))
    clahe = cv2.createCLAHE(3.0, (8, 8))
    A = clahe.apply(cv2.warpPerspective(gi, H0, size))
    B = clahe.apply(gj)
    kA, dA = _sift.detectAndCompute(A, valid)
    kB, dB = _sift.detectAndCompute(B, valid)
    if dA is None or dB is None or len(kA) < 8 or len(kB) < 8:
        return H0, 0
    pairs = cv2.BFMatcher().knnMatch(dA, dB, k=2)
    good = [a for a, b in (p for p in pairs if len(p) == 2)
            if a.distance < 0.8 * b.distance
            and np.hypot(*np.subtract(kA[a.queryIdx].pt, kB[a.trainIdx].pt)) < max_shift_px]
    if len(good) < min_inliers:
        return H0, len(good)
    pa = np.float64([kA[g.queryIdx].pt for g in good])
    pb = np.float64([kB[g.trainIdx].pt for g in good])
    Hc, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 2.0)
    n = int(inl.sum()) if inl is not None else 0
    if Hc is None or n < min_inliers:
        return H0, n
    H = Hc @ H0
    return H / H[2, 2], n


def _normalise(g, sigma=6.0):
    """Remove brightness/contrast differences between cameras: local zero-mean, unit-std."""
    g = g.astype(np.float32)
    mu = cv2.GaussianBlur(g, (0, 0), sigma)
    sd = np.sqrt(cv2.GaussianBlur((g - mu) ** 2, (0, 0), sigma)) + 4.0
    return (g - mu) / sd


def residual_map(gi, gj, H, tol_px=2):
    """Per-pixel floor residual in camera j: how badly camera i, warped onto the floor,
    disagrees with j (normalised texture, best over +-tol_px shifts, blurred).
    ~0 where j sees floor, large where it sees something standing up.
    Returns (residual float32, overlap bool, warped i)."""
    size = (gj.shape[1], gj.shape[0])
    over = overlap_mask(H, (gi.shape[1], gi.shape[0]), size)
    wi = cv2.warpPerspective(gi, H, size, flags=cv2.INTER_LINEAR)
    A, B = _normalise(wi), _normalise(gj)
    best = None
    for dy in range(-tol_px, tol_px + 1):
        for dx in range(-tol_px, tol_px + 1):
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            d = np.abs(cv2.warpAffine(A, M, size, borderMode=cv2.BORDER_REPLICATE) - B)
            best = d if best is None else np.minimum(best, d)
    return cv2.GaussianBlur(best, (0, 0), 3.0), over, wi


def parallax_mask(gi, gj, H,tol_px=2, thresh=0.5, tone_grey=None, min_area=150, glare=245,
                  join_px=25):
    """Mask (in camera j) of pixels that are not floor, from camera i warped onto the floor.

    gi, gj: grey undistorted images; H: floor mapping i -> j.
    tol_px: residual misalignment tolerated (refined H is ~2 px); each pixel takes the best
    match over a (2*tol+1)^2 neighbourhood so textured floor doesn't light up at edges.
    Near-saturated pixels (glare, which differs between viewpoints) are ignored.
    Returns (mask uint8 0/255, overlap bool): outside the overlap there's no evidence."""
    best, over, wi = residual_map(gi, gj, H, tol_px)
    m = (best > thresh) & over
    # Optional brightness term (tone_grey = grey levels): finds plain-coloured faces, which
    # have no texture to disagree with. OFF by default: on a glossy floor the same patch
    # looks ~35 grey levels different from two viewpoints (reflections), which flagged
    # 80%+ of the real lab floor. Plain faces are then found by their outline, filled below.
    if tone_grey:
        fi, fj = (cv2.GaussianBlur(x.astype(np.float32), (0, 0), 4.0) for x in (wi, gj))
        sel = over & (wi < glare) & (gj < glare)
        gain = np.median(fj[sel]) / max(np.median(fi[sel]), 1.0) if sel.any() else 1.0
        m |= (np.abs(fi * gain - fj) > tone_grey) & over
    m &= ~((wi >= glare) | (gj >= glare))
    m = m.astype(np.uint8) * 255
    ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ell(5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(15))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    m = (keep[lab] * 255).astype(np.uint8)
    # Plain faces are only found by their outline. A missed pixel carves away real volume,
    # so fill each obstacle: group detections closer than join_px, take each group's convex
    # hull (obstacles here are blocks; a hull only ever over-covers, which is the safe side).
    groups = cv2.dilate(m, ell(join_px))
    n, lab = cv2.connectedComponents(groups)
    filled = np.zeros_like(m)
    for k in range(1, n):
        pts = cv2.findNonZero(((lab == k) & (m > 0)).astype(np.uint8))
        if pts is not None:
            cv2.fillConvexPoly(filled, cv2.convexHull(pts), 255)
    return cv2.dilate(filled, ell(7)), over


class FloorParallax:
    """Keeps a refined floor mapping per camera pair and produces a mask per camera.
    The mapping is recomputed from the poses whenever they change, and re-refined on
    texture every `refine_every` s (cheap: ~100 ms)."""

    def __init__(self, refine_every=10.0, log=print):
        self.H = {}               # (i, j) -> refined H
        self.version = None
        self.t_refined = 0.0
        self.refine_every = refine_every
        self.log = log

    def masks(self, cams, grays, idx, version, now):
        """idx: indices of cameras with trustworthy poses. Returns one mask per camera
        (None for cameras not in idx)."""
        out = [None] * len(cams)
        if len(idx) < 2:
            return out
        stale = version != self.version or now - self.t_refined > self.refine_every
        for a in idx:
            others = [b for b in idx if b != a]
            acc = np.zeros(grays[a].shape, np.uint8)
            seen = np.zeros(grays[a].shape, bool)
            for b in others:
                key = (b, a)                               # camera b warped into camera a
                if stale or key not in self.H:
                    H0 = floor_homography(cams[b], cams[a])
                    H, n = refine_floor_homography(grays[b], grays[a], H0)
                    if version != self.version:
                        self.log(f"[parallax] floor mapping {cams[b].name}->{cams[a].name}: "
                                 f"{'refined on ' + str(n) + ' texture matches' if n else 'from poses only'}")
                    self.H[key] = H
                m, over = parallax_mask(grays[b], grays[a], self.H[key])
                acc |= m
                seen |= over
            # no evidence outside every overlap: mark it "not floor" so it never carves
            acc[~seen] = 255
            out[a] = acc
        if stale:
            self.version, self.t_refined = version, now
        return out

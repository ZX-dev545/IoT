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


def floor_from_pairs(H0, pi, pj, size_i, gate_px, thr_px=3.0, min_inliers=12, info=None, size_j=None):
    """The floor mapping i -> j fitted to matched point pairs (pi in camera i, pj in j), for
    when the cameras see the floor from too different sides for SIFT. The pairs come from
    the placement search (consensus.py: matched corners and the sheet's corners), so they
    lie on any surface; the plane they mostly lie on is taken as the floor ONLY if it maps
    the overlap within gate_px of the pose-based floor H0 (gate = 3 sigma of how far the
    placements' uncertainty can move a floor point in the picture). A box top or a wall
    is further from the predicted floor than that unless the placement is too unsure to
    tell them apart, and then nothing is known anyway. Returns (H, n_inliers, inlier points
    in camera j) or (H0, 0, empty). info (a dict), if given, gets why it gave up and the
    numbers behind it."""
    info = {} if info is None else info
    pi, pj = np.asarray(pi, np.float64).reshape(-1, 2), np.asarray(pj, np.float64).reshape(-1, 2)
    none = np.zeros((0, 2))
    info.update(gate_px=round(float(gate_px), 1))
    if len(pi) < min_inliers:
        info["why"] = f"{len(pi)} pairs offered, {min_inliers} needed"
        return H0, 0, none
    # only pairs the prediction already puts near each other can be floor
    pred = cv2.perspectiveTransform(pi[:, None], H0)[:, 0]
    off = np.linalg.norm(pred - pj, axis=1)
    near = off < gate_px
    info.update(near=int(near.sum()), off_med_px=round(float(np.median(off)), 1))
    if near.sum() < min_inliers:
        info["why"] = f"{int(near.sum())} pairs within {gate_px:.0f} px of the predicted floor, {min_inliers} needed"
        return H0, 0, none
    H, inl = cv2.findHomography(pi[near], pj[near], cv2.RANSAC, thr_px)
    n = 0 if inl is None else int(inl.sum())
    info["ransac"] = n
    if H is None or n < min_inliers:
        info["why"] = f"RANSAC found {n} agreeing pairs, {min_inliers} needed"
        return H0, 0, none
    w, h = size_i
    wj, hj = size_j or size_i
    g = np.float64([[x, y] for x in np.linspace(0, w, 17) for y in np.linspace(0, h, 13)])
    a, b = cv2.perspectiveTransform(g[:, None], H0)[:, 0], cv2.perspectiveTransform(g[:, None], H)[:, 0]
    d = np.linalg.norm(a - b, axis=1)
    fin = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    # compare only on the floor both cameras see (camera i's view landing inside camera j's
    # frame): that is where the mapping is used. Comparing over all of camera i's view, out
    # to 4x camera j's frame, extrapolated the two planes far past what either camera sees
    # and rejected good fits (7 Dec 2026, 05:18 replay: 66 agreeing pairs, 218-245 px apart
    # over the whole view, gate 282-410 px; "0 of 70 inliers" once the gate fell below that)
    inside = fin & (a[:, 0] >= 0) & (a[:, 0] <= wj) & (a[:, 1] >= 0) & (a[:, 1] <= hj)
    wide = fin & (np.abs(a).max(1) < 4 * max(w, h))
    info["plane_off_wide_px"] = round(float(np.median(d[wide])), 1) if wide.any() else None
    ok = inside if inside.sum() >= 8 else wide
    dev = float(np.median(d[ok])) if ok.any() else float("inf")
    info["plane_off_px"] = round(dev, 1)
    if dev > gate_px:
        info["why"] = f"the plane the {n} pairs lie on is {dev:.0f} px from the predicted floor (gate {gate_px:.0f} px)"
        return H0, 0, none
    return H / H[2, 2], n, pj[near][inl.ravel() > 0]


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


def _refine_on_surface(gi, gj, H0, region, over, max_shift_px, iters, trace):
    """refine_floor_direct on one flat patch (the sheet): an affine correction at full scale
    (a whole homography is poorly fixed by one small patch: ECC diverged to NaN), aligning
    the edge pictures inside the patch only. Judged by the residual inside the patch."""
    size = (gj.shape[1], gj.shape[0])
    judge = over & region
    if judge.sum() < 400:
        return H0, dict(ok=False, why="surface too small")
    r0 = residual_map(gi, gj, H0)[0]
    med0 = float(np.median(r0[judge]))
    A = cv2.GaussianBlur(_edges(cv2.warpPerspective(gi, H0, size, flags=cv2.INTER_LINEAR)), (0, 0), 1.0)
    B = cv2.GaussianBlur(_edges(gj), (0, 0), 1.0)
    W = np.eye(2, 3, dtype=np.float32)
    try:
        _, W = cv2.findTransformECC(B, A, W, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6),
                                    judge.astype(np.uint8), 1)
    except cv2.error as e:
        return H0, dict(ok=False, why=f"ECC failed: {e.err[:80]}", med0=round(med0, 3))
    C = np.linalg.inv(np.r_[W, [[0, 0, 1]]].astype(np.float64))     # a(W x) ~ b(x)  ->  correction
    H = C @ H0
    H /= H[2, 2]
    if trace is not None:
        trace.append((0, 1.0, H))
    ys, xs = np.nonzero(judge)
    box = np.float64([[xs.min(), ys.min()], [xs.max(), ys.min()], [xs.max(), ys.max()], [xs.min(), ys.max()]])
    moved = float(np.linalg.norm(cv2.perspectiveTransform(box[:, None], C)[:, 0] - box, axis=1).max())
    med = float(np.median(residual_map(gi, gj, H)[0][judge]))
    info = dict(moved_px=round(moved, 1), med0=round(med0, 3), med=round(med, 3))
    if moved > max_shift_px or med >= med0:
        return H0, dict(info, ok=False, why="moved too far" if moved > max_shift_px else "no better")
    return H, dict(info, ok=True)


def _edges(g):
    """Edge strength of a contrast-normalised picture: smoother to align than raw texture
    (wider capture range for ECC), and the same from both viewpoints up to scale."""
    n = _normalise(g)
    gx, gy = cv2.Sobel(n, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(n, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def refine_floor_direct(gi, gj, H0, max_shift_px=40.0, scales=(0.125, 0.25, 0.5), iters=80, floor_tau=0.3,
                        trace=None, region=None):
    """Refine the floor mapping H0 (i -> j) by aligning the pictures themselves (direct,
    dense: no features to match), for views too different for SIFT. ECC on contrast-
    normalised pictures, coarse to fine, solving for a correcting homography in camera j.
    After the first pass, pixels that still disagree (things standing up) are masked out
    and it runs again, so only the floor pulls. Accepted only if the correction moves no
    corner of the overlap more than max_shift_px (the placements' uncertainty) and the
    floor then agrees better (lower median residual). Returns (H, info).
    trace: a list to append (round, scale, H after that level) to, for showing the steps.
    region: bool mask in camera j of a surface known to be flat on the floor (the sheet):
    align on that alone, one round, and judge by the residual there. The rest of the
    picture is then free to disagree: that is what not-floor looks like."""
    size = (gj.shape[1], gj.shape[0])
    over = overlap_mask(H0, (gi.shape[1], gi.shape[0]), size)
    if region is not None:
        return _refine_on_surface(gi, gj, H0, region, over, max_shift_px, iters, trace)
    if over.sum() < 0.05 * over.size:
        return H0, dict(ok=False, why="little overlap")
    r0, _, _ = residual_map(gi, gj, H0)
    med0 = float(np.median(r0[over]))
    B = _edges(gj)
    A = _edges(cv2.warpPerspective(gi, H0, size, flags=cv2.INTER_LINEAR))
    C = np.eye(3, dtype=np.float32)                 # correction, in camera j's pixels
    # floor only from the start: the floor has little texture of its own, so the strongest
    # edges are the objects' outlines, and an unmasked first pass locks onto them (7 Dec 2026:
    # it slid 100-250 px to line up the box tops instead of the floor)
    mask = over & (r0 < floor_tau) if region is None else over & region
    judge = over if region is None else over & region
    med0 = float(np.median(r0[judge])) if judge.any() else med0
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5)
    try:
        for rnd in range(2):
            for sc in scales + (1.0,) if (rnd or region is not None) else scales:
                S = np.diag([sc, sc, 1.0]).astype(np.float32)
                blur = lambda x: cv2.GaussianBlur(cv2.resize(x, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA),
                                                  (0, 0), 1.5)
                a, b = blur(A), blur(B)
                m = cv2.resize(mask.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
                # ECC maps template (b) coords to input (a) coords: a(W x) ~ b(x)
                W = (S @ np.linalg.inv(C) @ np.linalg.inv(S)).astype(np.float32)
                _, W = cv2.findTransformECC(b, a, W, cv2.MOTION_HOMOGRAPHY, crit, m, 1)
                C = np.linalg.inv(np.linalg.inv(S) @ W @ S).astype(np.float32)
                C /= C[2, 2]
                if trace is not None:
                    trace.append((rnd, sc, (C.astype(np.float64) @ H0) / (C @ H0)[2, 2]))
            if region is not None:
                break
            if rnd == 0:            # mask out what isn't floor under this alignment
                r1, _, _ = residual_map(gi, gj, C @ H0)
                mask = over & (r1 < floor_tau)
                if mask.sum() < 0.03 * mask.size:
                    break
    except cv2.error as e:
        return H0, dict(ok=False, why=f"ECC failed: {e.err[:80]}", med0=med0)
    H = C.astype(np.float64) @ H0
    H /= H[2, 2]
    ys, xs = np.nonzero(over)
    box = np.float64([[xs.min(), ys.min()], [xs.max(), ys.min()], [xs.max(), ys.max()], [xs.min(), ys.max()]])
    moved = float(np.linalg.norm(cv2.perspectiveTransform(box[:, None], C.astype(np.float64))[:, 0] - box, axis=1).max())
    r, _, _ = residual_map(gi, gj, H)
    med = float(np.median(r[judge]))
    info = dict(moved_px=round(moved, 1), med0=round(med0, 3), med=round(med, 3))
    if moved > max_shift_px or med >= med0:
        return H0, dict(info, ok=False, why="moved too far" if moved > max_shift_px else "no better")
    return H, dict(info, ok=True)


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

"""Self-calibration: where are the cameras, from what they see? No calibration step.

Inputs: one undistorted frame per camera and each lens's K (intrinsics, one-off per lens).
Output: likely camera poses, with how sure we are, in a floor frame (z up, z = 0 floor).

1. "Down" per camera, from one frame. Rooms are built from three perpendicular directions
   (walls, floor boards, door frames, furniture). Every straight edge in the image points
   at one of three vanishing directions; with K known, those are 3D directions in the
   camera frame. One of them is vertical. That gives the camera's tilt and roll.
   Which of the three is vertical is kept as up to three hypotheses (the camera must look
   at least slightly down, and see some floor); step 3 decides.
2. Top-down floor view per camera. Knowing "down", the image is warped onto the floor
   plane as seen from straight above, in units of that camera's height (unknown so far).
   Floor texture now looks the same from both cameras, apart from a rotation, a shift and
   a scale (the ratio of the two heights): perspective is gone.
3. Align the two floor views: search rotation and scale on a grid, shift by masked
   normalised cross-correlation (FFT). The best alignment gives camera 2's yaw, its
   position relative to camera 1, and the ratio of the heights. Objects standing up
   (furniture, boxes) don't align and just lower the score.
4. Scale: anything metric. The robot's marker (side s, at height hm) seen in one frame by
   either camera gives that camera's height: in the top-down view (unit height) the marker
   side measures s / (h - hm). No stops needed.
5. Uncertainty from the data: a correlation r over N_eff independent samples has standard
   error (1 - r^2) / sqrt(N_eff); every alignment within 2 standard errors of the best is
   a likely pose. N_eff = overlap area / texture correlation area (measured from the floor
   view itself). Two separate clusters of likely poses = an ambiguity, reported as such.
"""
import cv2
import numpy as np
from scipy import fft as sfft

from . import cornerfilters as cf


# ----------------------------------------------------------------------------- 1. down
def line_normals(segs, K):
    """Each image segment -> unit normal of the plane through the camera centre and the
    segment (camera frame), and its length in pixels."""
    Ki = np.linalg.inv(K)
    a = np.c_[segs[:, 0], np.ones(len(segs))] @ Ki.T
    b = np.c_[segs[:, 1], np.ones(len(segs))] @ Ki.T
    n = np.cross(a, b)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return n, np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)


def _support(n, w, d, tol):
    return (np.abs(n @ d) < tol) * w


def _refine(n, w, d, tol):
    m = np.abs(n @ d) < tol
    if m.sum() < 2:
        return d
    M = (n[m] * w[m, None]).T @ n[m]
    e = np.linalg.eigh(M)[1][:, 0]
    return e * np.sign(e @ d)


def manhattan(gray, K, min_len=20, tol_deg=1.0, iters=3000, seed=0):
    """Three perpendicular scene directions (rows, camera frame) and the total edge length
    (px) supporting each."""
    segs = cf.segments(gray, min_len)
    if len(segs) < 6:
        return None, None
    n, w = line_normals(segs, K)
    tol = np.sin(np.radians(tol_deg))
    rng = np.random.default_rng(seed)
    p = rng.choice(len(n), size=(iters, 2), p=w / w.sum())
    D = np.cross(n[p[:, 0]], n[p[:, 1]])
    ok = np.linalg.norm(D, axis=1) > 1e-6
    D = D[ok] / np.linalg.norm(D[ok], axis=1, keepdims=True)
    S = ((np.abs(n @ D.T) < tol) * w[:, None]).sum(0)
    d1 = _refine(n, w, D[np.argmax(S)], tol)
    # second direction: perpendicular to d1 and lying in some segment's plane
    out = np.abs(n @ d1) >= tol
    D2 = np.cross(n[out], d1)
    ok = np.linalg.norm(D2, axis=1) > 1e-6
    D2 = D2[ok] / np.linalg.norm(D2[ok], axis=1, keepdims=True)
    S2 = ((np.abs(n @ D2.T) < tol) * w[:, None]).sum(0)
    d2 = D2[np.argmax(S2)]
    d2 = _refine(n, w, d2, tol)
    # back to an exact orthonormal triad
    U, _, Vt = np.linalg.svd(np.stack([d1, d2, np.cross(d1, d2)]))
    T = U @ Vt
    sup = np.array([_support(n, w, d, tol).sum() for d in T])
    return T, sup


def down_hypotheses(T, size, K, min_floor=0.15):
    """Candidate 'down' directions (camera frame) from a Manhattan triad: the camera must
    look at least slightly down and see some floor. Returns list of (down, floor fraction)."""
    w, h = size
    uu, vv = np.meshgrid(np.linspace(0, w, 20), np.linspace(0, h, 15))
    rays = np.c_[uu.ravel(), vv.ravel(), np.ones(uu.size)] @ np.linalg.inv(K).T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    out = []
    for d in T:
        for g in (d, -d):
            if g[2] <= 0:                      # optical axis must point below the horizon
                continue
            frac = float((rays @ g > np.sin(np.radians(5))).mean())
            if frac >= min_floor:
                out.append((g, frac))
    return out


def marker_down(corners, K, side):
    """'Down' (camera frame) from the robot marker, which lies flat: both solutions of the
    planar pose (IPPE), as unit vectors."""
    obj = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * side / 2
    n, rvecs, _, _ = cv2.solvePnPGeneric(obj, corners.astype(np.float64), K, None,
                                         flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return [-cv2.Rodrigues(r)[0][:, 2] for r in rvecs[:n]]


def pick_down(H, md, max_deg=15.0):
    """'Down' hypotheses from the flat marker, sharpened by the room's edges. A small marker
    has two plausible tilts (the two IPPE solutions); both are kept and the floor alignment
    decides. Each is replaced by the edge direction within max_deg of it, if any (edges are
    the more precise), else kept as the marker gives it (marked by floor fraction None)."""
    out = []
    for d in md:
        near = [h for h in H if h[0] @ d > np.cos(np.radians(max_deg))]
        cand = max(near, key=lambda h: h[0] @ d) if near else (d, None)
        if all(cand[0] @ o[0] < np.cos(np.radians(3)) for o in out):
            out.append(cand)
    return out


def cam_from_floor(down):
    """Rotation camera <- floor frame (z up), with the floor frame's x along the camera's
    forward direction projected onto the floor."""
    ez = -down
    f = np.array([0, 0, 1.0])
    ex = f - (f @ ez) * ez
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    return np.stack([ex, ey, ez], 1)


# ----------------------------------------------------------------------------- 2. floor view
def plan_homography(K, R, res, half):
    """Image <- top-down floor view. Camera at height 1 above the view centre; the view is
    (2*half*res) px square, `res` px per unit of camera height."""
    A = np.array([[1 / res, 0, -half], [0, 1 / res, -half], [0, 0, 1.0]])
    return K @ np.c_[R[:, 0], R[:, 1], -R[:, 2]] @ A


def plan_view(gray, K, R, res, half, mask=None):
    """Top-down floor view of an undistorted grey image, locally normalised (zero mean,
    unit SD over ~0.1 camera heights), and its valid mask."""
    n = int(round(2 * half * res))
    H = plan_homography(K, R, res, half)
    P = cv2.warpPerspective(gray.astype(np.float32), H, (n, n),
                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    # one-pixel blur: pixel noise would otherwise count as independent texture samples and
    # make the alignment look more certain than it is
    P = cv2.GaussianBlur(P, (0, 0), 1.0)
    valid = np.full(gray.shape, 255, np.uint8) if mask is None else mask.astype(np.uint8)
    M = cv2.warpPerspective(valid, H, (n, n), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    jj, ii = np.meshgrid(np.arange(n), np.arange(n))
    z = H[2, 0] * jj + H[2, 1] * ii + H[2, 2]
    k = max(3, int(round(0.1 * res)) | 1)
    mu = cv2.blur(P, (k, k))
    sd = np.sqrt(np.maximum(cv2.blur(P * P, (k, k)) - mu * mu, 0))
    m = (M > 0) & (z > 0)
    m = cv2.erode(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    noise = 1.0                                             # grey levels; floor of the SD
    Pn = np.where(m, (P - mu) / np.maximum(sd, noise), 0).astype(np.float32)
    return np.clip(Pn, -3, 3), m


# ----------------------------------------------------------------------------- 3. alignment
class _Fixed:
    """FFT terms of the fixed floor view for masked NCC (Padfield 2012)."""

    def __init__(self, f, m):
        self.shape = f.shape
        n = f.shape[0]
        self.N = sfft.next_fast_len(2 * n, real=True)
        fm = f * m
        self.F = [sfft.rfft2(x, (self.N, self.N), workers=-1) for x in (m.astype(np.float32), fm, fm * f)]


def _irfft(X, shape):
    return sfft.irfft2(X, shape, workers=-1)


def masked_ncc(fx, g, mg, min_overlap):
    """NCC of fixed view against moving view g for every shift. Returns (ncc, overlap)."""
    N = fx.N
    gm = g * mg
    G = [np.conj(sfft.rfft2(x, (N, N), workers=-1)) for x in (mg.astype(np.float32), gm, gm * g)]
    M1, F1, F2 = fx.F
    n = _irfft(M1 * G[0], (N, N))
    sf = _irfft(F1 * G[0], (N, N))
    sg = _irfft(M1 * G[1], (N, N))
    sff = _irfft(F2 * G[0], (N, N))
    sgg = _irfft(M1 * G[2], (N, N))
    sfg = _irfft(F1 * G[1], (N, N))
    n = np.round(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        num = sfg - sf * sg / n
        den = np.sqrt(np.maximum(sff - sf * sf / n, 0) * np.maximum(sgg - sg * sg / n, 0))
        r = num / den
    r[(n < min_overlap) | ~np.isfinite(r)] = -1
    return r, n


def _moving(g, mg, theta, s):
    n = g.shape[0]
    c = (n - 1) / 2
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]) * s
    M = np.c_[R, np.array([c, c]) - R @ [c, c]]
    gw = cv2.warpAffine(g, M, (n, n), flags=cv2.INTER_LINEAR)
    mw = cv2.warpAffine(mg.astype(np.uint8), M, (n, n), flags=cv2.INTER_NEAREST) > 0
    mw = cv2.erode(mw.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return gw * mw, mw


def corr_area(f, m):
    """Pixels over which the floor texture is correlated with itself (autocorrelation
    above 0.5): one 'independent sample' of texture."""
    fx = _Fixed(f, m)
    r, _ = masked_ncc(fx, f, m, min_overlap=m.sum() // 2)
    return max(1, int((r > 0.5).sum()))


def significance(r, n, A):
    """How unlikely a correlation r is by chance over n overlapping pixels with texture
    correlation area A: Fisher z times sqrt(independent samples - 3). Ranking by this
    instead of r stops small, lucky overlaps from winning."""
    neff = np.maximum(n / A - 3, 0)
    return np.arctanh(np.clip(r, -0.999, 0.999)) * np.sqrt(neff)


def align(f, mf, g, mg, thetas, scales, min_overlap, A):
    """Grid over rotation and scale, every shift by FFT. Returns array of rows
    (r, theta, scale, dx, dy, overlap, significance) for the most significant shift of
    each (theta, scale)."""
    fx = _Fixed(f, mf)
    N = fx.N
    rows = []
    for th in thetas:
        for s in scales:
            gw, mw = _moving(g, mg, th, s)
            if mw.sum() < min_overlap:
                continue
            r, n = masked_ncc(fx, gw, mw, min_overlap)
            z = significance(r, n, A)
            k = np.argmax(z)
            i, j = np.unravel_index(k, r.shape)
            dy = i if i < N // 2 else i - N
            dx = j if j < N // 2 else j - N
            rows.append((r[i, j], th, s, dx, dy, n[i, j], z[i, j]))
    return np.array(rows)


# ----------------------------------------------------------------------------- 4. scale
def height_from_marker(corners, K, R, side, hm):
    """Camera height (m) from the robot marker's corners (4,2) in an undistorted image,
    given 'down' (R = camera <- floor frame). In the unit-height floor view the marker,
    which sits at hm, measures side / (h - hm)."""
    rays = np.c_[corners, np.ones(4)] @ np.linalg.inv(K).T @ R      # floor-frame directions
    p = rays[:, :2] / -rays[:, 2:3]
    L = np.linalg.norm(p - np.roll(p, 1, 0), axis=1).mean()
    return hm + side / L, p


# ----------------------------------------------------------------------------- all together
def solve(grays, Ks, marker=None, res=(40, 60), half=3.0, masks=(None, None), log=print):
    """Likely poses of two cameras from one frame each.

    grays: two undistorted grey images; Ks: their K matrices; marker: dict(corners=[(4,2) or
    None per camera], side=m, height=m) or None (then lengths are in units of camera 1's
    height); masks: per-image uint8 (nonzero = usable, e.g. robot removed) or None.
    Returns dict with best: dict(R1, C1, R2, C2, ...) (camera <- world rotations, centres),
    likely: spread of the likely set, ambiguous: bool, hypotheses: list of tried 'down' pairs."""
    hyp = []
    for k, (g, K) in enumerate(zip(grays, Ks)):
        T, sup = manhattan(g, K)
        if T is None:
            raise RuntimeError(f"camera {k + 1}: not enough straight edges to find 'down'")
        H = down_hypotheses(T, g.shape[::-1], K)
        if marker is not None and marker["corners"][k] is not None:
            n0 = len(H)
            H = pick_down(H, marker_down(marker["corners"][k], K, marker["side"]))
            tilts = ", ".join(f"{np.degrees(np.arcsin(h[0][2])):.0f} deg ({'marker' if h[1] is None else 'edges'})" for h in H)
            log(f"camera {k + 1}: 'down' hypotheses from the marker, {n0} edge candidates: tilt {tilts}")
        log(f"camera {k + 1}: edge directions supported by {np.round(sup).astype(int).tolist()} px of edges; "
            f"{len(H)} candidate 'down' directions")
        hyp.append(H)
    r0, r1 = res
    best = None
    # heights from the marker under each camera's first 'down' candidate: if both cameras
    # see it, their ratio narrows the scale search (the alignment still decides)
    ratio = None
    if marker is not None and all(c is not None for c in marker["corners"]) and all(hyp):
        hh = [height_from_marker(c, K, cam_from_floor(H[0][0]), marker["side"], marker["height"])[0]
              for c, K, H in zip(marker["corners"], Ks, hyp)]
        ratio = hh[1] / hh[0]
        log(f"marker: camera heights about {hh[0]:.2f} m and {hh[1]:.2f} m, ratio {ratio:.2f}")
    tried = []
    scales = (np.exp(np.linspace(np.log(0.4), np.log(2.5), 15)) if ratio is None
              else ratio * np.exp(np.linspace(-0.15, 0.15, 5)))
    thetas = np.radians(np.arange(0, 360, 4))
    for a, (g1, _) in enumerate(hyp[0]):
        for b, (g2, _) in enumerate(hyp[1]):
            R1, R2 = cam_from_floor(g1), cam_from_floor(g2)
            f, mf = plan_view(grays[0], Ks[0], R1, r0, half, masks[0])
            g, mg = plan_view(grays[1], Ks[1], R2, r0, half, masks[1])
            A = corr_area(f, mf)
            min_ov = 13 * A                    # at least 10 independent samples
            rows = align(f, mf, g, mg, thetas, scales, min_ov, A)
            if not len(rows):
                continue
            k = np.argmax(rows[:, 6])
            tried.append(dict(a=a, b=b, score=float(rows[k, 6]), rows=rows, R1=R1, R2=R2, A=A))
            log(f"  down pair ({a},{b}): best coarse NCC {rows[k, 0]:.3f} (significance {rows[k, 6]:.0f}) at rotation "
                f"{np.degrees(rows[k, 1]):.0f} deg, height ratio {rows[k, 2]:.2f}")
    if not tried:
        raise RuntimeError("no overlap between the two floor views under any hypothesis")
    tried.sort(key=lambda t: -t["score"])
    # ---- fine: around each of the best few coarse results, at higher resolution; the best
    # fine score decides between 'down' hypotheses (coarse views blur the texture away)
    for t in tried[:3]:
        k = np.argmax(t["rows"][:, 6])
        th0, s0 = t["rows"][k, 1:3]
        f, mf = plan_view(grays[0], Ks[0], t["R1"], r1, half, masks[0])
        g, mg = plan_view(grays[1], Ks[1], t["R2"], r1, half, masks[1])
        A = corr_area(f, mf)
        min_ov = 13 * A                    # at least 10 independent samples
        th_f = th0 + np.radians(np.arange(-4, 4.01, 1.0))
        s_f = s0 * np.exp(np.linspace(-0.08, 0.08, 5))
        fine = align(f, mf, g, mg, th_f, s_f, min_ov, A)
        t.update(fine=fine, fA=A, views=(f, mf, g, mg), fscore=float(fine[:, 6].max()) if len(fine) else -1)
        log(f"  down pair ({t['a']},{t['b']}) at full resolution: significance {t['fscore']:.0f}")
    tried = sorted(tried[:3], key=lambda t: -t["fscore"]) + tried[3:]
    top = tried[0]
    R1, R2 = top["R1"], top["R2"]
    fine, A = top["fine"], top["fA"]
    f, mf, g, mg = top["views"]
    k = np.argmax(fine[:, 6])
    rb, th, s, dx, dy, nov, zb = fine[k]
    neff = nov / A
    se = (1 - rb ** 2) / np.sqrt(max(neff - 3, 1))          # standard error of r, for reporting
    zse = 1 / np.sqrt(max(neff - 3, 1))                       # standard error of atanh(r)
    zr = lambda rows: np.arctanh(np.clip(rows[:, 0], -0.999, 0.999))
    like = fine[zr(fine) >= np.arctanh(rb) - 2 * zse]
    # ambiguity: a clearly different pose (coarse search) that is about as significant
    cr = top["rows"]
    far = (np.abs(np.angle(np.exp(1j * (cr[:, 1] - th)))) > np.radians(15)) | (np.abs(np.log(cr[:, 2] / s)) > 0.2)
    rival = cr[far & (cr[:, 6] >= cr[:, 6].max() - 2)]
    other_down = [t for t in tried[1:3] if t["fscore"] >= zb - 2]
    # ---- metric: floor frame of camera 1 (origin under camera 1, x = its forward)
    h1 = 1.0
    hs = []
    if marker is not None:
        for kk, (c, R) in enumerate(zip(marker["corners"], (R1, R2))):
            if c is not None:
                hk, _ = height_from_marker(c, Ks[kk], R, marker["side"], marker["height"])
                hs.append(hk if kk == 0 else hk / s)
                log(f"camera {kk + 1} height from the marker: {hk:.3f} m")
        if hs:
            h1 = float(np.mean(hs))
    h2 = h1 * s
    t_units = np.array([dx, dy]) / r1
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    C1 = np.array([0, 0, h1])
    C2 = np.array([*(h1 * t_units), h2])
    Rc1 = R1                                     # camera <- world (= camera 1's floor frame)
    Rc2 = R2 @ Rz.T
    spread = dict(rot_deg=float(np.degrees(np.ptp(like[:, 1]))),
                  scale=float(np.ptp(like[:, 2])),
                  pos_m=float(h1 * np.ptp(np.linalg.norm(like[:, 3:5] - [dx, dy], axis=1)) / r1) if len(like) > 1 else 0.0)
    return dict(best=dict(R1=Rc1, C1=C1, R2=Rc2, C2=C2, ncc=float(rb), theta=float(th), ratio=float(s),
                          heights_from_marker=hs, se=float(se), neff=float(neff)),
                likely=dict(n=len(like), **spread),
                ambiguous=bool(len(rival) or other_down),
                rivals=len(rival), other_down=len(other_down),
                views=dict(f=f, mf=mf, g=g, mg=mg, res=r1, half=half, theta=th, s=s, dx=dx, dy=dy))


def overlay(views):
    """Red/cyan picture of the two aligned floor views (camera 1 red, camera 2 cyan)."""
    f, mf, g, mg = views["f"], views["mf"], views["g"], views["mg"]
    gw, mw = _moving(g, mg, views["theta"], views["s"])
    M = np.float32([[1, 0, views["dx"]], [0, 1, views["dy"]]])
    n = f.shape[0]
    gw = cv2.warpAffine(gw, M, (n, n))
    mw = cv2.warpAffine(mw.astype(np.uint8), M, (n, n)) > 0
    to8 = lambda x, m: np.where(m, np.clip(128 + 40 * x, 0, 255), 0).astype(np.uint8)
    out = np.zeros((n, n, 3), np.uint8)
    out[..., 2] = to8(f, mf)
    out[..., 1] = to8(gw, mw)
    out[..., 0] = to8(gw, mw)
    return out

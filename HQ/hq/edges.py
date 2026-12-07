"""Line-segment detection and two-view matching under the epipolar constraint."""
import numpy as np
import cv2

from scipy.optimize import linear_sum_assignment

from .geometry import fundamental, triangulate_segment

_lsd = None


def detect_segments(gray, mask=None, min_len_px=25):
    """LSD segments (N,2,2). If mask is given, keep segments whose midpoint is on it."""
    global _lsd
    if _lsd is None:
        _lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = _lsd.detect(gray)[0]
    if lines is None:
        return np.zeros((0, 2, 2))
    segs = lines.reshape(-1, 2, 2)
    segs = segs[np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1) >= min_len_px]
    if mask is not None and len(segs):
        mid = segs.mean(axis=1).round().astype(int)
        h, w = mask.shape
        mid[:, 0] = mid[:, 0].clip(0, w - 1)
        mid[:, 1] = mid[:, 1].clip(0, h - 1)
        segs = segs[mask[mid[:, 1], mid[:, 0]] > 0]
    return segs


def side_colours(img, segs, offset_px=4, n=9):
    """Mean colour of thin strips either side of each segment: (N, 2, C)."""
    img = img if img.ndim == 3 else img[:, :, None]
    h, w = img.shape[:2]
    out = np.zeros((len(segs), 2, img.shape[2]))
    t = np.linspace(0.15, 0.85, n)
    for k, (a, b) in enumerate(segs):
        d = b - a
        nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        base = a + np.outer(t, d)
        for side, sgn in enumerate((1, -1)):
            p = (base + sgn * offset_px * nrm).round().astype(int)
            p[:, 0] = p[:, 0].clip(0, w - 1)
            p[:, 1] = p[:, 1].clip(0, h - 1)
            out[k, side] = img[p[:, 1], p[:, 0]].mean(0)
    return out


def _colour_distance(c1, c2):
    """Best single-side colour agreement.

    An edge that is a silhouette in one view has background on one side, and
    side order flips with segment direction, so only require that SOME face
    bordering the edge looks the same in both views.
    """
    return min(np.abs(a - b).mean() for a in c1 for b in c2)


def _band_interval(F, s1, s2):
    """Exact fraction of s2 lying between the epipolar lines of s1's endpoints."""
    la, lb = F @ [*s1[0], 1.0], F @ [*s1[1], 1.0]
    p0, p1 = np.array([*s2[0], 1.0]), np.array([*s2[1], 1.0])
    # signed distances are linear in t along s2: d(t) = d0 + t (d1 - d0)
    a0, a1, b0, b1 = p0 @ la, p1 @ la, p0 @ lb, p1 @ lb
    # inside band <=> d_a(t) * d_b(t) <= 0; quadratic in t, roots where either is zero
    roots = [0.0, 1.0]
    for d0, d1 in ((a0, a1), (b0, b1)):
        if d0 != d1:
            r = d0 / (d0 - d1)
            if 0 < r < 1:
                roots.append(r)
    roots.sort()
    frac = 0.0
    for lo, hi in zip(roots[:-1], roots[1:]):
        m = 0.5 * (lo + hi)
        if (a0 + m * (a1 - a0)) * (b0 + m * (b1 - b0)) <= 0:
            frac += hi - lo
    return frac


def match_and_triangulate(c1, segs1, c2, segs2, region_lo, region_hi,
                          cols1=None, cols2=None, max_colour_diff=25.0,
                          min_overlap=0.6, ambiguity=0.85, min_len_m=0.03, return_pairs=False):
    """Greedy one-to-one matching; returns list of (A, B) 3D segments (with return_pairs: list
    of (i, j, (A, B)), i and j indexing segs1 and segs2).

    Two views give only the epipolar constraint geometrically (any two rays meet
    inside both silhouettes), so candidate pairs are also scored on the colours
    either side of the edge, which match across views for matte surfaces.
    """
    if len(segs1) == 0 or len(segs2) == 0:
        return []
    F12 = fundamental(c1, c2)
    F21 = F12.T
    lo, hi = np.asarray(region_lo) - 0.02, np.asarray(region_hi) + 0.02

    n1, n2 = len(segs1), len(segs2)
    score = np.zeros((n1, n2))
    seg3d = {}
    for i, s1 in enumerate(segs1):
        for j, s2 in enumerate(segs2):
            sc = min(_band_interval(F12, s1, s2), _band_interval(F21, s2, s1))
            if sc < min_overlap:
                continue
            if cols1 is not None:
                cd = _colour_distance(cols1[i], cols2[j])
                if cd > max_colour_diff:
                    continue
                sc *= 1.0 - cd / (2 * max_colour_diff)
            seg3 = triangulate_segment(c1, s1, c2, s2)
            if seg3 is None:
                continue
            A, B = seg3
            if not (np.all(A >= lo) and np.all(A <= hi) and np.all(B >= lo) and np.all(B <= hi)):
                continue
            if np.linalg.norm(B - A) < min_len_m:
                continue
            score[i, j] = sc
            seg3d[i, j] = seg3

    # Global one-to-one assignment maximising total score.
    rows, cols = linear_sum_assignment(-score)
    out = []
    for i, j in zip(rows, cols):
        if score[i, j] <= 0:
            continue
        # Reject if this segment has a near-equal alternative in either direction.
        alt = max(np.max(np.delete(score[i], j), initial=0), np.max(np.delete(score[:, j], i), initial=0))
        if alt >= ambiguity * score[i, j]:
            continue
        out.append((int(i), int(j), seg3d[i, j]) if return_pairs else seg3d[i, j])
    return out

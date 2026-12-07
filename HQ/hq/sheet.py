"""Find the A4 ChArUco sheet lying in the scene, without decoding its markers.

At the fixed cameras' distance (~2 m, 800x600) each marker bit is about one pixel, so the
markers can't be read (6 Dec 2026: cam1 decoded none, cam2 a few, some of them false IDs).
The sheet's layout is known, though, and its black squares are big and dark. So instead
of reading markers, the whole known pattern is fitted:

1. Dark quadrilaterals: adaptive threshold at a few window sizes, contours with 4 convex
   vertices. (On the print the black squares don't touch: a thin white gap separates
   them, so each one is its own quad with four sharp corners; there are no X-junctions.)
2. Hypotheses: each quad that has similar quads round it (part of a pattern) is put on each
   black square of the sheet in each of 4 rotations, then grown: the other black squares
   it predicts are paired with the quads found there and the homography refitted.
3. Choice: hypotheses explaining the most squares are scored by correlating the whole
   rendered sheet (markers included, blurred to the camera's scale) with the image. The
   blurred markers aren't readable but still differ between orientations, which makes the
   choice decisive (both cameras picked the same orientation independently).
4. Dense refinement (ECC) against the rendered sheet, kept only if the correlation rises.

Output: every visible black-square corner (pixels) with its position on the sheet (m), and
the corners' scatter about the fit (px), which the bundle adjustment uses as their noise.
"""
import itertools

import cv2
import numpy as np

PPM = 4.0          # template px per mm
MARGIN = 8.0       # mm of white paper rendered round the squares


class SheetModel:
    def __init__(self, board):
        self.board = board
        sx, sy = board.getChessboardSize()
        self.sq = board.getSquareLength() * 1000.0        # mm
        w, h = int(round(sx * self.sq * PPM)), int(round(sy * self.sq * PPM))
        img = board.generateImage((w, h), marginSize=0, borderBits=1)
        m = int(MARGIN * PPM)
        self.T = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)
        self.black = []
        for j in range(sy):
            for i in range(sx):
                cx, cy = self.lp((i + 0.06, j + 0.06))   # near a corner: outside any marker
                if self.T[int(cy), int(cx)] < 128:
                    self.black.append([(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)])  # TL TR BR BL
        self._pyr = {}

    def lp(self, ij):
        """Template pixel of sheet lattice point (i, j)."""
        return np.array([(ij[0] * self.sq + MARGIN) * PPM, (ij[1] * self.sq + MARGIN) * PPM])

    def square_px(self, b, H):
        return cv2.perspectiveTransform(np.float32([[self.lp(ij) for ij in b]]), H).reshape(4, 2)

    # ------------------------------------------------------------------ scoring
    def plausible(self, H):
        """The sheet maps to a convex quad, and its corners' local scales differ by under 4x:
        a flat sheet seen in perspective, not a sliver."""
        h, w = self.T.shape
        pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        q = cv2.perspectiveTransform(pts[None], H).reshape(4, 2)
        if not np.isfinite(q).all():
            return False
        cr = [float((q[(k + 1) % 4] - q[k])[0] * (q[(k + 2) % 4] - q[(k + 1) % 4])[1] -
                    (q[(k + 1) % 4] - q[k])[1] * (q[(k + 2) % 4] - q[(k + 1) % 4])[0]) for k in range(4)]
        if not (all(c > 0 for c in cr) or all(c < 0 for c in cr)):
            return False
        J = []
        for x, y in pts:
            d = H[2] @ [x, y, 1]
            u, v = H[0] @ [x, y, 1] / d, H[1] @ [x, y, 1] / d
            A = np.array([[H[0, 0] - H[2, 0] * u, H[0, 1] - H[2, 1] * u],
                          [H[1, 0] - H[2, 0] * v, H[1, 1] - H[2, 1] * v]]) / d
            J.append(abs(np.linalg.det(A)))
        return min(J) > 0 and max(J) / min(J) < 4.0

    def score(self, g, H):
        """Normalised correlation of image g with the sheet mapped by H (template px -> image
        px), over the sheet's bounding box, with the template pre-shrunk to ~2 px per image px."""
        if not self.plausible(H):
            return -1.0
        s = np.sqrt(abs(np.linalg.det(H[:2, :2] / H[2, 2])))
        f = float(np.clip(2 ** np.round(np.log2(2 * s)), 1 / 64, 1))
        if f not in self._pyr:
            Ts = cv2.resize(self.T, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            self._pyr[f] = (cv2.GaussianBlur(Ts, (0, 0), 1.0), np.full(Ts.shape, 255, np.uint8))
        Ts, ones = self._pyr[f]
        h, w = self.T.shape
        q = cv2.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), H).reshape(4, 2)
        x0, y0 = np.floor(q.min(0)).astype(int) - 2
        x1, y1 = np.ceil(q.max(0)).astype(int) + 2
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, g.shape[1]), min(y1, g.shape[0])
        if x1 - x0 < 8 or y1 - y0 < 8:
            return -1.0
        Hc = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ H @ np.diag([1 / f, 1 / f, 1.0])
        warped = cv2.warpPerspective(Ts, Hc, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR).astype(np.float32)
        mask = cv2.warpPerspective(ones, Hc, (x1 - x0, y1 - y0), flags=cv2.INTER_NEAREST)
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
        if mask.sum() < 200:
            return -1.0
        a, b = g[y0:y1, x0:x1][mask].astype(np.float32), warped[mask]
        a, b = a - a.mean(), b - b.mean()
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    def ecc(self, g, H, sc0):
        """Dense refinement against the rendered sheet; kept only if the correlation rises."""
        s = np.sqrt(abs(np.linalg.det(H[:2, :2] / H[2, 2])))
        f = min(1.0, 2.0 * s)
        Ts = cv2.GaussianBlur(cv2.resize(self.T, None, fx=f, fy=f, interpolation=cv2.INTER_AREA),
                              (0, 0), 1.0).astype(np.float32)
        D = np.diag([f, f, 1.0])
        Hs = H @ np.linalg.inv(D)
        Hs = (Hs / Hs[2, 2]).astype(np.float32)
        try:
            _, Hs = cv2.findTransformECC(Ts, cv2.GaussianBlur(g, (0, 0), 0.7).astype(np.float32), Hs,
                                         cv2.MOTION_HOMOGRAPHY,
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7), None, 1)
        except cv2.error:
            return H, sc0
        Hc = Hs.astype(np.float64) @ D
        sc = self.score(g, Hc)
        return (Hc, sc) if sc > sc0 else (H, sc0)

    # ------------------------------------------------------------------ detection
    @staticmethod
    def quads(g):
        out = []
        for bs in (7, 11, 15, 21):
            th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, bs, 5)
            cs, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            for c in cs:
                a = cv2.contourArea(c)
                if a < 10:
                    continue
                ap = cv2.approxPolyDP(c, 0.12 * cv2.arcLength(c, True), True).reshape(-1, 2)
                if len(ap) != 4 or not cv2.isContourConvex(ap):
                    continue
                qa = cv2.contourArea(ap.astype(np.float32))
                if qa < 10 or a / qa < 0.75:
                    continue
                q = ap.astype(np.float32)
                d1, d2 = q[1] - q[0], q[2] - q[1]
                if d1[0] * d2[1] - d1[1] * d2[0] < 0:
                    q = q[::-1].copy()
                out.append(q)
        keep = []
        for q in sorted(out, key=lambda q: -cv2.contourArea(q)):
            c = q.mean(0)
            if all(np.linalg.norm(c - k.mean(0)) > 0.3 * np.sqrt(cv2.contourArea(k)) for k in keep):
                keep.append(q)
        return keep

    def _assoc(self, H, Q, cq, side):
        pairs = []
        for b in self.black:
            pb = self.square_px(b, H)
            c, sd = pb.mean(0), np.sqrt(max(cv2.contourArea(pb), 1.0))
            d = np.linalg.norm(cq - c, axis=1)
            k = int(np.argmin(d)) if len(d) else -1
            if k >= 0 and d[k] < 0.35 * sd and 0.5 < side[k] / sd < 1.6:
                q = min((np.roll(Q[k], r, 0) for r in range(4)), key=lambda q: np.abs(q - pb).sum())
                pairs.append((b, q))
        return pairs

    def _refit(self, pairs):
        src = np.float32([self.lp(ij) for b, _ in pairs for ij in b])
        dst = np.float32([v for _, q in pairs for v in q])
        if len(pairs) >= 3:
            H, _ = cv2.findHomography(src, dst, 0)
            return H
        A, _ = cv2.estimateAffine2D(src, dst)
        return None if A is None else np.vstack([A, [0, 0, 1]])

    def _grow(self, H, Q, cq, side, pairs=()):
        pairs = list(pairs)
        for it in range(4):
            if H is None:
                break
            new = self._assoc(H, Q, cq, side)
            if it > 0 and len(new) <= len(pairs):
                break
            pairs = new
            H = self._refit(pairs) if pairs else None
        return H, pairs

    def fit(self, g, prev=None):
        """Fit the sheet to grey image g. prev: an earlier result to start from (fast path).
        Returns dict(H, ncc, margin, px (n,2), obj (n,2) metres on the sheet, ij, sigma_px,
        n_squares) or None."""
        Q = self.quads(g)
        if not Q:
            return None
        side = np.array([np.sqrt(cv2.contourArea(q)) for q in Q])
        cq = np.array([q.mean(0) for q in Q])
        if prev is not None:                         # the sheet is probably where it was
            sc = self.score(g, prev["H"])
            if sc >= 0.9 * prev["ncc"]:
                return self._finish(g, prev["H"], sc, prev.get("margin", 0.0), Q, cq, side)
        pat = [k for k in range(len(Q)) if sum(1 for m in range(len(Q)) if m != k and
                np.linalg.norm(cq[m] - cq[k]) < 3 * side[k] and 0.5 < side[m] / side[k] < 2) >= 2]
        cands = []
        for k, b, rot in itertools.product(pat, self.black, range(4)):
            pairs = [(b, np.roll(Q[k], rot, 0))]
            H, pairs = self._grow(self._refit(pairs), Q, cq, side, pairs)
            if H is not None and len(pairs) >= 3:
                cands.append((len(pairs), H))
        if not cands:
            return None
        cands.sort(key=lambda c: -c[0])
        top = [c for c in cands if c[0] >= cands[0][0] - 1][:40]
        scored = sorted(((self.score(g, H), H) for _, H in top), key=lambda x: -x[0])
        sc, H = scored[0]
        if sc <= 0:
            return None
        return self._finish(g, H, sc, None, Q, cq, side)

    def _finish(self, g, H, sc, margin, Q, cq, side):
        H, sc = self.ecc(g, H, sc)
        # How decisive the orientation is: the 7x5 squares look the same turned 180 degrees;
        # only the (unreadable, blurred) markers tell the two apart. Refit the turned sheet
        # too and keep it as the alternative, for the joint fit to accept or reject.
        h, w = self.T.shape
        Ha, sa = self.ecc(g, H @ np.array([[-1, 0, w], [0, -1, h], [0, 0, 1.0]]), -1.0)
        if margin is None:
            margin = sc - sa
        # A square counts as seen if it is darker than its surround by at least half the
        # squares' typical contrast (one hidden behind a box isn't).
        rows = []
        for b in self.black:
            pb = self.square_px(b, H)
            c = pb.mean(0)
            m_in = np.zeros(g.shape, np.uint8)
            cv2.fillConvexPoly(m_in, np.int32(np.round((pb - c) * 0.6 + c)), 1)
            m_out = np.zeros(g.shape, np.uint8)
            cv2.fillConvexPoly(m_out, np.int32(np.round((pb - c) * 1.25 + c)), 1)
            cv2.fillConvexPoly(m_out, np.int32(np.round(pb)), 0)
            if m_in.sum() == 0 or m_out.sum() == 0:
                continue
            rows.append((b, pb, float(g[m_out > 0].mean() - g[m_in > 0].mean())))
        if not rows:
            return None
        con = np.median([r[2] for r in rows])
        seen = [(b, pb) for b, pb, c in rows if c > 0.5 * con]
        if len(seen) < 2:
            return None
        # corner noise: scatter of the detected quads' corners about the fitted sheet
        pairs = self._assoc(H, Q, cq, side)
        if pairs:
            d = np.concatenate([np.linalg.norm(q - self.square_px(b, H), axis=1) for b, q in pairs])
            sigma = float(np.sqrt(np.mean(d ** 2) / 2))
        else:
            sigma = 1.0
        ij = np.array([c for b, _ in seen for c in b], float)
        px = np.float32([v for _, pb in seen for v in pb])
        sx, sy = self.board.getChessboardSize()
        quad = cv2.perspectiveTransform(np.float32([[self.lp(c) for c in ((0, 0), (sx, 0), (sx, sy), (0, sy))]]),
                                        H).reshape(4, 2)                    # the squares' outline, for display
        px_alt = cv2.perspectiveTransform(np.float32([[self.lp(c) for c in ij]]), Ha).reshape(-1, 2)
        return dict(H=H, ncc=sc, margin=float(margin), px=px, obj=ij * self.sq / 1000.0, ij=ij,
                    sigma_px=max(sigma, 0.3), n_squares=len(seen), H_alt=Ha, ncc_alt=sa, px_alt=px_alt, quad=quad)

"""Pinhole camera model and two-view line/point triangulation.

All functions assume frames have already been undistorted (see Camera.undistort),
so the camera is a pure pinhole: x ~ K [R | t] X.
"""
import numpy as np
import cv2


class Camera:
    def __init__(self, name, K, dist, size, R=None, t=None):
        self.name = name
        self.K = np.asarray(K, float)
        self.dist = np.asarray(dist, float).ravel()
        self.size = tuple(size)                      # (w, h)
        self.R = np.eye(3) if R is None else np.asarray(R, float)
        self.t = np.zeros(3) if t is None else np.asarray(t, float).ravel()
        # Undistortion keeps K as the new camera matrix, so K stays valid afterwards.
        self._maps = cv2.initUndistortRectifyMap(self.K, self.dist, None, self.K,
                                                 self.size, cv2.CV_16SC2)

    # --- pose ---
    @property
    def P(self):
        return self.K @ np.hstack([self.R, self.t[:, None]])

    @property
    def centre(self):
        return -self.R.T @ self.t

    def undistort(self, img):
        return cv2.remap(img, *self._maps, cv2.INTER_LINEAR)

    def project(self, X):
        """World points (N,3) -> pixels (N,2) and depth (N,)."""
        Xc = (self.R @ np.atleast_2d(X).T).T + self.t
        uv = (self.K @ Xc.T).T
        return uv[:, :2] / uv[:, 2:3], Xc[:, 2]

    def ray(self, uv):
        """Pixels (N,2) -> unit ray directions in world frame (N,3)."""
        uv1 = np.hstack([np.atleast_2d(uv), np.ones((len(np.atleast_2d(uv)), 1))])
        d = (self.R.T @ np.linalg.solve(self.K, uv1.T)).T
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def line_plane(self, a, b):
        """Image segment endpoints -> back-projected plane (4,) through the camera centre."""
        l = np.cross([*a, 1.0], [*b, 1.0])
        p = self.P.T @ l
        return p / np.linalg.norm(p[:3])

    def to_dict(self):
        return dict(name=self.name, K=self.K.tolist(), dist=self.dist.tolist(),
                    size=list(self.size), R=self.R.tolist(), t=self.t.tolist())

    @classmethod
    def from_dict(cls, d):
        return cls(d["name"], d["K"], d["dist"], d["size"], d.get("R"), d.get("t"))


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def fundamental(c1, c2):
    """F such that x2^T F x1 = 0."""
    R = c2.R @ c1.R.T
    t = c2.t - R @ c1.t
    return np.linalg.inv(c2.K).T @ skew(t) @ R @ np.linalg.inv(c1.K)


def triangulate_points(c1, uv1, c2, uv2):
    X = cv2.triangulatePoints(c1.P, c2.P, np.asarray(uv1, float).T, np.asarray(uv2, float).T)
    return (X[:3] / X[3]).T


def closest_on_line(x0, d, origin, ray):
    """Parameter s on line x0 + s d closest to the ray origin + u ray."""
    w = x0 - origin
    a, b, c = d @ d, d @ ray, ray @ ray
    den = a * c - b * b
    if abs(den) < 1e-12:
        return None
    return (b * (ray @ w) - c * (d @ w)) / den


def triangulate_segment(c1, s1, c2, s2, min_plane_angle_deg=12.0):
    """Recover a 3D segment from matched image segments s1=(a1,b1), s2=(a2,b2).

    Primary method: intersect the two back-projected planes (no endpoint
    correspondence needed). If the planes are near-parallel (edge lies close to
    an epipolar plane), fall back to triangulating endpoints, pairing them by
    whichever ordering puts both points in front of both cameras with least
    reprojection error.
    Returns (A, B) world endpoints or None.
    """
    p1, p2 = c1.line_plane(*s1), c2.line_plane(*s2)
    n1, n2 = p1[:3], p2[:3]
    d = np.cross(n1, n2)
    sin_angle = np.linalg.norm(d)

    if sin_angle > np.sin(np.radians(min_plane_angle_deg)):
        d /= sin_angle
        x0 = np.linalg.lstsq(np.stack([n1, n2]), -np.array([p1[3], p2[3]]), rcond=None)[0]
        # Each view bounds the infinite line by its endpoint rays; keep the overlap.
        spans = []
        for cam, (a, b) in ((c1, s1), (c2, s2)):
            rays = cam.ray(np.array([a, b]))
            ss = [closest_on_line(x0, d, cam.centre, r) for r in rays]
            if None in ss:
                return None
            spans.append(sorted(ss))
        lo, hi = max(spans[0][0], spans[1][0]), min(spans[0][1], spans[1][1])
        if hi - lo <= 0:
            return None
        return x0 + lo * d, x0 + hi * d

    # Degenerate: plane-plane intersection is ill-conditioned. Use endpoints.
    best = None
    for pair in ((s2[0], s2[1]), (s2[1], s2[0])):
        X = triangulate_points(c1, np.array(s1), c2, np.array(pair))
        err, ok = 0.0, True
        for cam, obs in ((c1, s1), (c2, pair)):
            uv, z = cam.project(X)
            ok &= bool(np.all(z > 0))
            err += np.linalg.norm(uv - np.array(obs), axis=1).sum()
        if ok and (best is None or err < best[0]):
            best = (err, X)
    return None if best is None else (best[1][0], best[1][1])


def wide_blur(img, sigma):
    """cv2.GaussianBlur(img, (0, 0), sigma), computed on a reduced copy when the kernel is wide.

    A blur by tens of pixels (pose uncertainty in pixels, 7 Dec 2026: 69 px) leaves nothing
    finer than a few pixels, so shrinking by f ~ sigma/8 first loses next to nothing; the
    shrink's own box average (variance f^2/12) is taken off the blur, and the picture is
    padded to whole blocks so the scales line up. On 800x600 at 69 px: 80 ms to 1-3 ms,
    within 0.03 of the full blur (0.01 away from the edges); the live loop had spent about
    18 s in 90 on these blurs."""
    f = int(sigma // 8)
    if f < 2:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    sw, sh = -(-w // f), -(-h // f)
    pad = cv2.copyMakeBorder(img, 0, sh * f - h, 0, sw * f - w, cv2.BORDER_REFLECT_101)
    small = cv2.resize(pad, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), np.sqrt(max(sigma ** 2 - f ** 2 / 12.0, 1.0)) / f)
    return cv2.resize(small, (sw * f, sh * f), interpolation=cv2.INTER_LINEAR)[:h, :w]

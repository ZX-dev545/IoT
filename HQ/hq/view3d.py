"""A 3D map window drawn with OpenCV (no browser): the same map as the web viewer.

Left-drag orbits, the wheel zooms, a double-click resets the view. The ground is the
top-down map image (camera pictures on the floor, fog, robot outline, path), warped into
the view; on top: the map's corner points with their uncertainty rings, the obstacle
hulls, the edges between matched points, the robot's box, the cameras, the ToF beam and the goal.
"""
import cv2
import numpy as np

WIN = "3D map (drag: orbit, wheel: zoom, double-click: reset, q: quit)"


class View3D:
    def __init__(self, size=(900, 640)):
        self.W, self.H = size
        self.f = 0.9 * self.W
        self.reset()
        self.drag = None
        self.opened = False

    def reset(self):
        self.az, self.el, self.dist = np.radians(-60), np.radians(40), None

    def _mouse(self, ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.drag = (x, y, self.az, self.el)
        elif ev == cv2.EVENT_LBUTTONUP:
            self.drag = None
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag is not None:
            x0, y0, az, el = self.drag
            self.az = az - (x - x0) * 0.01
            self.el = float(np.clip(el + (y - y0) * 0.01, np.radians(5), np.radians(89)))
        elif ev == cv2.EVENT_MOUSEWHEEL and self.dist is not None:
            self.dist *= 0.9 if flags > 0 else 1.1
        elif ev == cv2.EVENT_LBUTTONDBLCLK:
            self.reset()

    def _camera(self, target):
        ca, sa, ce, se = np.cos(self.az), np.sin(self.az), np.cos(self.el), np.sin(self.el)
        eye = target + self.dist * np.array([ce * ca, ce * sa, se])
        fwd = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd])
        return R, -R @ eye

    def render(self, lo, hi, ground=None, ground_res=None, points=(), meshes=(), robot=None,
               body=None, cams=(), beam=None, goal=None, lines=(), tof_cells=(), changes=()):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        target = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0])
        if self.dist is None:
            self.dist = 1.6 * max(hi[0] - lo[0], hi[1] - lo[1])
        R, t = self._camera(target)
        K = np.array([[self.f, 0, self.W / 2], [0, self.f, self.H / 2], [0, 0, 1.0]])
        img = np.full((self.H, self.W, 3), 22, np.uint8)

        def proj(X):
            X = np.atleast_2d(np.asarray(X, float))
            Xc = X @ R.T + t
            z = Xc[:, 2]
            uv = (Xc @ K.T)[:, :2] / np.maximum(z, 1e-6)[:, None]
            return uv, z

        def line(a, b, col, w=1):
            (ua, ub), (za, zb) = proj([a, b])
            if za > 0.05 and zb > 0.05:
                cv2.line(img, tuple(np.int32(ua)), tuple(np.int32(ub)), col, w, cv2.LINE_AA)

        # ground: the top-down map image, warped onto z = 0
        if ground is not None:
            gh, gw = ground.shape[:2]
            G = np.array([[ground_res, 0, lo[0] + ground_res / 2],
                          [0, -ground_res, hi[1] - ground_res / 2], [0, 0, 1.0]])
            corners = [(lo[0], lo[1], 0), (hi[0], lo[1], 0), (hi[0], hi[1], 0), (lo[0], hi[1], 0)]
            if (proj(corners)[1] > 0.05).all():
                Hm = K @ np.c_[R[:, 0], R[:, 1], t] @ G
                warped = cv2.warpPerspective(ground, Hm, (self.W, self.H), flags=cv2.INTER_LINEAR)
                m = cv2.warpPerspective(np.full((gh, gw), 255, np.uint8), Hm, (self.W, self.H)) > 0
                img[m] = warped[m]
        # region box and a 0.5 m grid outline
        x0, y0, z0 = lo[0], lo[1], 0.0
        x1, y1, z1 = hi[0], hi[1], hi[2]
        box = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for k in range(4):
            a, b = box[k], box[(k + 1) % 4]
            line((*a, z0), (*b, z0), (90, 100, 110))
            line((*a, z1), (*b, z1), (60, 66, 74))
            line((*a, z0), (*a, z1), (60, 66, 74))
        line((0, 0, 0), (0.2, 0, 0), (60, 60, 230), 2)
        line((0, 0, 0), (0, 0.2, 0), (60, 200, 60), 2)
        line((0, 0, 0), (0, 0, 0.2), (230, 120, 60), 2)
        # obstacle hulls
        for v, f in meshes:
            v = np.asarray(v)
            done = set()
            for tri in f:
                for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                    e = (min(a, b), max(a, b))
                    if e not in done:
                        done.add(e)
                        line(v[a], v[b], (255, 140, 79), 1)
        # edges between matched points (consensus.py)
        for a, b in lines:
            line(a, b, (255, 230, 120), 2)
        # cameras: frustum 0.3 m long
        for c in cams:
            C = np.asarray(c["centre"])
            Rc, Kc = np.asarray(c["R"]), np.asarray(c["K"])
            w, h = c["size"]
            ends = []
            for u, v_ in ((0, 0), (w, 0), (w, h), (0, h)):
                d = Rc.T @ np.array([(u - Kc[0, 2]) / Kc[0, 0], (v_ - Kc[1, 2]) / Kc[1, 1], 1.0])
                ends.append(C + 0.3 * d / np.linalg.norm(d))
            for k in range(4):
                line(C, ends[k], (192, 180, 170))
                line(ends[k], ends[(k + 1) % 4], (192, 180, 170))
        # robot box
        if robot is not None and body is not None:
            L, Wd, Hh = body
            (x, y), yaw = robot.get("centre", robot["pos"])[:2], robot["yaw"]     # the body's middle
            c_, s_ = np.cos(yaw), np.sin(yaw)
            base = [(x + c_ * a - s_ * b, y + s_ * a + c_ * b) for a, b in
                    ((L / 2, Wd / 2), (-L / 2, Wd / 2), (-L / 2, -Wd / 2), (L / 2, -Wd / 2))]
            for k in range(4):
                a, b = base[k], base[(k + 1) % 4]
                line((*a, 0), (*b, 0), (159, 211, 56), 2)
                line((*a, Hh), (*b, Hh), (159, 211, 56), 2)
                line((*a, 0), (*a, Hh), (159, 211, 56), 2)
        if beam is not None:
            line(beam[0], beam[1], (89, 122, 255), 2)
        if goal is not None:
            line((goal[0], goal[1], 0), (goal[0], goal[1], 0.25), (216, 79, 255), 2)
        # the ToF sensor's wall cells: a post from the floor to the beam's height, brighter =
        # more certain; this tick's ToF hits bright white-tipped
        if tof_cells:
            from .provenance import TOF_WALL, bgr
            wall = np.array(bgr(TOF_WALL), float)
            for x, y, z, p, h_, m_ in tof_cells:
                if p > 0.02:                # a reading's share of this cell, or more
                    f = float(np.clip(0.2 + p, 0.25, 1.0))
                    line((x, y, 0.0), (x, y, z), tuple(int(c) for c in wall * f), 2)
        for c in changes or ():
            if c["key"] == "tof_hit":
                for x, y, z in c["pts"]:
                    uv_, z_ = proj([(x, y, z)])
                    if z_[0] > 0.05:
                        cv2.circle(img, tuple(np.int32(uv_[0])), 2, (230, 240, 255), -1, cv2.LINE_AA)
        # corner points, far first, with uncertainty ring
        if len(points):
            P = np.asarray(points, float)
            uv, z = proj(P[:, :3])
            for k in np.argsort(-z):
                if z[k] <= 0.05:
                    continue
                c = tuple(np.int32(uv[k]))
                conf, sig = P[k, 3], P[k, 4]
                r = int(max(2, sig * self.f / z[k]))
                cv2.circle(img, c, r, (0, 170, 255), 1, cv2.LINE_AA)
                cv2.circle(img, c, max(2, int(0.012 * self.f / z[k])), (0, int(140 + 115 * conf), 255), -1, cv2.LINE_AA)
                line(P[k, :3], (P[k, 0], P[k, 1], 0), (0, 120, 180))     # drop line to the floor
        return img

    def show(self, img):
        if not self.opened:
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WIN, self.W, self.H)
            cv2.setMouseCallback(WIN, self._mouse)
            self.opened = True
        cv2.imshow(WIN, img)

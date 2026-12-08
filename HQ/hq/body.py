"""The robot's body relative to its marker, which is what the cameras track.

The marker is not over the middle of the body: it sits near the back, port (left) corner
(config robot.marker_inset_mm: its edge's distance from the back edge and from the port
edge). Every box drawn or tested around the robot is centred on the body centre, and the
planner's footprint is the rectangle as it lies relative to the marker (planner.Footprint).
Robot frame: x forward, y to port (left), z up, origin at the marker centre."""
import numpy as np


def geometry(cfg):
    """dict(L, W, H (m), off (2,) body centre minus marker centre in the robot frame, and
    the rectangle's extent from the marker: front, back, left, right (m, all >= 0))."""
    r = cfg["robot"]
    L, W, H = (v / 1000 for v in r["body_mm"])
    m = r.get("marker_mm", 0.0) / 1000
    ins = r.get("marker_inset_mm")
    if ins is None:                                       # not measured: centred
        dx = dy = 0.0
    else:
        back, port = (v / 1000 for v in ins)
        dx = L / 2 - (back + m / 2)                       # body centre ahead of the marker centre
        dy = -(W / 2 - (port + m / 2))                    # ... and to starboard of it (y is port)
    return dict(L=L, W=W, H=H, off=np.array([dx, dy]),
                front=L / 2 + dx, back=L / 2 - dx, left=W / 2 + dy, right=W / 2 - dy)


def centre(cfg, pos, yaw):
    """The body centre's world position for a marker at pos (x, y[, z]) facing yaw."""
    g = geometry(cfg)
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = g["off"]
    p = np.array(pos, float).copy()
    p[0] += c * dx - s * dy
    p[1] += s * dx + c * dy
    return p


def corners(cfg, pos, yaw):
    """The footprint's 4 world corners (x, y): front-left, back-left, back-right, front-right."""
    g = geometry(cfg)
    c, s = np.cos(yaw), np.sin(yaw)
    out = []
    for a, b in ((g["front"], g["left"]), (-g["back"], g["left"]), (-g["back"], -g["right"]), (g["front"], -g["right"])):
        out.append((pos[0] + c * a - s * b, pos[1] + s * a + c * b))
    return np.array(out)

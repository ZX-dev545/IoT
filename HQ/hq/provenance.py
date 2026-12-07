"""What changed the map, and how each method is drawn: one table for every view (the map
window, the 3D window, the camera pictures, the web viewer), so a colour means the same
thing everywhere.

Sign "+": the change adds something or makes it firmer; "-": removes or weakens it.
"""
import numpy as np

METHODS = [
    # key                sign  label                                                     colour
    ("cam_new",          "+", "cameras: corner matched in both views (new point)",       "#ffd24a"),
    ("cam_again",        "+", "cameras: corner matched again (firmer)",                  "#b8962e"),
    ("cam_seen_through", "-", "cameras: floor seen through a point (weaker)",            "#6ec6ff"),
    ("cam_removed",      "-", "cameras: floor seen through a point (removed)",           "#2f8fe0"),
    ("body",             "-", "robot body: it stood there, so nothing else (removed)",   "#38d39f"),
    ("tof_beam",         "-", "ToF: beam passed through a point (removed)",              "#ffb38a"),
    ("aged",             "-", "cameras: not matched again in time (faded out)",          "#9aa4ae"),
    ("tof_hit",          "+", "ToF: reading ended here (wall firmer)",                   "#ff5a36"),
    ("tof_miss",         "-", "ToF: beam passed over a wall cell (weaker)",              "#ffb38a"),
    ("tof_body",         "-", "ToF: robot body over a wall cell (weaker)",               "#38d39f"),
    ("tof_free",         "-", "ToF: beam passed over empty floor (cells)",               "#ffb38a"),
]
BY_KEY = {k: (sign, label, col) for k, sign, label, col in METHODS}

# what proved a floor column empty (DynamicObstacles.space()["src"] bits); None: not tinted
FREE_SOURCES = [(1, "cameras: floor seen", None), (2, "robot body", "#38d39f"), (4, "ToF beam", "#ffb38a")]

TOF_WALL = "#ff5a36"          # the ToF map's cells (tofmap.py), brighter = more certain


def bgr(hex_):
    h = hex_.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def summarise(changes, counts=None, max_pts=400):
    """[{key, sign, label, colour, n, pts}] in table order, for the methods that changed
    something. changes: {key: [(x, y, z), ...]}; counts: {key: n} for changes without
    positions."""
    counts = counts or {}
    out = []
    for k, sign, label, col in METHODS:
        pts = changes.get(k, [])
        n = len(pts) + counts.get(k, 0)
        if n:
            P = np.round(np.asarray(pts, float).reshape(-1, 3)[:max_pts], 3).tolist()
            out.append(dict(key=k, sign=sign, label=label, colour=col, n=int(n), pts=P))
    return out

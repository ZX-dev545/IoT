"""HQ main loop: streams -> undistort -> robot pose -> dynamic obstacle map -> viewer.

There is no extrinsics phase: camera poses come live from the robot marker (livecal.py)
and are refined every time the robot stands still somewhere new. Only intrinsics (one-off,
per lens) are loaded.

Obstacles (default): the dynamic obstacle map (dynamic_obstacles.py). No background
picture: corners both cameras agree on become 3D points that come and go as obstacles
appear, move and disappear, and every cell of the working volume is either known free
(a camera sees textured floor through it) or unknown. The viewer draws unknown space as
fog, so the map says where information is missing as well as where things are.
`--hull`: the older silhouette visual hull, which needs `hq background` pictures."""
import json
import os
import threading
import time

import cv2
import numpy as np

from .camstream import CamStream, open_streams
from .dynamic_obstacles import DynamicObstacles
from .calibrate import load_cameras
from .livecal import LiveCal
from .edges import detect_segments, match_and_triangulate, side_colours
from .geometry import wide_blur
from .hull import visual_hull
from .markers import robot_detector, detect_robot, robot_pose
from .server import SceneServer
from . import cornerfilters as cf
from .sparse3d import detect_corners
from .view3d import View3D
from . import planner
from . import chance_graph
from .body import centre as body_centre, corners as body_corners, geometry as body_geometry


def foreground_mask(img, bg, thresh=22, open_px=5, close_px=15, grow_px=3):
    """Pixels differing from the empty-floor background.

    Carving is unforgiving: a pixel missed in ANY camera deletes real volume,
    while an extra pixel only bloats the hull slightly. So after denoising,
    the mask is closed hard, its outer contours filled, and grown a few px.
    Global gain is compensated first (auto-exposure shifts every pixel at once).
    """
    g, b = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32) for x in (img, bg))
    gain = np.median(b) / max(np.median(g), 1.0)
    diff = np.abs(img.astype(np.float32) * gain - bg.astype(np.float32)).max(axis=2)
    mask = (diff > thresh).astype(np.uint8) * 255
    ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ell(open_px))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ell(close_px))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return cv2.dilate(filled, ell(2 * grow_px + 1))


def robot_box_corners(cfg, pos, yaw):
    """8 world corners of the robot's bounding box (pos, yaw: the marker's; the body sits
    ahead of and to starboard of it, body.py)."""
    r = cfg["robot"]
    L, W, Hh = (v / 1000 for v in r["body_mm"])
    pos = body_centre(cfg, pos, yaw)
    c, s = np.cos(yaw), np.sin(yaw)
    pts = []
    for dx in (-L / 2, L / 2):
        for dy in (-W / 2, W / 2):
            for z in (0.0, Hh):
                pts.append([pos[0] + c * dx - s * dy, pos[1] + s * dx + c * dy, z])
    return np.array(pts)


def filter_parts(meshes, floor_z, robot, cfg, floor_tol=0.03):
    """Physical priors that two-view ghosts violate:
    - obstacles rest on the floor; cone intersections that float are ghosts;
    - the robot's pixels were marked 'don't carve', so the hull keeps a bloated
      shell around it after its box is subtracted: drop parts centred on it."""
    out = []
    if robot is not None:
        L, W_, _ = (v / 1000 for v in cfg["robot"]["body_mm"])
        r_robot = 0.5 * np.hypot(L, W_) + 0.05
    for v, f in meshes:
        if v[:, 2].min() > floor_z + floor_tol:
            continue
        if robot is not None and np.linalg.norm(v[:, :2].mean(0) - robot["centre"][:2]) < r_robot:
            continue
        out.append((v, f))
    return out


def box_solid(corners):
    """Manifold for the robot's oriented bounding box (convex hull of its 8 corners)."""
    import manifold3d as m3d
    return m3d.Manifold.hull_points(np.asarray(corners, float))


def auto_region(cams, z_max=None, max_range=6.0, union=False):
    """Bounding box of the floor area visible to every camera (union=True: to any camera)."""
    import manifold3d as m3d
    region = None
    for cam in cams:
        w, h = cam.size
        uv = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
        rays = cam.ray(uv)
        pts = []
        for r in rays:
            C = cam.centre
            if r[2] < -1e-3:
                s = min(-C[2] / r[2], max_range)
            else:
                s = max_range
            p = C + s * r
            pts.append(p[:2])
        cs = m3d.CrossSection([np.array(pts)], m3d.FillRule.NonZero)
        region = cs if region is None else (region + cs if union else region ^ cs)
    (x0, y0), (x1, y1) = region.bounds()[:2], region.bounds()[2:]
    z_top = z_max if z_max is not None else min(c.centre[2] for c in cams) * 0.9
    return np.array([x0, y0, 0.01]), np.array([x1, y1, z_top])


def floor_photo(cams, imgs, lo, hi, sigmas, px=400):
    """The cameras' pictures projected onto the floor (z = 0), seen from above: an RGBA
    image covering the region, row 0 at y = hi. Where both cameras see, they are averaged.
    The floor is drawn true; anything standing up is smeared away from the camera that sees
    it (so two cameras disagree there). Each picture is blurred by its camera's pose
    uncertainty on the floor, like the rest of the map. sigmas: (m, rad) or None per camera."""
    res = max(hi[0] - lo[0], hi[1] - lo[1]) / px
    W, H = int(np.ceil((hi[0] - lo[0]) / res)), int(np.ceil((hi[1] - lo[1]) / res))
    G = np.array([[res, 0, lo[0] + res / 2], [0, -res, hi[1] - res / 2], [0, 0, 1.0]])
    acc, n = np.zeros((H, W, 3)), np.zeros((H, W))
    for c, img, sg in zip(cams, imgs, sigmas):
        Hm = c.K @ np.c_[c.R[:, 0], c.R[:, 1], c.t] @ G           # floor pixel -> image pixel
        warp = cv2.warpPerspective(img, Hm, (W, H), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        ok = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), Hm, (W, H),
                                 flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) > 0
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        X = np.stack([lo[0] + (u + 0.5) * res, hi[1] - (v + 0.5) * res, np.zeros_like(u, float)], -1)
        depth = X @ c.R[2] + c.t[2]
        ok &= depth > 0.05                                        # in front of the camera
        if sg is not None:
            d = float(np.median(depth[ok])) if ok.any() else 2.0
            s_px = (sg[0] + d * sg[1]) / res
            if s_px > 0.5:
                warp = wide_blur(warp, min(s_px, 40))
        acc[ok] += warp[ok]
        n[ok] += 1
    out = np.zeros((H, W, 4), np.uint8)
    seen = n > 0
    out[seen, :3] = (acc[seen] / n[seen, None]).astype(np.uint8)
    out[seen, 3] = 235
    return out


_windows = set()
MAP_WIN = "map from above (click: go there, right-click: stop, q: quit)"


def topdown_map(fp, lo, hi, space, points, robot, cfg, drive, px=400, tof_cells=None, changes=None,
                shapes=None, tof_obs=None, legend=True):
    """The map seen from above, over the floor photo: unseen floor dark, unknown space
    misted, floor proved empty by the robot's body or its ToF beam tinted in that method's
    colour, the ToF sensor's wall cells (brighter = more certain), obstacle corners yellow
    with their uncertainty as a ring, this tick's changes marked in the colour of the method
    that made them (+ adds or firms, x removes or weakens) with a legend, the robot, the
    goal and the planned path. Same pixel grid as floor_photo (row 0 at y = hi). Returns
    the image and a pixel -> world function for clicks."""
    from . import provenance as pv
    res = max(hi[0] - lo[0], hi[1] - lo[1]) / px
    W, H = int(np.ceil((hi[0] - lo[0]) / res)), int(np.ceil((hi[1] - lo[1]) / res))
    if fp is not None:
        a = fp[..., 3:4] / 255.0
        img = (fp[..., :3] * a + 30 * (1 - a)).astype(np.float32)
    else:
        img = np.full((H, W, 3), 30, np.float32)
    S = 2                                          # draw at 2x for smooth lines
    to_px = lambda x, y: (int(round((x - lo[0]) / res * S)), int(round((hi[1] - y) / res * S)))
    if space is not None:                          # fog per map cell
        nx, ny, cell, slo = space["nx"], space["ny"], space["cell"], space["lo"]
        h = np.asarray(space["h"]).reshape(nx, ny)
        unseen = np.asarray(space["unseen"], bool).reshape(nx, ny)
        fog = np.zeros((H, W), np.float32)
        xs = lo[0] + (np.arange(W) + 0.5) * res
        ys = hi[1] - (np.arange(H) + 0.5) * res
        ii = np.clip(((xs - slo[0]) // cell).astype(int), 0, nx - 1)
        jj = np.clip(((ys - slo[1]) // cell).astype(int), 0, ny - 1)
        inside = (((xs - slo[0]) >= 0) & ((xs - slo[0]) < nx * cell))[None, :] &                  (((ys - slo[1]) >= 0) & ((ys - slo[1]) < ny * cell))[:, None]
        U, Hh = unseen[ii[None, :], jj[:, None]], h[ii[None, :], jj[:, None]]
        fog = np.where(U, 0.6, np.where(Hh > 0, 0.35, 0.0)) * inside
        mist = np.where(U, 25.0, 190.0)[..., None]   # unseen: dark; unknown: pale mist
        img = img * (1 - fog[..., None]) + mist * fog[..., None]
        if space.get("src") is not None:          # what proved the floor empty, by method
            src = np.asarray(space["src"], int).reshape(nx, ny)[ii[None, :], jj[:, None]] * inside
            tint, wsum = np.zeros_like(img), np.zeros((H, W, 1), np.float32)
            for bit, _, col in pv.FREE_SOURCES:
                if col is not None:
                    m = (src & bit) > 0
                    tint[m] += pv.bgr(col)
                    wsum[m] += 1
            a = 0.3 * (wsum > 0)
            img = img * (1 - a) + tint / np.maximum(wsum, 1) * a
    img = cv2.resize(img.clip(0, 255).astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_LINEAR)
    if tof_cells:                                  # the ToF sensor's map: brighter = likelier
        layer, alpha = img.copy(), np.zeros(img.shape[:2], np.float32)
        half = 0.01                                # tofmap cell 2 cm
        for x, y, z, p, h_, m_ in tof_cells:
            a = float(np.clip(0.2 + p, 0.0, 1.0)) if p > 0.02 else 0.12   # a reading's share
            col = pv.bgr(pv.TOF_WALL) if p > 0.02 else (200, 200, 200)
            p0, p1 = to_px(x - half, y + half), to_px(x + half, y - half)
            cv2.rectangle(layer, p0, p1, col, -1)
            cv2.rectangle(alpha, p0, p1, a, -1)
        alpha = alpha[..., None]
        img = (img * (1 - alpha) + layer * alpha).astype(np.uint8)
    for x, y, z, conf, sig in points or []:        # corners: dot + uncertainty ring
        c = to_px(x, y)
        col = (0, int(140 + 115 * conf), 255)
        cv2.circle(img, c, max(2, int(sig / res * S)), (0, 180, 255), 1, cv2.LINE_AA)
        cv2.circle(img, c, 3, col, -1, cv2.LINE_AA)
    for c in changes or []:                        # this tick's changes, in their method's colour
        col = pv.bgr(c["colour"])
        for x, y, z in c["pts"]:
            u, v = to_px(x, y)
            if c["sign"] == "+":
                cv2.drawMarker(img, (u, v), col, cv2.MARKER_CROSS, 7, 1)
            else:
                cv2.drawMarker(img, (u, v), col, cv2.MARKER_TILTED_CROSS, 7, 1)
    if drive and drive.get("path"):
        pts = np.array([to_px(x, y) for x, y in drive["path"]], np.int32)
        cv2.polylines(img, [pts], False, (216, 79, 255), 2, cv2.LINE_AA)
    if drive and drive.get("goal"):
        cv2.circle(img, to_px(*drive["goal"]), 10, (216, 79, 255), 2, cv2.LINE_AA)
    if robot is not None:
        (x, y), yaw = robot["pos"][:2], robot["yaw"]
        cx, sy = np.cos(yaw), np.sin(yaw)
        box = body_corners(cfg, (x, y), yaw)
        cv2.polylines(img, [np.array([to_px(*p) for p in box], np.int32)], True, (159, 211, 56), 2, cv2.LINE_AA)
        cv2.arrowedLine(img, to_px(x, y), to_px(x + 0.2 * cx, y + 0.2 * sy), (159, 211, 56), 2, cv2.LINE_AA)
    if drive:
        drive = dict(drive, status=drive["status"].replace("°", " deg"))   # Hershey fonts are ASCII
        _text(img, drive["status"][:90], img.shape[0] - 10, 0.5, x=8)
    if legend:
        _map_legend(img, changes, tof_cells, shapes, tof_obs)
    to_world = lambda u, v: (lo[0] + u / S * res, hi[1] - v / S * res)
    return img, to_world


def _map_legend(img, changes, tof_cells, shapes, tof_obs, scale=0.42, x=8, y=16):
    """Top-left of the map: this tick's changes by method (swatch, count, what it was), the
    ToF wall's size and certainty, what tints the floor, and how the obstacle shapes formed."""
    from . import provenance as pv
    lines = [("map changes this tick, by method  (+ adds/firms, x removes/weakens):", None)]
    for c in changes or []:
        lines.append((f"{c['sign']}{c['n']:>4}  {c['label']}", c["colour"]))
    if not changes:
        lines.append(("   (none)", None))
    if tof_cells is not None:
        p = np.array([c[3] for c in tof_cells]) if tof_cells else np.zeros(0)
        obs = f" from {tof_obs['counted']} poses ({tof_obs['repeats']} repeat readings not counted)" if tof_obs else ""
        lines.append((f"ToF wall: {len(p)} cells on reading arcs, {int((p > 0.5).sum())} likely (>0.5), "
                      f"{int((p > 0.8).sum())} firm (>0.8), {int((p <= 0.02).sum())} cleared{obs}", pv.TOF_WALL))
    lines.append(("floor tint: green = proved empty by the robot body, peach = by the ToF beam; none = cameras", None))
    if shapes:
        from collections import Counter
        lines.append(("shapes: " + ";  ".join(f"{n} {t}" for t, n in Counter(shapes).most_common()), "#4f8cff"))
    h = 6 + int(17 * len(lines) * scale / 0.42)
    w = min(img.shape[1] - x, 760)
    roi = img[y - 13:y - 13 + h, x - 4:x - 4 + w]
    roi[:] = (roi * 0.45).astype(np.uint8)
    for n, (text, col) in enumerate(lines):
        yy = y + int(n * 17 * scale / 0.42)
        if col is not None:
            cv2.rectangle(img, (x, yy - 9), (x + 9, yy), pv.bgr(col), -1)
        _text(img, text, yy, scale, x=x + (14 if col is not None else 0))


_clicks, _clicks_set, _clicks_world = [], set(), [None]
_view3d = [None]


def _text(img, text, y, scale=0.55, col=(255, 255, 255), x=6):
    # outline as thin text nudged around (a thick stroke also spaces the letters wider)
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2), (2, 0)):
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def numbered_matches(cams, imgs, lsd, lc, dyn, pair, lo, hi):
    """Per camera, the numbered matches to draw (overlay.number): edge pairs between the
    first two placed cameras, the obstacle map's matched corners (dyn.last, cameras `pair`),
    and the corners the cameras agreed on to place themselves (lc.scene)."""
    from . import overlay
    placed = [k for k in range(len(cams)) if lc.registered[k]]
    i, j = (placed + [0, 1])[:2] if len(placed) < 2 else placed[:2]
    edges = []
    if len(placed) >= 2 and lo is not None and not (lc.scene or {}).get("consensus"):
        edges = overlay.match_edges(cams[i], cams[j], imgs[i], imgs[j], lsd[i], lsd[j], lo, hi)
    corners = None
    if dyn is not None and len(pair) == 2 and getattr(dyn, "last", None):
        m = dyn.last["matched"]
        corners = (m[0], m[1]) if tuple(pair) == (i, j) else None
    cons = None if lc.scene is None else lc.scene.get("consensus")
    if getattr(lc, "numberer", None) is None:
        lc.numberer = overlay.Numberer()
    return overlay.number(len(cams), i, j, edges, corners, cons, numberer=lc.numberer)


def camera_view(im, cam, lc, k, marker, segs, pts2d, matched, points, meshes, robot, cfg, lo, hi, scale=0.75,
                floor=None, not_floor=None, robot_mask=None, numbered=(), others=None, tof_cells=None):
    """One camera's picture with what HQ found in it: line segments (green), corner points
    (cyan), corners matched with the other camera this tick (yellow), the robot marker; and,
    if the camera is placed, the 3D map projected back into it: map corners with their
    uncertainty (orange rings), obstacle hulls (blue), the robot's box, the mapped floor
    area. Where the projected map sits off the picture, the camera's placement is off."""
    v = cv2.resize(im, (int(im.shape[1] * scale), int(im.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    S = lambda p: tuple(np.int32(np.asarray(p) * scale))
    for p in pts2d:
        cv2.circle(v, S(p), 2, (255, 220, 0), -1)
    for p in matched:
        cv2.circle(v, S(p), 4, (0, 230, 255), -1, cv2.LINE_AA)
    if marker is not None:
        cv2.polylines(v, [np.int32(np.asarray(marker) * scale)], True, (80, 220, 120), 2, cv2.LINE_AA)
    # scene evidence used for placing the cameras: the sheet's corners (magenta), the edges
    # taken as vertical (red), corners both cameras agree on (white rings)
    sc = lc.scene
    if sc is not None:
        sh = sc["sheet"][k]
        if sh is not None:
            px = sh["px_alt"] if lc.sheet_flip[k] else sh["px"]
            for p in px:
                cv2.circle(v, S(p), 2, (255, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(v, S(px[0]), 5, (255, 0, 255), 1, cv2.LINE_AA)       # the sheet's first corner
    # every line segment (grey), and numbers on what HQ matched between the cameras: the same
    # number in both pictures = what HQ takes to be the same edge or corner (overlay.py)
    from . import overlay
    summary = None
    for (a, b), r in ((sc or {}).get("consensus") or {}).items():
        if r is not None and k in (a, b):
            npts = len(r["kept"][0])
            summary = (f"consensus: best placement explains {npts} points + {r['n_fixed_kept']} sheet corners, "
                       f"{len(r.get('edges') or ())} edges between points, {r['n_vps']} vanishing pts; "
                       f"runner-up {r['rival']}"
                       + ("  AMBIGUOUS: not used" if r["ambiguous"] else f"; moves {r['moved_deg']:.1f} deg"))
    # grey lines from the median of recent frames when there is one: on single frames noise
    # and JPEG make faint edges come and go and endpoints wander (a moving robot is absent
    # from the median, so its own edges show only once it has stood still a while)
    ms = None if sc is None else (sc.get("med_segs") or [None] * (k + 1))[k]
    overlay.draw(v, segs if ms is None else ms, numbered, scale=scale, summary=summary)
    if lc.registered[k] and lo is not None:
        def seg3(a, b, col, w=1):
            uv, z = cam.project(np.array([a, b], float))
            if (z > 0.05).all():
                cv2.line(v, S(uv[0]), S(uv[1]), col, w, cv2.LINE_AA)
        x0, y0, x1, y1 = lo[0], lo[1], hi[0], hi[1]
        for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
            seg3((*a, 0), (*b, 0), (150, 150, 150))
        for vv, f in meshes or ():
            vv = np.asarray(vv)
            for tri in f:
                for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                    seg3(vv[a], vv[b], (255, 140, 79))
        if robot is not None:
            Hh = cfg["robot"]["body_mm"][2] / 1000
            base = [tuple(q) for q in body_corners(cfg, robot["pos"], robot["yaw"])]
            for q in range(4):
                a, b = base[q], base[(q + 1) % 4]
                seg3((*a, 0), (*b, 0), (159, 211, 56))
                seg3((*a, Hh), (*b, Hh), (159, 211, 56))
                seg3((*a, 0), (*a, Hh), (159, 211, 56))
        if points:
            P = np.asarray(points, float)
            uv, z = cam.project(P[:, :3])
            for (u, z_), sig in zip(zip(uv, z), P[:, 4]):
                if z_ > 0.05:
                    cv2.circle(v, S(u), max(3, int(sig * cam.K[0, 0] / z_ * scale)), (0, 140, 255), 1, cv2.LINE_AA)
        if tof_cells:                       # the ToF sensor's wall cells, floor to beam height
            from . import provenance as pv
            T = np.asarray([c for c in tof_cells if c[3] > 0.02], float).reshape(-1, 6)
            if len(T):
                top, zt = cam.project(T[:, :3])
                bot, zb = cam.project(np.c_[T[:, :2], np.zeros(len(T))])
                wall = np.array(pv.bgr(pv.TOF_WALL), float)
                for a, b, za, zb_, p in zip(top, bot, zt, zb, T[:, 3]):
                    if za > 0.05 and zb_ > 0.05:
                        f = float(np.clip(0.2 + p, 0.25, 1.0))
                        cv2.line(v, S(a), S(b), tuple(int(c) for c in wall * f), 1, cv2.LINE_AA)
    # status
    if lc.registered[k]:
        sg = lc.pose_sigma(k)
        place = "placed" + ("" if sg is None or (sg[0] == 0 and sg[1] == 0) else
                            f" +-{100 * sg[0]:.0f} cm +-{np.degrees(sg[1]):.1f} deg")
        col = (140, 255, 140)
    elif not any(lc.registered):
        place, col = "not placed: waiting for the robot", (120, 200, 255)
    else:
        shared = sum(1 for st in lc.stops if st["x"] is not None and st["obs"][k] is not None)
        why = getattr(lc, "why_not", {}).get(k)
        if why:
            place = f"not placed: {why}"
        elif shared < 3:
            place = (f"not placed: robot seen still at {shared} of 3 spots - move the robot, "
                     f"or show the sheet to a placed camera too")
        elif why:
            place = f"not placed: {shared} sightings, but {why} - needs more spread-out spots"
        else:
            place = f"not placed yet ({shared} sightings)"
        col = (120, 200, 255)
    _text(v, f"{cam.name}  {place}", 20, col=col)
    _text(v, f"robot {'seen' if marker is not None else 'not seen'}   {len(segs)} segments   "
             f"{len(pts2d)} corners   {len(matched)} matched", 42)
    if sc is not None:
        sh = sc["sheet"][k]
        nv = 0 if sc["vert"][k] is None else len(sc["vert"][k][0])
        npair = sum(int(ok.sum()) for (i, j, *_), ok in zip(sc["pairs"], sc["pair_ok"]) if k in (i, j))
        _text(v, f"placing from: sheet {'-' if sh is None else str(sh['n_squares']) + ' squares'}   "
                 f"{nv} vertical edges   {npair} agreed corners", 64, col=(230, 160, 255))
    if others and lc.registered[k]:
        v, _ = overlay.extend_with_other(v, scale, cam, others)
    return v


def footprint_points(meshes, step=0.03):
    """Points filling each obstacle's floor footprint (convex hull of its vertices in xy),
    at the obstacle's height, every `step` m: for the planner."""
    out = []
    for v, _ in meshes:
        v = np.asarray(v, float)
        hull = cv2.convexHull((v[:, :2] / step).astype(np.float32))
        x0, y0 = np.floor(hull.reshape(-1, 2).min(0)).astype(int)
        x1, y1 = np.ceil(hull.reshape(-1, 2).max(0)).astype(int)
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                if cv2.pointPolygonTest(hull, (float(gx), float(gy)), False) >= 0:
                    out.append((gx * step, gy * step, float(v[:, 2].max())))
    return np.array(out).reshape(-1, 3)


def planner_objects(meshes, P, prob, psig, step=0.03, drive_over=0.0):
    """Each obstacle as one rigid object for the planner (planner.object_hit): its footprint
    sampled every `step` m, its height, the chance it is real (its likeliest point's) and
    how far it may be off (its points' largest uncertainty). Its points move together when a
    camera pose is off, so they are one uncertainty, not many independent ones.

    Height: one whose top is under drive_over (robot.drive_over_mm) is something the robot
    drives over and is left out; one whose top is within 2 sd of that (its points' uncertainty)
    can't be told from one, so it is at most even odds (as blankets.py does)."""
    out = []
    P = np.asarray(P, float).reshape(-1, 3)
    for v, f in meshes:
        v = np.asarray(v, float)
        fp = footprint_points([(v, f)], step)
        if not len(fp):
            continue
        hull = cv2.convexHull(v[:, :2].astype(np.float32))
        mine = np.array([cv2.pointPolygonTest(hull, (float(x), float(y)), True) >= -0.02
                         for x, y in P[:, :2]], bool) if len(P) else np.zeros(0, bool)
        top = float(v[:, 2].max())
        if top < drive_over:
            continue
        sg = float(np.max(psig[mine])) if mine.any() else (float(np.median(psig)) if len(psig) else 0.0)
        pr = float(np.max(prob[mine])) if mine.any() else 0.84
        if top < drive_over + 2 * sg:
            pr = min(pr, 0.5)
        out.append(dict(xy=fp[:, :2], h=top, p=pr, sigma=sg))
    return out


def plane_pairs(lc, i, j):
    """Matched point pairs (camera i, camera j) from the latest placement search between
    cameras i and j, for fitting the floor mapping (DynamicObstacles.update), or None."""
    cons = (lc.scene or {}).get("consensus") or {}
    r, flip = cons.get((i, j)), False
    if r is None and cons.get((j, i)) is not None:
        r, flip = cons[(j, i)], True
    if r is None or r["ambiguous"]:
        return None
    p1 = np.r_[r["kept"][0], r["sheet_kept"][0]]
    p2 = np.r_[r["kept"][1], r["sheet_kept"][1]]
    if flip:
        p1, p2 = p2, p1
    return p1, p2, (id(r), len(p1))


def agreed_pair(lc, cams, i, j):
    """Cameras i and j as the latest placement search between them agrees: camera j moved to
    the winner's relative pose to camera i (consensus.py; about 0.5 deg between passes,
    where each camera's own placement may still be several degrees unsure). Corners are
    matched through this pair, so the epipolar test is as tight as the relative pose is.
    Falls back to the cameras as placed. With the cameras taken as still (lc.may_move off),
    the cameras as placed ARE the settled answer (fitted to every corner pair found so far),
    and each pass's own pick wobbles by ~0.1-0.5 deg, so the placed cameras are used."""
    if not getattr(lc, "may_move", True):
        return cams[i], cams[j]
    cons = (lc.scene or {}).get("consensus") or {}
    r = cons.get((i, j))
    if r is None or r["ambiguous"]:
        return cams[i], cams[j]
    from .consensus import _cam2
    return cams[i], _cam2(cams[i], cams[j], r["R"], r["t"])


def scene_edges(lc):
    """3D edges between matched points from the latest placement search (consensus.py), for
    the 3D map: list of (A, B). Ends one camera can't see are extrapolated along the edge."""
    out = []
    for r in ((lc.scene or {}).get("consensus") or {}).values():
        if r is not None and not r["ambiguous"]:
            out += [(np.asarray(e["A"], float), np.asarray(e["B"], float)) for e in r.get("edges") or ()]
    return out


def other_views(cams, imgs, lc, k):
    """For camera k's picture: the other placed cameras, their images, and how far (px, in
    camera k's picture) the two placements' uncertainty can move a floor point 2 m away."""
    if not lc.registered[k]:
        return None
    out = []
    for j, (c, im) in enumerate(zip(cams, imgs)):
        if j == k or not lc.registered[j]:
            continue
        s = 0.0
        for q in (k, j):
            sg = lc.pose_sigma(q)
            if sg is not None:
                s += (cams[k].K[0, 0] * (sg[1] + sg[0] / 2.0)) ** 2
        out.append((c, im, float(np.sqrt(s))))
    return out or None


def _show(name, img):
    if name not in _windows:                 # resizable, opened once
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, img.shape[1], img.shape[0])
        _windows.add(name)
    cv2.imshow(name, img)


def _history_row(history, lc, cams, robot, changes, points, meshes, metrics, tof, plan, timing, dyn, clip):
    """One tick of what each continuous technique added (graphs), and events for the ones
    that run now and then (camera placement, sheet, consensus, floor mapping), for the
    dashboard."""
    status = lc.status()
    history.watch_placement(status, lc.version, lc.registered_cams())
    if dyn is not None and dyn.fit_log:
        for f in dyn.fit_log:
            f["cams"] = [cams[i].name for i in f["pair"]] if all(i < len(cams) for i in f["pair"]) else f["pair"]
            # this fit's layers for the receiving camera's view, one per method, at fixed names
            # (the newest fit into each camera)
            for m_, png in dyn.fit_views.get(tuple(f["pair"]), {}).items():
                history.server.set_image(f"floorfit_{f['cams'][1]}_{m_}.png", png)
            f["t_img"] = round(time.time(), 1)
            f["floor_box"] = [[round(float(v), 3) for v in dyn.lo[:2]], [round(float(v), 3) for v in dyn.hi[:2]]]   # the map layer's extent
            history.event("floor", "floor mapping fitted", f)
        dyn.fit_log = []
        # the same laid on the floor for the map: per method, the newest fit into each camera,
        # merged the way the map itself uses them. Floor seen by either camera is floor (the
        # map clears space along each camera's own sight lines). Standing up only where every
        # camera that covers the spot says so: something standing smears away from each
        # camera in a different direction once laid on the floor, so one camera's smear lands
        # where the other sees plain floor. Painting one camera's layer over the other made
        # every smear red (7 Dec 2026: red on the map where both cameras' layers were green).
        # "kept" is whichever method each direction's map used (the mission view's layer)
        for m_ in ("pose", "pairs", "sift", "direct", "kept"):
            tops = [v.get(m_) for v in dyn.fit_floor.values() if v.get(m_) is not None]
            out = None
            if tops:
                green = np.zeros(tops[0].shape[:2], bool)
                red_all = np.ones(tops[0].shape[:2], bool)
                covered = np.zeros(tops[0].shape[:2], bool)
                for top in tops:
                    g_, r_ = (top[..., 1] == 220) & (top[..., 3] > 0), (top[..., 2] == 255) & (top[..., 3] > 0)
                    green |= g_
                    red_all &= r_ | (top[..., 3] == 0)           # a camera that doesn't cover it has no say
                    covered |= top[..., 3] > 0
                out = np.zeros_like(tops[0])
                out[green] = (90, 220, 90, 150)
                out[covered & red_all & ~green] = (70, 70, 255, 160)
            if out is not None:
                ok_, png = cv2.imencode(".png", out)
                if ok_:
                    history.server.set_image(f"floorfit_map_{m_}.png", png.tobytes())
    history.row(
        views=0 if robot is None else robot["views"],
        rsig_mm=None if robot is None or robot.get("sigma_m") is None else round(1000 * robot["sigma_m"], 2),
        n={c["key"]: c["n"] for c in changes or []},
        points=len(points), obstacles=len(meshes), conf=metrics.get("point_conf_mean"),
        rel_cm=None if metrics.get("point_sigma_rel_m") is None else round(100 * metrics["point_sigma_rel_m"], 2),
        filt=getattr(dyn, "filter_counts", None) if dyn is not None else None,
        tof_likely=metrics.get("tof_cells_likely"), tof_firm=metrics.get("tof_cells_firm"),
        tof_n=None if tof is None else tof.get("count"),
        cam_cm={k: v["pos_cm"] for k, v in (status.get("sigma") or {}).items() if v},
        clip=None if clip is None else dict(cut=clip["cut"], mass=clip["mass_cut"], ess=clip["ess"],
                                            cam_cm={k: v["after_cm"] for k, v in clip["cams"].items()},
                                            cam0_cm={k: v["before_cm"] for k, v in clip["cams"].items()}),
        rms_px=status.get("rms_px"),
        path_m=None if plan is None or plan.get("length") is None else round(plan["length"], 3),
        plan_ms=timing.get("plan"))
    if dyn is not None:
        dyn.filter_counts = None


def _cam_info(cams):
    return [dict(name=c.name, centre=c.centre.tolist(), R=c.R.tolist(), K=c.K.tolist(),
                 size=list(c.size)) for c in cams]


def run(cfg, debug=False, fixed=False, record=False, hull=False, replay=None, speed=1.0, start_s=0.0,
        poses=None, windows=True, cameras_may_move=False, blankets=False):
    cams = load_cameras(cfg, need_pose=fixed)       # intrinsics only, unless using saved poses
    names = [c.name for c in cams]
    lc = LiveCal(cfg, cams, may_move=cameras_may_move)
    print("cameras may move: " + ("on (each placement pass replaces the last; a disagreeing camera "
          "is re-placed)" if cameras_may_move else "off (cameras taken as still: placement evidence adds "
          "up; switch on in the dashboard before moving a camera)"))
    if poses:                   # replay with camera poses HQ found itself in another run
        P = json.load(open(poses))
        for c in cams:
            c.R, c.t = np.array(P[c.name]["R"]), np.array(P[c.name]["t"])
        lc.fix()
        lc.fixed_sigma = {k: tuple(P[c.name]["sigma"]) for k, c in enumerate(cams)}
        print(f"camera poses from {poses}: " + ", ".join(
            f"{c.name} ±{100 * P[c.name]['sigma'][0]:.0f} cm ±{np.degrees(P[c.name]['sigma'][1]):.1f}°" for c in cams))
    if fixed:
        lc.fix()
        print("using the camera poses saved by `hq extrinsics` (cameras must not have moved since)")
    if not getattr(lc, "fixed", False):
        # what else the cameras can agree on besides the robot: the floor sheet, vertical
        # edges, matched corners (scene.py); worked out in the background on median frames
        from .scene import SceneEvidence
        lc.scene_src = SceneEvidence(cfg, cams)
    # snapshots at the loop rate instead of full-rate streams: keeps the cameras cool
    if replay:                  # a recorded run instead of the cameras (hq/replay.py)
        from .replay import open_replay
        streams, replay_tof = open_replay(cfg, replay, cams, speed, start_s)
        record = False
    else:
        streams = open_streams(cfg, snapshot_hz=cfg.get("snapshot_hz"))
    bgs = []
    for n in (names if hull else []):
        p = os.path.join(cfg["calib_dir"], f"{n}_background.png")
        if not os.path.exists(p):
            raise SystemExit(f"Missing {p}: run `python -m hq background` with the floor clear.")
        bgs.append(cv2.imread(p))

    rg = cfg.get("region")
    lo = hi = None
    dyn = None if hull else DynamicObstacles([-1.0, -1.0, 0.0], [1.0, 1.0, 1.0])

    det = robot_detector(cfg)
    tcfg = cfg.get("tof", {})
    # what the planner plans around (switchable in the dashboard, POST /sources): the cameras'
    # corner-cluster obstacles, the blankets, the time-of-flight readings, and the guess for
    # columns nothing has seen (off with blankets: their fog already stands for unseen space)
    # graph: routes along lines of equal hit chance (chance_graph); off: the grid search (planner.plan)
    plan_src = dict(corners=True, blankets=bool(blankets), tof=True, unknown=not blankets, graph=True, fog=False)
    blanket_map = None
    if blankets:                # blankets fired from the robot on a background edge map (blankets.py)
        from .blankets import BlanketMap
        blanket_map = BlanketMap(cfg)
        print("blankets on: one 3D edge map from both cameras at the start (a few minutes, robot switched "
              "off and still), kept for the run; blankets fired from the robot become obstacles for the "
              "planner (solid; fog at even odds; spikes)")
    tof_rx = free = None
    if replay:
        from .tof import FreeSpace
        tof_rx, free = replay_tof, FreeSpace(cfg)
    elif tcfg.get("enabled"):
        from .tof import ToFReceiver, FreeSpace
        log_dir = os.path.join(cfg["root"], tcfg.get("log_dir", "logs"))
        tof_rx = ToFReceiver(tcfg.get("udp_port", 5005), log_dir).start()
        free = FreeSpace(cfg)
        print(f"time-of-flight: listening on UDP {tof_rx.port}, logging to {tof_rx.log_path}")
    server = SceneServer(cfg.get("viewer_port", 8000)).start()
    if replay:
        server.replay = streams[0].clock       # the dashboard's pause / play / seek
    import sys
    from .server import Tee
    if not isinstance(sys.stdout, Tee):              # what HQ prints, for the dashboard too
        sys.stdout = Tee(sys.stdout, server.log)
    server.set_static(cameras=[], region=None, static_version=0,
                      robot_body_m=[v / 1000 for v in cfg["robot"]["body_mm"]],
                      config=dict(cams=[dict(name=c["name"], host=c.get("host")) for c in cfg.get("cameras", [])],
                                  rate_hz=cfg.get("rate_hz", 2.0), robot_host=cfg["robot"].get("host"),
                                  marker_mm=cfg["robot"].get("marker_mm"),
                                  tof_half_angle_deg=cfg.get("tof", {}).get("sensor_half_angle_deg")))
    print(f"dashboard: http://localhost:{server.port}")
    auto = None
    from .tofmap import ToFMap
    tofmap = ToFMap(cfg)            # the time-of-flight sensor's own map (walls), kept apart
    change_log = []                 # recent ticks' map changes by method, for the views
    from .history import History
    history = History()             # what each technique added, over the run (dashboard graphs)
    server.history = history
    history.server = server
    if cfg["robot"].get("host") and not hull and not replay:
        from .autodrive import AutoDrive
        from .robotlink import RobotLink
        auto = AutoDrive(RobotLink.from_config(cfg, wait=True), clearance_mm=tcfg.get("drive_clearance_mm", 300),
                         track_m=cfg["robot"]["body_mm"][1] / 1000, body=body_geometry(cfg),
                         tof_half_deg=tcfg.get("sensor_half_angle_deg", 12.5))
        auto.link.watch()            # ping when idle, so the dashboard sees a robot go quiet
        # the dashboard's STOP: straight to the robot from the request's thread, not at the
        # loop's next tick (which can be seconds away); the loop then clears the goal
        server.on_stop = auto.link.stop
    elif replay and not hull:
        # a replay plans too (to a goal clicked in the viewer) and keeps its decision record,
        # but drives nothing: the recorded robot goes where it went
        from .autodrive import AutoDrive
        auto = AutoDrive(None, track_m=cfg["robot"]["body_mm"][1] / 1000, body=body_geometry(cfg))
    L_, W_ = (v / 1000 for v in cfg["robot"]["body_mm"][:2])
    r_robot = 0.5 * float(np.hypot(L_, W_))         # anything closer to its centre could touch it
    # what the planner keeps clear: the body's rectangle where it lies relative to the
    # marker, at each heading the search moves in (planner.Footprint, body.py)
    robot_foot = None             # built about the turning point once the robot is seen (_loop)
    print("No calibration: camera placement comes from the robot marker on each sighting; "
          "the map starts at once, blurred where unsure. Click the floor in the viewer "
          "to set a goal (right-click to stop); the robot plans around the map and "
          "re-plans as the map and the time-of-flight sensor learn more. "
          "Map origin: the robot's first sighting." + ("" if auto else
          "  (No robot.host in config: planning off.)"))
    seen_version = seen_epoch = -1
    settled = []
    rec = None
    if record:
        from .record import Recorder, debug_overlay
        rec = Recorder(cfg["root"], cams)
        print(f"recording to {rec.dir}  (Ctrl+C to stop; then `python -m hq video`)")
        if blanket_map is not None:
            blanket_map.keep_dir = os.path.join(rec.dir, "edge_map")     # each edge map kept with the run

    period = 1.0 / cfg.get("rate_hz", 2.0)
    for s in streams:
        s.wait_frame(timeout=40)
    try:
        _loop(**locals())
    except KeyboardInterrupt:
        pass
    finally:
        if blanket_map is not None:
            blanket_map.close()
        if rec is not None:
            rec.close()


def _loop(cfg, debug, cams, lc, streams, bgs, rg, lo, hi, dyn, det, tcfg, tof_rx, free, server,
          seen_version, seen_epoch, settled, rec, period, auto=None, r_robot=0.15, robot_foot=None, windows=True,
          tofmap=None, change_log=None, history=None, blanket_map=None, plan_src=None, **_):
    if rec is not None:
        from .record import debug_overlay
    finished = False
    if tofmap is None:
        from .tofmap import ToFMap
        tofmap = ToFMap(cfg)
    change_log = [] if change_log is None else change_log
    from . import provenance
    graph_cache = {}                 # the equal-chance lines, kept while the obstacles stay the same
    from .spans import Timings, span
    tm = Timings()                   # stage -> method times over the last ticks (spans.py)
    plan_log = planner.PlanLog()     # why the plan changed, when it did
    tof_skipped = [0]                # ToF readings not mapped: the robot moved around them
    last_tick = None
    while True:
        t0 = time.time()
        blanket_info = None
        # how long each stage took this tick (ms), and the methods inside it (spans.py)
        timing, _t = {}, [time.perf_counter()]

        def lap(name):
            now_ = time.perf_counter()
            timing[name] = round(1000 * (now_ - _t[0]))
            tm.lap(name, 1000 * (now_ - _t[0]))
            _t[0] = now_
        clock = getattr(streams[0], "clock", None)
        if clock is not None and clock.paused and not clock.take_tick():
            time.sleep(0.1)                  # replay paused (dashboard): the last map stays shown
            continue
        if all(getattr(s, "done", lambda: False)() for s in streams):
            if not finished:
                finished = True
                print("replay finished: the last map stays in the viewer (Ctrl+C to quit)")
            time.sleep(0.5)
            continue
        frames, stamps = zip(*(s.latest() for s in streams))
        if any(f is None for f in frames):
            time.sleep(0.1)
            continue
        _t[0] = time.perf_counter()
        tm.start()
        skew = max(stamps) - min(stamps)
        with span("undistort (remap)", n=len(cams)):
            imgs = [c.undistort(f) for c, f in zip(cams, frames)]
        with span("to grey", n=len(cams)):
            grays = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in imgs]
        lap("undistort")

        # --- robot, and live camera registration ---
        with span("robot marker (ArUco)", n=len(cams)):
            corners = [detect_robot(det, cfg, g) for g in grays]
        with span("line segments (LSD)") as s_:
            lsd = [cf.segments(g) for g in grays]      # line segments per view (map + display)
            s_["n"] = sum(len(x) for x in lsd)
        lap("detect")
        with span("sightings -> placement (livecal.update)"):
            lc.update(corners, stamps, driven=auto is not None and auto.driven_between(min(stamps), max(stamps)))
        ev = getattr(lc, "scene_src", None)
        if ev is not None:
            for k in lc.moved:                         # a camera moved: its old frames are stale
                ev.reset(k)
            lc.moved = []
            with span("scene evidence for the refit (corners, sheet)"):
                ev.add(grays, time.time(), lc)
            # The refit (bundle adjustment over every sighting, sheet corner and agreed corner)
            # takes 3-8 s; run on this thread it held every tick up that long (7 Dec 2026:
            # 7-12 s per tick, so the map thinned and the robot waited). It runs on its own
            # thread instead: the loop keeps the poses it has, and picks up the new ones when
            # the fit bumps lc.version. Results that arrive meanwhile wait; the newest is taken.
            if ev.result is not None and ev.version != getattr(ev, "taken", -1) \
                    and not getattr(ev, "fitting", False):
                ev.taken, ev.fitting = ev.version, True

                def _fit(res=ev.result):
                    try:
                        lc.scene_update(res, res["gen"])
                    finally:
                        ev.fitting = False
                threading.Thread(target=_fit, daemon=True, name="scene-fit").start()
        if lc.epoch != seen_epoch:                     # the map restarted in a new frame
            seen_epoch = lc.epoch
            if free is not None:
                from .tof import FreeSpace
                free = FreeSpace(cfg)
            if dyn is not None:
                dyn.reset()
            tofmap.reset()
        if lc.version != seen_version:                 # camera poses changed: refresh geometry
            seen_version = lc.version
            # the time-of-flight map's readings were placed where the cameras put the robot
            # then; put them where the re-placed cameras put it (tofmap.replace)
            from .tof import sensor_ray
            with span("ToF readings re-placed"):
                n_moved = tofmap.replace(lambda src: lc.pose(src),
                                         lambda xy, yaw: sensor_ray(cfg, xy, yaw),
                                         lambda xy, yaw: body_centre(cfg, xy, yaw))
            if n_moved:
                print(f"time-of-flight map: {n_moved} readings/bodies moved with the cameras' new placement")
            # No waiting for the fit to settle: any camera with a pose and an uncertainty is
            # used at once, and the map blurs by that uncertainty.
            settled = lc.usable()
            reg = lc.registered_cams()
            if reg:
                if rg:
                    lo, hi = np.array(rg["min"]), np.array(rg["max"])
                else:
                    # Floor ANY placed camera sees, not just the overlap: the overlap hangs on
                    # the newest camera's first, rough pose (it can miss the robot entirely),
                    # while each camera's own view always holds the robot it was placed from.
                    # Where only one camera looks, the map simply stays fog.
                    lo, hi = auto_region(reg, max_range=3.0, union=True)
                if dyn is not None:
                    dyn.set_region(lo, hi)
                server.set_static(cameras=_cam_info(reg), static_version=lc.version,
                                  region=[lo.tolist(), hi.tolist()])
        with span("robot pose (ray meets marker plane)"):
            rp = lc.pose(corners)
        robot = None if rp is None else dict(pos=rp[0].tolist(), yaw=rp[1], views=rp[2])
        if robot is not None:            # the body's middle: ahead of and to starboard of the marker
            robot["centre"] = np.round(body_centre(cfg, robot["pos"], robot["yaw"]), 4).tolist()
        if auto is not None:             # still poses teach it where the robot turns (pivot)
            auto.observe(robot, min(stamps), still=not auto.driven_between(min(stamps), max(stamps)))
        lap("place cameras")

        # --- time-of-flight: pair readings taken around these frames with this pose ---
        tof = None
        tof_ahead = None               # mm, the latest valid reading if under half a second old
        tof_fresh = tof_rx is None     # any reading (in range or not) under half a second old
        if tof_rx is not None:
            t_recv, last = tof_rx.latest()
            tof = dict(age_s=round(time.time() - t_recv, 2) if last else None,
                       d_mm=last.get("d") if last else None, status=last.get("st") if last else None,
                       cones=len(free.cones), count=tof_rx.count)
            if last and last.get("st") == 0 and time.time() - t_recv < 0.5:
                tof_ahead = int(last["d"])
            tof_fresh = bool(last) and time.time() - t_recv < 0.5
            near = tof_rx.near(float(np.mean(stamps)), tcfg.get("pair_window_s", 0.1))
            # A reading belongs with this pose only if the robot stood still from the moment
            # the pictures may have been taken to the reading: one taken mid-turn put a
            # 13 cm wall at the wrong heading (7 Dec 2026, a picture asked for 0.05 s into
            # a 0.15 s turning burst). The pose still drives; the map just skips the reading.
            if near and auto is not None:
                win = [getattr(st_, "capture_window", lambda: (sp_, sp_))() for st_, sp_ in zip(streams, stamps)]
                a_ = min([w_[0] for w_ in win] + [float(np.mean(stamps)) - tcfg.get("pair_window_s", 0.1)])
                b_ = max([w_[1] for w_ in win] + [float(np.mean(stamps)) + tcfg.get("pair_window_s", 0.1)])
                if auto.driven_between(a_, b_):
                    near = []
                    tof["unpaired"] = "the robot moved between the pictures and the reading"
                    tof_skipped[0] += 1
            tof["skipped_moving"] = tof_skipped[0]
            if robot is not None and near:
                free.add(cfg, robot, float(np.median([r["d"] for r in near])))
                if free.last_beam is not None:
                    tof["beam"] = [np.round(free.last_beam[0], 4).tolist(),
                                   np.round(free.last_beam[1], 4).tolist()]

        # --- the robot's pixels: never mapped as an obstacle ---
        robot_px = [np.zeros(g.shape, np.uint8) for g in grays]
        robot_box = None
        if robot is not None:
            robot_box = robot_box_corners(cfg, np.array(robot["pos"]), robot["yaw"])
            for c, rp, ok in zip(cams, robot_px, lc.registered):
                if not ok:
                    continue
                uv, z = c.project(robot_box)
                if np.all(z > 0):
                    cv2.fillConvexPoly(rp, cv2.convexHull(uv.astype(np.int32)), 255)

        # --- the 'cameras may move' switch, from the dashboard ---
        for d_ in server.take_posts("/cameras"):
            lc.set_may_move(d_["may_move"])
        # --- which sources the planner uses, from the dashboard ---
        if plan_src is None:
            plan_src = dict(corners=True, blankets=blanket_map is not None, tof=True, unknown=blanket_map is None, graph=True, fog=False)
        for d_ in server.take_posts("/sources"):
            for k_, v_ in d_.items():
                if k_ in plan_src and (k_ != "blankets" or blanket_map is not None):
                    plan_src[k_] = bool(v_)
            print("planner sources: " + (", ".join(k_ for k_, v_ in plan_src.items() if v_) or "none"))

        # --- goals clicked in the viewer (applied here, on the loop's thread) ---
        for g in server.take_posts("/goal") + [_clicks.pop(0) for _ in list(_clicks)]:
            if auto is not None:
                auto.set_goal(None if g.get("clear") else (g["x"], g["y"]))

        # --- 3D map: from the first moment there is anything, at whatever uncertainty ---
        idx = [k for k, c in enumerate(cams) if c in settled]
        if blanket_map is not None and len(idx) >= 2:
            with span("blankets: keep frames, run edge map in background"):
                try:                    # an extra: never let it stop HQ
                    sig = [lc.pose_sigma(k) if lc.registered[k] and lc.sigma[k] is not None else None
                           for k in idx[:2]] if lc is not None else None
                    blanket_map.feed([cams[k] for k in idx[:2]], [imgs[k] for k in idx[:2]], robot, sigma=sig)
                except Exception as e:
                    blanket_map.status = f"blankets: {e!r}"
                    print(blanket_map.status)
        meshes, lines, segs, points, space, plan = [], [], [[] for _ in cams], [], None, None
        hazard, objs, rel_sigma, psig, rsig, clip = None, [], None, None, None, None
        masks = [np.zeros(g.shape, np.uint8) for g in grays]
        if dyn is not None and lo is not None:
            now = time.time()
            sg = []
            if len(idx) >= 2:            # corners and floor need two cameras with poses
                i, j = idx[:2]
                # pose uncertainty -> pixels (how far a projection may be off) and metres (per point)
                sg = [lc.pose_sigma(k) for k in (i, j)]
                mid = np.r_[(lo[:2] + hi[:2]) / 2, 0.0]
                pose_px = [cams[k].K[0, 0] * (a + p / max(np.linalg.norm(cams[k].centre - mid), 0.3))
                           for k, (p, a) in zip((i, j), sg)]
                dyn.update(*agreed_pair(lc, cams, i, j), grays[i], grays[j], now, robot_masks=(robot_px[i], robot_px[j]),
                           version=lc.version, lo=lo, hi=hi, pose_px=pose_px, segs=(lsd[i], lsd[j]),
                           plane_pairs=plane_pairs(lc, i, j), frames=(stamps[i], stamps[j]))
                masks[i], masks[j] = dyn.last["masks"]
            lap("map: corners + floor")
            # the robot proves space empty too: its own body, and its time-of-flight beam.
            # Shrunk by the robot's position noise RELATIVE to the map: the cameras' absolute
            # pose error moves the robot and every map point together (all are computed from
            # the same camera poses), so it doesn't apply here; marker-corner noise (0.5 px,
            # as in livecal) does. Shrinking by the absolute error (~9 cm) erased every box
            # and cone (6 Dec 2026).
            if robot is not None:
                rpos = np.array([*robot["pos"][:2], lc.h])
                rsig = max(0.5 * np.linalg.norm(rpos - c.centre) / c.K[0, 0] for c in lc.registered_cams())
                body_m = [v / 1000 for v in cfg["robot"]["body_mm"]]
                # the body proves its cells empty only from pictures of it standing still
                if not (auto is not None and auto.driven_between(min(stamps), max(stamps))):
                    with span("robot body clears space"):
                        dyn.add_robot_box(now, robot["centre"], robot["yaw"], body_m, rsig)
                        tofmap.body(robot["centre"][:2], robot["yaw"], body_m, rsig,
                                    motion=auto.n_bursts if auto is not None else None, src=list(corners))
                with span("robot body: space proven empty"):
                    tofmap.occupied(robot["centre"][:2], robot["yaw"], body_m, rsig)
                if tof_rx is not None and near:
                    from .tof import sensor_ray
                    d_full = float(np.median([r["d"] for r in near])) / 1000
                    o, u = sensor_ray(cfg, robot["pos"], robot["yaw"])
                    with span("ToF beam clears space"):
                        dyn.add_tof_cone(now, o, u, d_full - tcfg["margin_mm"] / 1000,
                                         np.radians(tcfg["model_half_angle_deg"]), rsig)
                    # where it ended: the sensor's own map, once per distinct pose (tofmap.py)
                    with span("ToF wall map (hits, misses)"):
                        tofmap.observe(o, u, d_full, rsig, motion=auto.n_bursts if auto is not None else None,
                                       src=list(corners), pose=(np.asarray(robot["pos"][:2], float), float(robot["yaw"])))
            with span("points and confidence") as s_:
                P, conf = dyn.points_conf(now)
                s_["n"] = len(P)
            psig = np.zeros(len(P))
            for k, (p, a) in zip(idx[:2], sg):
                psig = np.maximum(psig, p + np.linalg.norm(P - cams[k].centre, axis=1) * a) if len(P) else psig
            points = [[*np.round(q, 4).tolist(), round(float(c_), 2), round(float(e), 3)]
                      for q, c_, e in zip(P, conf, psig)]
            with span("obstacles (cluster + hull)") as s_:
                meshes = dyn.obstacles(now)
                s_["n"] = len(P)
            with span("space: free / fog / unseen columns"):
                sp = dyn.space(z_top=min(hi[2], 1.0), t=now)
            if blanket_map is not None and blanket_map.ns is not None and plan_src["blankets"]:
                # blankets: plan on 2 cm columns (blankets.fine_space): at 5 cm the gaps closed
                from .blankets import fine_space
                sp = fine_space(sp)
            lap("map: obstacles + space")
            # --- the chance of touching something, for the robot centred on each floor column
            # (planner.hit_chance), whenever the robot is seen: the dashboard shows it, and the
            # plan to a clicked goal runs on it ---
            if robot is not None:
                # the point the planner plans for and the robot steers: where it turns on the
                # spot (AutoDrive.pivot, learnt from its own turns; the body centre without
                # AutoDrive). The footprint is rebuilt about it when the estimate moves 2 mm.
                ref_c = auto.pivot()[0] if auto is not None else body_geometry(cfg)["off"]
                if robot_foot is None or np.hypot(*(np.asarray(robot_foot.ref) - ref_c)) > 0.002:
                    robot_foot = planner.Footprint.from_cfg(cfg, ref=ref_c)
                c_, s_y = np.cos(robot["yaw"]), np.sin(robot["yaw"])
                ref_xy = [robot["pos"][0] + c_ * ref_c[0] - s_y * ref_c[1], robot["pos"][1] + s_y * ref_c[0] + c_ * ref_c[1]]
                robot["ref"] = np.round(ref_xy, 4).tolist()
                with span("points: chance each is real"):
                    Pc, prob_c = dyn.points_prob(now)    # same points; chance each is real
                # how far each may be off RELATIVE TO THE ROBOT (planner.relative_sigma): the
                # robot is placed with the same camera poses, so the cameras' absolute error
                # (psig, ~15 cm, what the map's blur shows) mostly moves both together. With
                # psig every 3 cm post became a 30 cm haze under 50% everywhere: it blocked
                # nothing, and the planner steered straight at it (7 Dec 2026).
                ps_c = np.zeros(len(Pc))
                if len(Pc) and len(idx) >= 2:
                    sig_all = [lc.pose_sigma(k) if lc.registered[k] and lc.sigma[k] is not None
                               else (0.0, 0.0) for k in range(len(cams))]
                    rw = [float(np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[1]))
                          if c is not None and lc.registered[k] else 0.0 for k, c in enumerate(corners)]
                    if sum(rw) > 0:
                        with span("uncertainty relative to the robot (Monte Carlo)", n=len(Pc)):
                            ps_c, mc = planner.relative_sigma(cams, sig_all, tuple(idx[:2]), Pc, robot["pos"], rw,
                                                              samples=True)
                        # the robot's body and ToF beam cut each corner's uncertainty sphere, and
                        # say which camera-pose hypotheses can't be right (planner.robot_clip).
                        # For the views and the record only: the planner already clips its
                        # objects by the same empty space (object_hit), so feeding it these
                        # too would count that evidence twice.
                        shapes = [(kind, p_) for t_, kind, p_ in dyn.robot_free
                                  if now - t_ <= dyn.map.max_age_s]
                        with span("robot evidence clips uncertainty", n=len(Pc)):
                            clip = planner.robot_clip(Pc, prob_c, mc, shapes)
                        clip["shapes"] = len(shapes)
                        clip["cam_names"] = {k: cams[k].name for k in clip["cams"]}
                        clip["cam_prior"] = clip["cams0"]
                        if len(points) == len(Pc):
                            for q_, pt in enumerate(points):
                                s0 = float(clip["sigma0"][q_])
                                ratio = float(clip["sigma"][q_]) / s0 if s0 > 0 else 1.0
                                pt += [round(float(ps_c[q_]) * ratio, 4), *np.round(clip["shift"][q_], 4).tolist(),
                                       round(float(clip["cut"][q_]), 3), round(float(clip["p"][q_]), 3)]
                rel_sigma = ps_c
                # the cameras' obstacles as rigid objects, their position uncertainty clipped
                # by space proven empty (planner.object_hit); their footprints, not just their
                # corner points: a box's middle is as solid as its corners
                with span("obstacles as objects", n=len(meshes)):
                    objs = planner_objects(meshes, Pc, prob_c, ps_c,
                                           drive_over=cfg["robot"].get("drive_over_mm", 10) / 1000)                         if plan_src["corners"] else []
                if blanket_map is not None:
                    # blankets fired from where the robot is now (blankets.py): solid, fog, spikes
                    with span("blankets fired from the robot"):
                        try:
                            b_objs, blanket_info = blanket_map.objects(robot, sp)
                        except Exception as e:
                            b_objs, blanket_info = [], dict(status=f"blankets: {e!r}")
                            print(blanket_info["status"])
                    if plan_src["blankets"]:
                        objs = objs + b_objs
                # blankets switched on but none fired yet (no edge map in the first minute or
                # so): nothing stands for unseen space, so the guess stays on until they come
                # (9 Dec: the robot drove before the first map, through unseen space taken as empty)
                no_blankets_yet = plan_src["blankets"] and not (blanket_map is not None and b_objs)
                if not plan_src["unknown"] and not no_blankets_yet:
                    # the planner's guess for the map's unknown columns, off: with blankets their
                    # fog (even odds) already stands for what nothing has seen, and floor outside
                    # the cameras' pictures / the room blocks
                    sp = dict(sp, unknown_prior=0.0)
                # the time-of-flight sensor's readings, each one thing somewhere on its arc
                # (tofmap.reading_objects): measured from the robot itself, so placed
                # relative to it within the robot's position noise
                rdg = tofmap.reading_objects() if plan_src["tof"] else []
                # where the robot has been, and where its beam passed on to a reading beyond,
                # nothing stands: those points leave every obstacle (tofmap.clear_objects)
                with span("space proven empty overrides the map"):
                    objs, n_cleared = tofmap.clear_objects(objs)
                if not plan_src.get("fog", False):
                    # fog (space nothing has seen) planned as clear: the route goes through it and
                    # the time-of-flight sensor finds out on the way, re-planning on what it hits.
                    # Counted at even odds, fog turned most of the floor both cameras see red (10 Dec)
                    # Only unseen space: blankets' low parts and low spikes are seen things (marked
                    # fog for their height) under the sensor's 17 cm, which it would never find
                    objs = [o for o in objs if o.get("kind") not in ("fog", "outside_room")]
                Pp, prob, ps = np.zeros((0, 3)), np.zeros(0), np.zeros(0)
                with span("hit chance per column"):
                    hazard = planner.hit_chance(sp, Pp, prob, ps, r_robot, objs, readings=rdg, foot=robot_foot)
                if os.environ.get("HQ_DUMP"):          # offline checks: this tick's planner inputs
                    import pickle
                    lo_, hi_ = float(os.environ.get("HQ_DUMP_FROM", "-inf")), float(os.environ.get("HQ_DUMP_TO", "inf"))
                    path_ = os.environ["HQ_DUMP"]
                    if os.path.isdir(path_):
                        path_ = os.path.join(path_, f"tick_{now:.2f}.pkl")
                    near_ = os.environ.get("HQ_DUMP_NEAR")      # "x,y,r": only with the robot within r of (x, y)
                    if near_ and robot is not None:
                        nx_, ny_, nr_ = map(float, near_.split(","))
                        lo_ = lo_ if np.hypot(robot["centre"][0] - nx_, robot["centre"][1] - ny_) <= nr_ else np.inf
                    gap_ = float(os.environ.get("HQ_DUMP_EVERY", "0"))   # s between dumps
                    if lo_ <= now <= hi_ and now - globals().get("_last_dump", -np.inf) >= gap_:
                      globals()["_last_dump"] = now
                      with open(path_, "wb") as f_:
                        pickle.dump(dict(sp=sp, objs=objs, rdg=rdg, robot=robot, t=now, foot=robot_foot, ref_xy=ref_xy,
                                         hazard=hazard, goal=None if auto is None else auto.goal), f_)
                if auto is not None and auto.goal is not None:
                    # --- plan to the clicked goal on this map, and drive one step along it.
                    # Turning costs what the robot's own bursts show it costs (AutoDrive) ---
                    tmr = auto.turn_m_per_rad()
                    plan = None
                    if plan_src.get("graph", True):
                        # routes along lines of equal hit chance (chance_graph); the grid search
                        # below stays the fallback, and is what runs with the switch off
                        with span("route search: equal-chance graph") as s_:
                            try:
                                plan = chance_graph.plan(sp, ref_xy, auto.goal, objs, robot_foot, planner.free_low(sp),
                                                         hazard, yaw=robot["yaw"], turn_m=tmr, free_rad=auto.turn,
                                                         r_robot=r_robot, cache=graph_cache, readings=rdg)
                                s_["n"] = plan.get("expanded")
                            except Exception as e:        # never take the loop down: the grid search runs
                                print(f"equal-chance graph failed: {e!r}; grid search instead")
                                plan = dict(path=None, status=f"equal-chance graph failed: {e!r}")
                    # The grid search runs only with the graph switched off, or when the graph
                    # search crashed. When the graph finds no way, the robot waits for more
                    # evidence: the grid search knows nothing of the lines, turns in 45 deg steps
                    # and returns a route even when every route is blocked, and its route ran the
                    # robot into the coffee jar (10 Dec, 06:00 run)
                    graph_said_no = plan is not None and plan.get("path") is None and "failed" not in plan["status"]
                    if graph_said_no:
                        plan["planner"] = "graph"
                    elif plan is None or plan.get("path") is None:
                        why = None if plan is None else plan["status"]
                        lines_ = None if plan is None else plan.get("graph")
                        with span("A* search") as s_:
                            plan = planner.plan(sp, Pp, prob, ps, ref_xy, auto.goal, r_robot, objects=objs, foot=robot_foot,
                                                pre=hazard, yaw=robot["yaw"], turn_m=tmr, free_rad=auto.turn,
                                                look_m=auto.lookahead)
                            s_["n"] = plan.get("expanded")
                        plan["planner"] = "grid"
                        if why is not None:
                            plan["status"] = f"{plan['status']} (grid search; equal-chance graph: {why})"
                            plan["graph"] = lines_
                    with span("re-plan record"):
                        plan_log.note(sp, plan, hazard, dict(robot, pos=ref_xy), auto.goal, time.time(), robot_foot.r_max,
                                      turn_m=tmr,
                                      free_rad=auto.turn, tof_cells=tofmap.near, objects=objs, tof_mm=tof_ahead)
                    # for the turn check: the obstacles' footprints (each point certain to be
                    # inside one), and each reading's arc with its share of its thing
                    foot = footprint_points(meshes).reshape(-1, 3)
                    gid = np.arange(len(foot))
                    Pn, wn, gn = [foot[:, :2]], [np.ones(len(foot))], [gid]
                    for q_, r_ in enumerate(rdg):
                        Pn.append(r_["xy"])
                        wn.append(r_["p"] * r_["share"])
                        gn.append(np.full(len(r_["xy"]), len(foot) + q_))
                    Pp_all = dict(P=np.concatenate(Pn), w=np.concatenate(wn), g=np.concatenate(gn))
            lap("plan")
            if auto is not None:
                near = None
                if plan is not None and robot is not None:
                    near = Pp_all if len(Pp_all["P"]) else None
                # mapping phase: with blankets as a source, nothing drives until the first edge
                # map's blankets are in (a goal clicked meanwhile is kept, and driven to then)
                mapping = blanket_map is not None and plan_src["blankets"] and blanket_map.ns is None
                if mapping:
                    auto.status = ("mapping: waiting for the first blankets; goal kept, driving starts "
                                   "after the first edge map" if auto.goal is not None else
                                   "mapping: waiting for the first blankets before driving")
                else:
                    with span("choose and send a burst"):
                        auto.step(robot, min(stamps), plan, sp["cell"], tof_mm=tof_ahead, near=near, tof_fresh=tof_fresh)
                lap("drive")
            space = dict(lo=sp["lo"], cell=sp["cell"], nx=sp["nx"], ny=sp["ny"],
                         h=np.round(sp["unknown_h"], 3).ravel().tolist(),
                         unseen=sp["unseen"].astype(int).ravel().tolist(),
                         src=sp["src"].astype(int).ravel().tolist(),
                         free=round(sp["free_frac"], 3), unknown=round(sp["unknown_frac"], 3),
                         unseen_frac=round(sp["unseen_frac"], 3),
                         robot_only=round(sp["robot_only_frac"], 3), robot_marks=sp["robot_marks"])
        elif dyn is None and len(idx) >= 2:
            # older silhouette hull (--hull): pixels differing from the background pictures.
            # Robot pixels say nothing about what's behind it, so they must NOT carve: mark
            # them foreground, then subtract the robot's own box from the hull.
            masks = [foreground_mask(im, b) | rp for im, b, rp in zip(imgs, bgs, robot_px)]
            robot_solid = None if robot_box is None else box_solid(robot_box)
            carve = [x for x in (robot_solid, free.solid() if free else None) if x is not None]
            subtract = None if not carve else (carve[0] if len(carve) == 1 else carve[0] + carve[1])
            meshes = visual_hull([cams[k] for k in idx], [masks[k] for k in idx], lo, hi, subtract=subtract)
            meshes = filter_parts(meshes, lo[2], robot, cfg)
            kern = np.ones((9, 9), np.uint8)
            for k in idx:
                segs[k] = detect_segments(grays[k], cv2.dilate(masks[k] & ~robot_px[k], kern))
            i, j = idx[:2]
            lines = match_and_triangulate(cams[i], segs[i], cams[j], segs[j], lo, hi,
                                          side_colours(imgs[i], segs[i]), side_colours(imgs[j], segs[j]))

        # --- what changed the map this tick, by method (provenance.py), and the ToF walls ---
        ch = dyn.take_changes() if dyn is not None else {}
        tch, tcounts = tofmap.take_changes()
        for k_, v_ in tch.items():
            ch.setdefault(k_, []).extend(v_)
        changes = provenance.summarise(ch, tcounts)
        if changes:
            change_log.append(dict(t=round(time.time(), 1), n={c["key"]: c["n"] for c in changes}))
            del change_log[:-20]
        Pw, pw, hw, mw, _ = tofmap.cells_with_hits()
        tof_cells = [[*np.round(q, 3).tolist(), round(float(p_), 3), int(h_), int(m_)]
                     for q, p_, h_, m_ in zip(Pw, pw, hw, mw)]
        shapes = list(getattr(dyn, "shape_tags", [])) if dyn is not None else []

        # --- each camera's picture. Plain (undistorted) every tick, with what HQ found in it
        # as data the dashboard draws over it, crisp at any size; HQ's own annotated picture
        # (camera_view: numbered matches, the other camera's view on the floor around the
        # frame) costs the loop ~0.5 s a tick, so it is drawn only for the OpenCV windows or
        # while the dashboard's developer view asks for it (server.wanted) ---
        map_ran = dyn is not None and lo is not None and len(idx) >= 2
        cam2d = {}
        for k, (c, im) in enumerate(zip(cams, imgs)):
            with span("JPEG encode (plain)"):
                ok_, jpg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok_:
                server.set_image(f"{c.name}_plain.jpg", jpg.tobytes())
            d2 = dict(marker=None if corners[k] is None else np.round(corners[k], 1).tolist(),
                      segments=len(lsd[k]), frame_age_s=round(time.time() - stamps[k], 2),
                      fps=round(streams[k].fps, 2))
            if map_ran and k in idx[:2]:
                w = idx[:2].index(k)
                d2["corners"] = np.round(np.asarray(dyn.last["corners"][w]).reshape(-1, 2)[:800]).astype(int).tolist()
                d2["matched"] = np.round(np.asarray(dyn.last["matched"][w]).reshape(-1, 2)[:400]).astype(int).tolist()
            cam2d[c.name] = d2
        annotated = [windows or debug or server.wanted(f"{c.name}.jpg") for c in cams]
        views = [None] * len(cams)
        if any(annotated):
            with span("numbered matches"):
                numbered = numbered_matches(cams, imgs, lsd, lc, dyn if map_ran else None, idx[:2] if map_ran else (),
                                            lo, hi)
            for k, (c, im) in enumerate(zip(cams, imgs)):
                if not annotated[k]:
                    continue
                if map_ran and k in idx[:2]:
                    w = idx[:2].index(k)
                    pts2d, matched = dyn.last["corners"][w], dyn.last["matched"][w]
                else:                                      # map not running: the raw detections
                    pts2d = detect_corners(grays[k], np.full(grays[k].shape, 255, np.uint8), 400, 0.01, 6)
                    matched = np.zeros((0, 2))
                fl = nf = None
                if map_ran and k in idx[:2] and "not_floor" in dyn.last:
                    fl, nf = dyn.last["floors"][w], dyn.last["not_floor"][w]
                with span("HQ's annotated picture"):
                    small = camera_view(im, c, lc, k, corners[k], lsd[k], pts2d, matched,
                                      points if lc.registered[k] else None,
                                      meshes if lc.registered[k] else (), robot, cfg, lo, hi,
                                      floor=fl, not_floor=nf, robot_mask=robot_px[k], numbered=numbered[k],
                                      others=other_views(cams, imgs, lc, k),
                                      tof_cells=tof_cells if lc.registered[k] else None)
                views[k] = small
                ok_, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok_:
                    server.set_image(f"{c.name}.jpg", jpg.tobytes())

        # --- what the placed cameras see, laid on the floor, under the map: only when asked
        # for. Not blurred by the cameras' pose uncertainty (that made it a smear that showed
        # nothing, ~10 cm and ~4.5 deg): the map and the robot are placed with the same poses,
        # so near the robot the pictures line up with the map far better than that (the same
        # reason as planner.relative_sigma). Where the two cameras disagree, things show
        # twice: the uncertainty, seen. ---
        floor_img = fp = None
        reg_k = [k for k, ok in enumerate(lc.registered) if ok]
        if reg_k and lo is not None and (windows or server.wanted("floor.png")):
            with span("pictures on the floor"):
                fp = floor_photo([cams[k] for k in reg_k], [imgs[k] for k in reg_k], lo, hi,
                                 [None] * len(reg_k))
            ok_, png = cv2.imencode(".png", fp)
            if ok_:
                server.set_image("floor.png", png.tobytes())
        if reg_k and lo is not None:
            floor_img = dict(url=f"/img/floor.png?v={int(time.time() * 10)}",
                             lo=[float(lo[0]), float(lo[1])], hi=[float(hi[0]), float(hi[1])])
        lap("pictures")

        dt = time.time() - t0
        tick_s = None if last_tick is None else round(t0 - last_tick, 2)
        last_tick = t0
        # numbers for the dashboard: accuracy, the planner's view, threads and links
        if robot is not None and rsig is not None:
            robot["sigma_m"] = round(float(rsig), 4)
        metrics = dict(
            point_sigma_abs_m=None if psig is None or not len(psig) else round(float(np.median(psig)), 3),
            point_sigma_rel_m=None if rel_sigma is None or not len(rel_sigma) else round(float(np.median(rel_sigma)), 3),
            point_conf_mean=None if not points else round(float(np.mean([q[3] for q in points])), 2),
            tof_cells_likely=int(sum(1 for q in tof_cells if q[3] > 0.5)),
            tof_cells_firm=int(sum(1 for q in tof_cells if q[3] > 0.8)))
        clip_s = None
        if clip is not None:
            cut = np.asarray(clip["cut"])
            clip_s = dict(corners=int(len(cut)), cut=int((cut > 0.05).sum()),
                          mass_cut=round(float(cut.mean()), 3) if len(cut) else 0.0,
                          shapes=clip["shapes"], ess=round(clip["ess"], 1), n=clip["n"],
                          cams={clip["cam_names"][k]: dict(
                              before_cm=round(100 * clip["cam_prior"][k][0], 2), after_cm=round(100 * v[0], 2),
                              before_deg=round(float(np.degrees(clip["cam_prior"][k][1])), 2),
                              after_deg=round(float(np.degrees(v[1])), 2)) for k, v in clip["cams"].items()})
        hz = None
        if hazard is not None and space is not None:
            # the chance from map evidence alone (the unknown-space guess is the fog layer's job),
            # at the robot's best heading: blocked = its turning point can't be there whichever
            # way the robot faces; some_headings = blocked facing some ways but not all (the
            # turn sweeps, shapes nb.., are the planner's alone)
            hp = np.asarray(hazard[1])[:robot_foot.nb]
            pb, pw = hp.min(0), hp.max(0)
            hz = dict(p=np.round(pb, 2).ravel().tolist(), prior=round(float(hazard[2]), 3),
                      blocked=np.flatnonzero(pb.ravel() > 0.5).tolist(),
                      some_headings=np.flatnonzero((pw.ravel() > 0.5) & (pb.ravel() <= 0.5)).tolist(),
                      footprint=dict(front=robot_foot.front, back=robot_foot.back, left=robot_foot.left,
                                     right=robot_foot.right, ref=list(robot_foot.ref))
                      if hasattr(robot_foot, "front") else None,
                      objects=[dict(xy=np.round(o["xy"].mean(0), 3).tolist(), h=round(float(o["h"]), 3),
                                    sigma=round(float(o["sigma"]), 3), p=round(float(o["p"]), 2),
                                    p_clipped=round(float(o.get("p_clipped", o["p"])), 2)) for o in objs])
        link = None
        if auto is not None and auto.link is not None:
            link = auto.link.status()
        threads = dict(scene_fit=bool(getattr(ev, "fitting", False)) if ev is not None else None,
                       http_requests=server.requests,
                       cams={st.name: dict(fps=round(st.fps, 2), age_s=round(time.time() - sp_, 2))
                             for st, sp_ in zip(streams, stamps)})
        scene = dict(
            floor_img=floor_img, cam_imgs=[c.name for c in cams],
            t=time.time(), robot=robot, tof=tof, livecal={**lc.status(), "settled": len(idx)},
            drive=None if auto is None else dict(
                status=auto.status, goal=None if auto.goal is None else np.round(auto.goal, 3).tolist(),
                path=None if plan is None or plan.get("path") is None else np.round(plan["path"], 3).tolist(),
                plan=None if plan is None else plan["status"],
                length_m=None if plan is None or plan.get("length") is None else round(plan["length"], 3),
                planner=None if plan is None else plan.get("planner", "grid"),
                graph=None if plan is None else plan.get("graph"),
                turn_m_per_rad=round(auto.turn_m_per_rad(), 3),
                # the circle turning on the spot sweeps: about the learnt turning point
                sweep=dict(pivot=np.round(auto.pivot()[0], 4).tolist(), turns=auto.pivot()[1],
                           r=None if auto.sweep()[1] is None else round(auto.sweep()[1], 3)),
                moves={k: len(v) for k, v in auto.moves.items()},
                decisions=plan_log.decisions[-10:]),
            meshes=[dict(v=np.round(v, 4).tolist(), f=f.tolist()) for v, f in meshes],
            lines=[[np.round(a, 4).tolist(), np.round(b, 4).tolist()] for a, b in lines + scene_edges(lc)],
            points=points, space=space, tof_cells=tof_cells, changes=changes, change_log=change_log,
            shapes=shapes, methods=provenance.METHODS, tof_obs=dict(counted=tofmap.n_obs, repeats=tofmap.n_repeat),
            stats=dict(proc_ms=round(dt * 1000), frame_skew_ms=round(skew * 1000), tick_s=tick_s,
                       fps={s.name: round(s.fps, 1) for s in streams},
                       timing=timing, timing_tree=tm.summary()),
            cam2d=cam2d, metrics=metrics, hazard=hz, link=link, threads=threads, clip=clip_s,
            mode=dict(replay=hasattr(streams[0], "done"), windows=bool(windows)),
            blankets=blanket_info,
            plan_sources=dict(plan_src, can_blankets=blanket_map is not None))
        server.set_scene(**scene)
        if history is not None:
            _history_row(history, lc, cams, robot, changes, points, meshes, metrics, tof, plan, timing, dyn, clip_s)
        lap("publish")
        tm.finish(1000 * (time.time() - t0))

        dbg = None
        if debug or rec is not None:
            from .record import debug_overlay
            dbg = [debug_overlay(img, m, sg) for img, m, sg in zip(imgs, masks, segs)]
        if rec is not None:
            rec.add(cams, imgs, dbg, dict(scene, frame_t=list(stamps), cameras=[
                dict(name=c.name, R=c.R.tolist(), t=c.t.tolist(), K=c.K.tolist())
                for c, ok in zip(cams, lc.registered) if ok]))
        if debug:
            for c, vis in zip(cams, dbg):
                cv2.imshow(c.name, vis)
        elif windows:              # live camera pictures, and the floor as the cameras see it
            for c, v in zip(cams, views):
                _show(c.name, v)
            if lo is not None:
                top, to_world = topdown_map(fp, lo, hi, space, points, robot, cfg, scene.get("drive"),
                                            tof_cells=tof_cells, changes=changes, shapes=shapes,
                                            tof_obs=scene["tof_obs"], legend=False)
                top_win = top.copy()                # the legend on the window, not on the 3D floor
                _map_legend(top_win, changes, tof_cells, shapes, scene["tof_obs"])
                _show(MAP_WIN, top_win)
                if MAP_WIN not in _clicks_set:      # clicks on the map send goals, like the viewer
                    def on_mouse(ev, u, v, flags, _):
                        if ev == cv2.EVENT_LBUTTONUP:
                            _clicks.append(dict(zip("xy", _clicks_world[0](u, v))))
                        elif ev == cv2.EVENT_RBUTTONUP:
                            _clicks.append(dict(clear=True))
                    cv2.setMouseCallback(MAP_WIN, on_mouse)
                    _clicks_set.add(MAP_WIN)
                _clicks_world[:] = [to_world]
                # the 3D map, orbitable, with the top-down map as its ground
                if _view3d[0] is None:
                    _view3d[0] = View3D()
                ext = max(hi[0] - lo[0], hi[1] - lo[1])
                drv = scene.get("drive") or {}
                L3, W3, H3 = (v / 1000 for v in cfg["robot"]["body_mm"])
                img3 = _view3d[0].render(
                    lo, hi, ground=top, ground_res=ext / 400 / 2, points=points, meshes=meshes,
                    robot=robot, body=(L3, W3, H3), cams=_cam_info(lc.registered_cams()),
                    beam=(tof or {}).get("beam"), goal=drv.get("goal"), lines=lines + scene_edges(lc),
                    tof_cells=tof_cells, changes=changes)
                _map_legend(img3, changes, tof_cells, shapes, scene["tof_obs"], scale=0.38)
                _view3d[0].show(img3)
        if debug or windows:
            # wait in the window loop, not time.sleep, so the windows stay responsive
            if cv2.waitKey(max(1, int(1000 * (period - (time.time() - t0))))) & 0xFF == ord("q"):
                break
        else:
            time.sleep(max(0.0, period - (time.time() - t0)))

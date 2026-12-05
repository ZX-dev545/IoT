"""Figures and footage for the iteration narrative (Footage/ITERATION_NARRATIVE.md).

Real lab (calib/): calibration coverage, robot stops, floor mapping, floor parallax,
epipolar ambiguity. Synthetic (tests/): the room, candidate clutter, the filter funnel,
the edge-direction test, filter impact charts, and a video of the corner map building
while a camera moves. Writes to ../Footage/virtual.
Run from the HQ folder:  python -m docs.iteration_figures [names...]
(matplotlib is broken in this Python (NumPy 2 ABI), so drawing is OpenCV + Pillow.)
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hq import cornerfilters as cf
from hq.app import robot_box_corners
from hq.calibrate import load_cameras, _solve_intrinsics
from hq.geometry import fundamental
from hq.parallax import floor_homography, refine_floor_homography, residual_map, parallax_mask
from hq.sparse3d import PointMap, _epi_dist
import tests.fake_cams as fc
import tests.corner_filters_sim as sim
from tests.synthetic import render

OUT = os.path.join("..", "Footage", "virtual")
FONT = "C:/Windows/Fonts/arial.ttf"
BOLD = "C:/Windows/Fonts/arialbd.ttf"
# OpenCV is BGR. Overlay colours: true = green, false = red, neutral = blue/orange.
GREEN, RED, BLUE, ORANGE, YELLOW, WHITE = (60, 200, 60), (60, 60, 235), (224, 125, 37), (48, 114, 244), (0, 220, 255), (255, 255, 255)
INK, INK2, SURF, GRID = (25, 25, 25), (102, 102, 102), (255, 255, 255), (225, 225, 225)


# --- drawing helpers ----------------------------------------------------------------------

def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def text(img, xy, s, size=18, color=INK, bold=False, anchor="la", bg=None):
    """Draw text on a BGR image with Pillow (OpenCV's fonts are poor)."""
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    f = font(size, bold)
    if bg is not None:
        box = d.textbbox(xy, s, font=f, anchor=anchor)
        d.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=bg[::-1])
    d.text(xy, s, font=f, fill=color[::-1], anchor=anchor)
    img[:] = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    return img


def titled(img, title, sub=None, w=None):
    """Panel with a title strip above it."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    subs = sub.split("\n") if sub else []
    h = 34 + 22 * len(subs) + (4 if subs else 0)
    out = np.full((img.shape[0] + h, img.shape[1], 3), 255, np.uint8)
    out[h:] = img
    text(out, (8, 6), title, 20, INK, True)
    for k, s_ in enumerate(subs):
        text(out, (8, 32 + 22 * k), s_, 16, INK2)
    return out


def grid(panels, cols, gap=10):
    rows = [panels[i:i + cols] for i in range(0, len(panels), cols)]
    W = max(sum(p.shape[1] for p in r) + gap * (len(r) - 1) for r in rows)
    out = []
    for r in rows:
        h = max(p.shape[0] for p in r)
        row = np.full((h, W, 3), 255, np.uint8)
        x = 0
        for p in r:
            row[:p.shape[0], x:x + p.shape[1]] = p
            x += p.shape[1] + gap
        out.append(row)
        out.append(np.full((gap, W, 3), 255, np.uint8))
    return np.vstack(out[:-1])


def page(body, title, caption=None, pad=20):
    h = 56 + (8 + 22 * len(caption.split("\n")) if caption else 0)
    out = np.full((body.shape[0] + h + pad, body.shape[1] + 2 * pad, 3), 255, np.uint8)
    out[h:h + body.shape[0], pad:pad + body.shape[1]] = body
    text(out, (pad, 14), title, 26, INK, True)
    for k, c_ in enumerate(caption.split("\n") if caption else []):
        text(out, (pad, 50 + 22 * k), c_, 17, INK2)
    return out


def save(name, img):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 92] if p.endswith(".jpg") else [])
    print("wrote", p)


def dot(img, p, c, r=4, t=-1):
    cv2.circle(img, tuple(np.round(p).astype(int)), r, c, t, cv2.LINE_AA)


def line(img, a, b, c, t=1):
    cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), c, t, cv2.LINE_AA)


def clip_line(l, w, h):
    """Image line ax+by+c=0 -> two endpoints across the image."""
    a, b, c = l
    if abs(b) > abs(a):
        return np.array([0, -c / b]), np.array([w, -(c + a * w) / b])
    return np.array([-c / a, 0]), np.array([-(c + b * h) / a, h])


# --- real lab ----------------------------------------------------------------------------

def real():
    cfg = json.load(open("config.json"))
    cfg["calib_dir"] = "calib"
    c1, c2 = load_cameras(cfg)
    im1, im2 = cv2.imread("calib/cam1_background.png"), cv2.imread("calib/cam2_background.png")
    return cfg, c1, c2, im1, im2, cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY)


def views(path):
    d = np.load(path)
    n = sum(1 for k in d.files if k.startswith("o"))
    return [d[f"o{i}"].astype(np.float32) for i in range(n)], [d[f"i{i}"].astype(np.float32) for i in range(n)]


def fig_intrinsics():
    runs = [("cam1, run 1", "calib/cam1_views_run1.npz", "camera hand-held, wobbling"),
            ("cam1, final", "calib/cam1_views.npz", "camera still, board moved, edges topped up"),
            ("cam2", "calib/cam2_views.npz", "camera still")]
    panels = []
    for name, path, how in runs:
        objs, imgs = views(path)
        rms, K, dist, sd = _solve_intrinsics(objs, imgs, (800, 600))
        canvas = np.full((600, 800, 3), 245, np.uint8)
        for x in range(0, 800, 100):
            cv2.line(canvas, (x, 0), (x, 600), GRID, 1)
        for y in range(0, 600, 100):
            cv2.line(canvas, (0, y), (800, y), GRID, 1)
        errs = []
        for o, i in zip(objs, imgs):
            ok, rv, tv = cv2.solvePnP(o, i, K, dist)
            pr, _ = cv2.projectPoints(o, rv, tv, K, dist)
            e = np.linalg.norm(pr.reshape(-1, 2) - i.reshape(-1, 2), axis=1)
            errs.append(e)
            for p, ee in zip(i.reshape(-1, 2), e):
                # sequential blue ramp: light = small error, dark = large (clipped at 2 px)
                f = min(ee / 2.0, 1.0)
                col = tuple(int(v) for v in (np.array([245, 210, 170]) * (1 - f) + np.array([120, 45, 10]) * f))
                dot(canvas, p, col, 3)
        cv2.rectangle(canvas, (0, 0), (799, 599), (180, 180, 180), 1)
        cv2.drawMarker(canvas, (int(K[0, 2]), int(K[1, 2])), ORANGE, cv2.MARKER_CROSS, 30, 2)
        text(canvas, (int(K[0, 2]) + 10, int(K[1, 2]) + 8), "principal point", 15, INK2)
        e = np.concatenate(errs)
        sub = (f"{len(objs)} views, {how}\nRMS {rms:.2f} px · fx {K[0, 0]:.0f} · fy {K[1, 1]:.0f} · "
               f"cx {K[0, 2]:.0f} ± {sd[2]:.1f} · cy {K[1, 2]:.0f} ± {sd[3]:.1f}")
        panels.append(titled(cv2.resize(canvas, (560, 420), interpolation=cv2.INTER_AREA), name, sub))
    key = np.full((40, 560, 3), 255, np.uint8)
    for k in range(200):
        f = k / 199
        col = tuple(int(v) for v in (np.array([245, 210, 170]) * (1 - f) + np.array([120, 45, 10]) * f))
        cv2.line(key, (150 + k, 12), (150 + k, 28), col, 1)
    text(key, (8, 10), "corner reprojection error", 15, INK2)
    text(key, (360, 10), "0 px → 2+ px", 15, INK2)
    body = grid(panels + [key], 3)
    save("fig01_intrinsics_coverage.jpg",
         page(body, "Lens calibration: where the ChArUco corners landed, and how well each fits",
              "Rolling shutter: a wobbling camera shears the image, which shows up as bias in fy and cy. "
              "Holding the camera still and moving the board fixed it."))


def fig_stops():
    cfg, c1, c2, im1, im2, g1, g2 = real()
    d = np.load("calib/stops.npz")
    stops, h = d["stops"], float(d["marker_height_mm"]) / 1000
    pts, a = [], [im1.copy(), im2.copy()]
    for k, st in enumerate(stops):
        X = []
        for v, (c, corners) in enumerate(zip((c1, c2), st)):
            cv2.polylines(a[v], [corners.astype(np.int32)], True, YELLOW, 2, cv2.LINE_AA)
            ctr = corners.mean(0)
            text(a[v], tuple(ctr + [8, -8]), str(k + 1), 14, WHITE, True, bg=(40, 40, 40))
            r = c.ray(ctr[None])[0]
            s = (h - c.centre[2]) / r[2]
            X.append(c.centre + s * r)
        pts.append(X)
    pts = np.array(pts)                         # (n, 2 cams, 3)
    dis = np.linalg.norm(pts[:, 0, :2] - pts[:, 1, :2], axis=1)
    # top-down plan: camera footprints on the floor, the stops, the cameras
    allxy = np.vstack([pts.reshape(-1, 3)[:, :2], [c1.centre[:2], c2.centre[:2]]])
    lo_, hi_ = allxy.min(0) - 0.35, allxy.max(0) + 0.35
    S = 580 / (hi_ - lo_).max()
    org = lo_
    plan = np.full((620, 620, 3), 255, np.uint8)
    to = lambda xy: tuple(np.round((np.asarray(xy)[:2] - org) * S * [1, -1] + [20, 600]).astype(int))
    for gx in np.arange(np.floor(lo_[0] * 2) / 2, hi_[0] + 0.6, 0.5):
        cv2.line(plan, to((gx, lo_[1] - 1)), to((gx, hi_[1] + 1)), GRID, 1)
    for gy in np.arange(np.floor(lo_[1] * 2) / 2, hi_[1] + 0.6, 0.5):
        cv2.line(plan, to((lo_[0] - 1, gy)), to((hi_[0] + 1, gy)), GRID, 1)
    for c, col in ((c1, BLUE), (c2, ORANGE)):
        corners = np.array([[0, 0], [799, 0], [799, 599], [0, 599]], float)
        r = c.ray(corners)
        F = c.centre + ((0 - c.centre[2]) / r[:, 2])[:, None] * r
        cv2.polylines(plan, [np.array([to(p) for p in F])], True, col, 2, cv2.LINE_AA)
        cv2.circle(plan, to(c.centre), 9, col, -1, cv2.LINE_AA)
        text(plan, (to(c.centre)[0] + 12, to(c.centre)[1] - 10),
             f"{c.name} ({c.centre[2]:.2f} m up)", 16, INK, True)
    for p, e in zip(pts.mean(1), dis):
        cv2.circle(plan, to(p), 5, (30, 30, 30), -1, cv2.LINE_AA)
    body = grid([titled(cv2.resize(a[0], (560, 420)), "cam1: the 35 robot stops"),
                 titled(cv2.resize(a[1], (560, 420)), "cam2: the same stops"),
                 titled(cv2.resize(plan, (420, 420)), "Solved layout (plan, 0.5 m grid)",
                        f"outlines: floor each camera sees; black: stops\nthe two cameras place stops {1000 * np.median(dis):.0f} mm apart (median)")], 3)
    save("fig02_extrinsics_stops.jpg",
         page(body, "Camera poses from robot stops (bundle adjustment, 0.79 px RMS)",
              "The A4 marker was placed at 35 spots on the lab floor; both camera poses were solved "
              "so every stop's corners reproject onto what each camera saw."))


def checker(a, b, n=50):
    yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
    m = ((yy // n + xx // n) % 2 == 0)[..., None]
    return np.where(m, a, b)


def fig_floor_mapping():
    cfg, c1, c2, im1, im2, g1, g2 = real()
    H0 = floor_homography(c1, c2)
    H, n = refine_floor_homography(g1, g2, H0)
    panels = []
    for HH, lab in ((H0, "From the marker poses"), (H, f"Refined on floor texture ({n} matches)")):
        w = cv2.warpPerspective(im1, HH, (800, 600))
        valid = cv2.warpPerspective(np.full(g1.shape, 255, np.uint8), HH, (800, 600)) > 0
        c = checker(w, im2)
        c[~valid] = (0.35 * im2[~valid]).astype(np.uint8)
        panels.append(titled(cv2.resize(c, (640, 480)), lab,
                             "Tiles alternate cam1 warped onto the floor / cam2. Seams = mismatch."))
    # zooms as a red/cyan overlay: red = cam1 warped, cyan = cam2; misalignment = colour fringes
    def ana(HH, y, x):
        hp = lambda g: g.astype(float) - cv2.GaussianBlur(g.astype(float), (0, 0), 6)   # lighting removed
        w = hp(cv2.warpPerspective(g1, HH, (800, 600)))[y:y + 160, x:x + 200]
        c = hp(g2)[y:y + 160, x:x + 200]
        nrm = lambda v: np.clip((v - np.percentile(v, 2)) / max(np.percentile(v, 98) - np.percentile(v, 2), 1) * 255, 0, 255)
        return np.dstack([nrm(c), nrm(c), nrm(w)]).astype(np.uint8)
    floor = (cv2.erode((cv2.warpPerspective(np.full(g1.shape, 255, np.uint8), H, (800, 600)) > 0).astype(np.uint8),
                       np.ones((41, 41), np.uint8)) > 0) & (cv2.dilate(parallax_mask(g1, g2, H)[0], np.ones((41, 41), np.uint8)) == 0)
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(g2, (0, 0), 1.5), cv2.CV_32F))
    best = None
    for y in range(0, 440, 20):
        for x in range(0, 600, 20):
            if floor[y:y + 160, x:x + 200].mean() > 0.98:
                sc = lap[y:y + 160, x:x + 200].sum()
                best = (sc, y, x) if best is None or sc > best[0] else best
    _, ys, xs = best
    z = [cv2.resize(ana(HH, ys, xs), (400, 320), interpolation=cv2.INTER_CUBIC) for HH in (H0, H)]
    panels += [titled(z[0], "Zoom: marker poses", "red: cam1 warped, cyan: cam2; fringes = mismatch"),
               titled(z[1], "Zoom: texture refined", "fringes gone: features line up (grey)")]
    body = grid(panels[:2], 2)
    body2 = grid(panels[2:], 2)
    body = np.vstack([body, np.full((10, body.shape[1], 3), 255, np.uint8),
                      cv2.copyMakeBorder(body2, 0, 0, 0, body.shape[1] - body2.shape[1], cv2.BORDER_CONSTANT, value=SURF)])
    save("fig03_floor_mapping.jpg",
         page(body, "Mapping one camera's floor onto the other's",
              "The floor is a plane, so a 3x3 homography maps cam1's floor pixels into cam2. "
              "The marker calibration gets it within ~5 px; matching floor texture closes the gap."))
    return H


def heat(res, vmax=1.0):
    f = np.clip(res / vmax, 0, 1)
    lo, hi = np.array([250, 240, 230], float), np.array([110, 40, 5], float)   # light -> dark blue
    return (lo * (1 - f[..., None]) + hi * f[..., None]).astype(np.uint8)


def fig_real_parallax():
    cfg, c1, c2, im1, im2, g1, g2 = real()
    H, _ = refine_floor_homography(g1, g2, floor_homography(c1, c2))
    res, over, wi = residual_map(g1, g2, H)
    m, _ = parallax_mask(g1, g2, H)
    hm = heat(res)
    hm[~over] = 255
    ov = im2.copy()
    ov[m > 0] = (0.45 * ov[m > 0] + np.array(ORANGE) * 0.55).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, cs, -1, ORANGE, 2, cv2.LINE_AA)
    ov[~over] = (0.4 * ov[~over]).astype(np.uint8)
    body = grid([titled(cv2.resize(cv2.cvtColor(wi, cv2.COLOR_GRAY2BGR), (520, 390)), "cam1 warped onto the floor",
                        "as cam2 would see it if everything were floor"),
                 titled(cv2.resize(im2, (520, 390)), "cam2", "what cam2 actually sees"),
                 titled(cv2.resize(hm, (520, 390)), "Disagreement", "dark = doesn't match the floor model"),
                 titled(cv2.resize(ov, (520, 390)), "Not floor (orange)",
                        f"{100 * (m > 0)[over].mean():.1f}% of the shared view; dim = only one camera sees it")], 2)
    save("fig04_real_parallax.jpg",
         page(body, "Finding obstacles without a background picture: floor parallax",
              "Anything standing up breaks the floor mapping. Here it flags the bench edge; the bin and most of the "
              "bench are outside cam1's view, so there is no evidence there."))


def fig_real_epipolar():
    cfg, c1, c2, im1, im2, g1, g2 = real()
    F = fundamental(c1, c2)
    p1 = cf.detect_corners(g1, np.full_like(g1, 255), 2000, 0.005, 4)
    p2 = cf.detect_corners(g2, np.full_like(g2, 255), 2000, 0.005, 4)
    rng = np.random.default_rng(3)
    pick = p1[rng.choice(len(p1), 200, replace=False)]
    # keep picks whose epipolar segment (floor..1 m) lands inside cam2
    cols = [BLUE, ORANGE, (148, 184, 0), (172, 127, 238)]
    a, b = im1.copy(), im2.copy()
    chosen = []
    for p in pick:
        r = c1.ray(p[None])[0]
        ends = [c1.centre + ((z - c1.centre[2]) / r[2]) * r for z in (0.0, 1.0)]
        uv, zc = c2.project(np.array(ends))
        if np.all(zc > 0) and np.all((uv > 20) & (uv < [780, 580])) and np.linalg.norm(uv[0] - uv[1]) > 120:
            if all(np.linalg.norm(p - q) > 150 for q, _ in chosen):
                chosen.append((p, uv))
        if len(chosen) == 4:
            break
    counts = []
    for (p, uv), col in zip(chosen, cols):
        dot(a, p, col, 9)
        dot(a, p, WHITE, 9, 2)
        l = F @ np.r_[p, 1]
        e0, e1 = clip_line(l, 800, 600)
        line(b, e0, e1, col, 1)
        line(b, uv[0], uv[1], col, 3)
        d = _epi_dist(F, p[None], p2)[0]
        # along the segment only
        t = np.clip(((p2 - uv[0]) @ (uv[1] - uv[0])) / np.sum((uv[1] - uv[0]) ** 2), -1, 2)
        near = p2[(d < 2) & (t >= 0) & (t <= 1)]
        counts.append(len(near))
        for q in near:
            dot(b, q, col, 5, 2)
        text(b, tuple(uv[1] + [6, -6]), "1 m up", 14, WHITE, bg=(40, 40, 40))
        text(b, tuple(uv[0] + [6, 6]), "floor", 14, WHITE, bg=(40, 40, 40))
    body = grid([titled(cv2.resize(a, (640, 480)), "cam1: four corners picked",
                        "each is a ray: depth unknown"),
                 titled(cv2.resize(b, (640, 480)), "cam2: where each could be",
                        f"thick = floor to 1 m up; circles = corners on it ({', '.join(map(str, counts))})")], 2)
    save("fig05_real_epipolar.jpg",
         page(body, "Why matching corners is hard: the epipolar line",
              "A cam1 pixel can only appear on its line in cam2; where along it gives the depth. This plain lab floor puts "
              "few corners on each floor-to-1 m segment; the blotchy synthetic floor puts dozens (fig07)."))


# --- synthetic ---------------------------------------------------------------------------

def scene(seed=1):
    rng = np.random.default_rng(seed)
    boxes = sim.random_boxes(rng)
    cams = fc.cameras()
    c1, c2, c3 = cams["cam1"], cams["cam2"], sim.cam("cam3", sim.EYE3)
    g = [sim.view(c, boxes, 7 + k) for k, c in enumerate((c1, c2, c3))]
    return boxes, (c1, c2, c3), g


def plan_view(boxes, cams, pts=None, size=420, S=100, labels=True):
    org = np.array([-1.1, -1.1])
    img = np.full((size, size, 3), 255, np.uint8)
    to = lambda xy: tuple(np.round((np.asarray(xy)[:2] - org) * S * [1, -1] + [0, size]).astype(int))
    cv2.rectangle(img, to((-0.2, -0.2)), to((2.3, 2.3)), GRID, 1)
    for lo, hi in boxes:
        cv2.rectangle(img, to(lo), to(hi), (150, 150, 150), -1)
    if pts is not None:
        for p, c in pts:
            cv2.circle(img, to(p), 3, c, -1, cv2.LINE_AA)
    for c, col in zip(cams, (BLUE, ORANGE, (148, 184, 0))):
        C = c.centre
        f = c.R[2]
        cv2.circle(img, to(C), 8, col, -1, cv2.LINE_AA)
        cv2.arrowedLine(img, to(C), to(C + 0.5 * f / np.linalg.norm(f[:2])), col, 2, cv2.LINE_AA, tipLength=0.25)
        if labels:
            text(img, (to(C)[0], to(C)[1] - 12), c.name, 14, INK, True, anchor="md")
    return img


def fig_synthetic_room():
    boxes, cams, g = scene()
    pan = [titled(cv2.resize(cv2.cvtColor(x, cv2.COLOR_GRAY2BGR), (440, 330)), c.name,
                  "virtual, 800x600, same lens as the real cameras" if k == 0 else None)
           for k, (c, x) in enumerate(zip(cams, g))]
    pan.append(titled(cv2.resize(plan_view(boxes, cams), (330, 330)), "Plan view", "boxes grey"))
    save("fig06_synthetic_room.jpg",
         page(grid(pan, 4), "The virtual room used for testing",
              "Plain boxes on a blotchy floor texture: the hard case (no texture on the obstacles). "
              "cam3 is only used to measure what a third camera would add."))


def candidates_for(boxes, cams, g):
    c1, c2, c3 = cams
    res1, res2, m1, m2, _ = sim.prepare(c1, c2, g[0], g[1])
    cand = cf.candidates(c1, g[0], m1, c2, g[1], m2, sim.LO, sim.HI)
    lab = sim.truth(cand, c1, c2, sim.top_corners(boxes))
    return cand, lab, res1, res2, m1, m2


def fig_clutter():
    boxes, cams, g = scene()
    c1, c2, _ = cams
    cand, lab, res1, res2, m1, m2 = candidates_for(boxes, cams, g)
    a, b = (cv2.cvtColor(x, cv2.COLOR_GRAY2BGR) for x in g[:2])
    # one true corner and all of its candidate partners
    k = np.nonzero(lab >= 0)[0][0]
    i = cand["i"][k]
    F = fundamental(c1, c2)
    e0, e1 = clip_line(F @ np.r_[cand["p1"][i], 1], 800, 600)
    line(b, e0, e1, YELLOW, 1)
    for kk in np.nonzero(cand["i"] == i)[0]:
        dot(b, cand["p2"][cand["j"][kk]], GREEN if lab[kk] >= 0 else RED, 6, 2)
    dot(a, cand["p1"][i], GREEN, 7, 2)
    nk = (cand["i"] == i).sum()
    # all candidates in cam2
    allc = cv2.cvtColor(g[1], cv2.COLOR_GRAY2BGR)
    tint = allc.copy()
    tint[m2 == 0] = (0.5 * tint[m2 == 0]).astype(np.uint8)
    for kk in np.argsort(lab >= 0):
        dot(tint, cand["p2"][cand["j"][kk]], GREEN if lab[kk] >= 0 else RED, 3 if lab[kk] < 0 else 5)
    body = grid([titled(cv2.resize(a, (520, 390)), "cam1: one box corner"),
                 titled(cv2.resize(b, (520, 390)), f"cam2: its line holds {nk} candidates",
                        "green = the right one, red = wrong"),
                 titled(cv2.resize(tint, (520, 390)), f"All {len(lab)} candidate pairs",
                        f"{(lab >= 0).sum()} true. Bright = not-floor search area")], 3)
    save("fig07_candidate_clutter.jpg",
         page(body, "Corner matching, first attempt: drowned in candidates",
              "Pairs on the epipolar line that triangulate inside the room. Descriptors (SIFT) can't pick the "
              "right one: a box corner's background differs between views."))


def fig_funnel():
    boxes, cams, g = scene()
    c1, c2, c3 = cams
    cand, lab, res1, res2, m1, m2 = candidates_for(boxes, cams, g)
    s1, s2 = cf.segments(g[0]), cf.segments(g[1])
    ncc = cf.ncc_scores(cand, c1, c2, g[0], g[1], res2)
    keep = np.ones(len(lab), bool)
    steps = [("All candidates", keep.copy())]
    keep &= cf.floor_filter(cand, res1, res2)
    steps.append(("+ not floor in either view", keep.copy()))
    sub = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(lab) else v) for k, v in cand.items()}
    e = cf.edge_filter(sub, c1, c2, s1, s2)
    keep[np.nonzero(keep)[0][~e]] = False
    steps.append(("+ edge directions agree", keep.copy()))
    keep &= ncc > 0.6
    steps.append(("+ warped patches correlate", keep.copy()))
    keep = cf.mutual_best(cand, ncc, keep)
    steps.append(("+ best partner, both ways", keep.copy()))
    T = sim.top_corners(boxes)
    pan = []
    for k, (name, kp) in enumerate(steps):
        im = cv2.cvtColor(g[1], cv2.COLOR_GRAY2BGR)
        idx = np.nonzero(kp)[0]
        for kk in idx[np.argsort(lab[idx] >= 0)]:
            dot(im, cand["p2"][cand["j"][kk]], GREEN if lab[kk] >= 0 else RED, 5 if lab[kk] >= 0 else 3)
        t, f = (lab[kp] >= 0).sum(), (lab[kp] < 0).sum()
        pan.append(titled(cv2.resize(im, (400, 300)), name,
                          f"{t} true, {f} false; {len(set(lab[kp][lab[kp] >= 0]))} box corners"))
    pts = [(cand["X"][k_], GREEN if lab[k_] >= 0 else RED) for k_ in np.nonzero(keep)[0]]
    pan.append(titled(cv2.resize(plan_view(boxes, cams[:2], pts), (300, 300)), "Result in 3D (plan)",
                      "dots = triangulated corners"))
    save("fig08_filter_funnel.jpg",
         page(grid(pan, 3), "Rejecting false matches, cheapest test first (cam2 shown)",
              "Green = a real box corner, red = a false pairing. One scene; numbers over 8 scenes are in fig10."))


def fig_edge_test():
    boxes, cams, g = scene()
    c1, c2, _ = cams
    cand, lab, res1, res2, m1, m2 = candidates_for(boxes, cams, g)
    s1, s2 = cf.segments(g[0]), cf.segments(g[1])
    keep_f = cf.floor_filter(cand, res1, res2)
    e_ok = cf.edge_filter(cand, c1, c2, s1, s2)
    kt = np.nonzero((lab >= 0) & e_ok)[0][0]
    kf = np.nonzero((lab < 0) & keep_f & ~e_ok & (cand["i"] == cand["i"][kt]))[0]
    kf = kf[0] if len(kf) else np.nonzero((lab < 0) & keep_f & ~e_ok)[0][0]
    pan = []
    for k, verdict in ((kt, "true pair: predictions run along the real edges"),
                       (kf, "false pair: predictions match nothing")):
        i, j, X = cand["i"][k], cand["j"][k], cand["X"][k]
        p1, p2 = cand["p1"][i], cand["p2"][j]
        a, b = (cv2.cvtColor(x, cv2.COLOR_GRAY2BGR) for x in g[:2])
        for q in cf.edges_at(s1, p1):
            line(a, p1, q, BLUE, 2)
            n = c1.line_plane(p1, q)[:3]
            hyps = [("horizontal", np.cross(n, cf.Z))]
            if abs(n @ cf.Z) < np.sin(np.radians(8)):
                hyps.append(("vertical", cf.Z))
            for nm, d in hyps:
                uv, _ = c2.project(np.array([X, X + 0.06 * d / np.linalg.norm(d)]))
                v = uv[1] - uv[0]
                v = v / np.linalg.norm(v) * 40
                line(b, p2 - v, p2 + v, BLUE, 2)
        for q in cf.edges_at(s2, p2):
            line(b, p2, q, YELLOW, 2)
        dot(a, p1, GREEN if lab[k] >= 0 else RED, 5)
        dot(b, p2, GREEN if lab[k] >= 0 else RED, 5)
        crop = lambda im, p: cv2.resize(im[int(max(p[1] - 60, 0)):int(p[1] + 60), int(max(p[0] - 80, 0)):int(p[0] + 80)],
                                        (480, 360), interpolation=cv2.INTER_CUBIC)
        pan += [titled(crop(a, p1), "cam1", "blue: edges leaving the corner"),
                titled(crop(b, p2), "cam2, " + ("true" if lab[k] >= 0 else "false") + " pair",
                       verdict + "\nblue: predicted, yellow: seen")]
    save("fig09_edge_test.jpg",
         page(grid(pan, 2), "The edge-direction test",
              "3D edges assumed vertical or horizontal; at the candidate's depth,\n"
              "cam1's edges predict which way the edges leave the corner in cam2."))


def chart_bars(rows, title, caption, legend, fname, unit="%", width=1100):
    """Grouped horizontal bars. rows: (label, [v1, v2], note)."""
    bar_h, gap, top, left = 16, 14, 90, 250
    plot_w = width - left - 170
    h = top + len(rows) * (2 * bar_h + 2 + gap) + 50
    img = np.full((h, width, 3), 255, np.uint8)
    text(img, (20, 14), title, 24, INK, True)
    text(img, (20, 48), caption, 16, INK2)
    cols = [BLUE, ORANGE]
    x = 20
    for c, l in zip(cols, legend):
        cv2.rectangle(img, (left + x, 74), (left + x + 14, 86), c, -1)
        text(img, (left + x + 20, 72), l, 15, INK)
        x += 260
    for v in (0, 25, 50, 75, 100):
        xx = left + int(plot_w * v / 100)
        cv2.line(img, (xx, top + 6), (xx, h - 40), GRID, 1)
        text(img, (xx, h - 34), f"{v}{unit}", 14, INK2, anchor="ma")
    y = top + 10
    for lab, vals, note in rows:
        text(img, (left - 12, y + bar_h), lab, 16, INK, anchor="rm")
        for k, v in enumerate(vals):
            yy = y + k * (bar_h + 2)
            w = max(int(plot_w * v / 100), 2)
            cv2.rectangle(img, (left, yy), (left + w, yy + bar_h), cols[k], -1)
            text(img, (left + w + 6, yy + bar_h // 2), f"{v:g}{unit}", 14, INK, anchor="lm")
        text(img, (left + plot_w + 60, y + bar_h), note, 14, INK2, anchor="lm")
        y += 2 * bar_h + 2 + gap
    save(fname, img)


def fig_charts():
    # tests/corner_filters_sim.py, 8 scenes, 5 Dec 2026: 56 true vs 10963 false pairs
    rows = [("Not floor in either view", [98, 36.6], "0.2 ms"),
            ("Edge directions (1 edge)", [91, 1.4], "108 ms"),
            ("Edge directions (2 edges)", [61, 0.2], "118 ms"),
            ("Object-side brightness", [52, 19.9], "17 ms"),
            ("Plane-warped patch NCC", [98, 16.0], "255 ms"),
            ("SIFT descriptor", [0, 0.2], "49 ms"),
            ("Best partner, both ways", [54, 5.8], "1 ms"),
            ("Third camera sees it", [71, 2.2], "14 ms")]
    chart_bars(rows, "Each filter alone: what it keeps",
               "8 random scenes, 56 true vs 10,963 false candidate pairs. A good filter keeps the blue bar long "
               "and the orange bar short. Right: time per scene.",
               ["true pairs kept", "false pairs kept"], "fig10_filters_alone.png")
    # chained: false pairs left (log) and corners found
    steps = [("All candidates", 56, 10963), ("+ not floor", 55, 4007), ("+ edge directions", 50, 82),
             ("+ patch NCC", 49, 30), ("+ best partner", 31, 6)]
    width, left, top = 1100, 250, 90
    plot_w = width - left - 120
    h = top + len(steps) * 48 + 60
    img = np.full((h, width, 3), 255, np.uint8)
    text(img, (20, 14), "Chained: false pairs left after each step (log scale)", 24, INK, True)
    text(img, (20, 48), "Two cameras, 8 scenes. Labels: true pairs left / false pairs left / precision.", 16, INK2)
    lx = lambda v: left + int(plot_w * np.log10(max(v, 1)) / 4.2)
    for v in (1, 10, 100, 1000, 10000):
        cv2.line(img, (lx(v), top), (lx(v), h - 46), GRID, 1)
        text(img, (lx(v), h - 40), f"{v:,}", 14, INK2, anchor="ma")
    y = top + 6
    for lab, t, f in steps:
        text(img, (left - 12, y + 12), lab, 16, INK, anchor="rm")
        cv2.rectangle(img, (left, y), (lx(f), y + 24), ORANGE, -1)
        text(img, (lx(f) + 8, y + 12), f"{t} / {f:,} / {100 * t / (t + f):.1f}%", 15, INK, anchor="lm")
        y += 48
    save("fig11_filter_chain.png", img)
    chart_bars([("Nothing moved", [100, 83], ""), ("Camera 2 moved 15 cm", [93, 63], "")],
               "Map tracking: do points come back next time?",
               "Share of 3D points seen again within 2 cm. False matches repeat while the cameras stay put; "
               "moving a camera makes them scatter.",
               ["real corners", "false matches"], "fig12_map_tracking.png")


# --- virtual footage -----------------------------------------------------------------------

def video(seconds=36, hz=2, fps=4):
    """Robot stop-and-go in the virtual room; corner map built tick by tick; cam2 is moved
    15 cm halfway through. Left: cam1 + cam2 with not-floor tint and accepted corners;
    right: plan view of the map (grey = boxes, dots = map points)."""
    cfg = json.load(open("config.json"))
    cams = fc.cameras()
    c1, c2a = cams["cam1"], cams["cam2"]
    c2b = sim.cam("cam2", np.add(fc.EYES["cam2"], (-0.12, 0.09, 0.0)))
    boxes = fc.BOXES
    T = sim.top_corners(boxes)
    pm = PointMap(cell=0.02, min_hits=1, max_age_s=4.0)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "virtual_corner_map.mp4")
    vw = None
    n = seconds * hz
    for k in range(n):
        t = fc.T0 + k / hz
        c2 = c2a if k < n // 2 else c2b
        g = []
        for c in (c1, c2):
            img, _ = render(c, boxes)
            img = fc.draw_marker(img, c, cfg, fc.robot_at(t))
            g.append(np.clip(img + np.random.default_rng(k * 7 + len(g)).normal(0, 2, img.shape), 0, 255).astype(np.uint8))
        res1, res2, m1, m2, _ = sim.prepare(c1, c2, g[0], g[1])
        # the robot is tracked by its marker, so its pixels are not searched for obstacles
        x, y, yaw = fc.robot_at(t)
        for c, m in ((c1, m1), (c2, m2)):
            uv, _ = c.project(robot_box_corners(cfg, np.array([x, y, 0]), yaw))
            rp = np.zeros_like(m)
            cv2.fillConvexPoly(rp, cv2.convexHull(uv.astype(np.int32)), 255)
            m[cv2.dilate(rp, np.ones((15, 15), np.uint8)) > 0] = 0
        cand = cf.candidates(c1, g[0], m1, c2, g[1], m2, sim.LO, sim.HI)
        keep = cf.floor_filter(cand, res1, res2)
        sub = {kk: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for kk, v in cand.items()}
        e = cf.edge_filter(sub, c1, c2, cf.segments(g[0]), cf.segments(g[1]))
        keep[np.nonzero(keep)[0][~e]] = False
        ncc = cf.ncc_scores(cand, c1, c2, g[0], g[1], res2)
        keep = cf.mutual_best(cand, ncc, keep & (ncc > 0.6))
        X = cand["X"][keep]
        pm.add(X, t)
        st = pm.stable(t)
        frames = []
        for v, (c, gg, mm) in enumerate(((c1, g[0], m1), (c2, g[1], m2))):
            im = cv2.cvtColor(gg, cv2.COLOR_GRAY2BGR)
            tint = im.copy()
            tint[mm > 0] = (0.6 * tint[mm > 0] + 0.4 * np.array(ORANGE)).astype(np.uint8)
            if len(st):
                uv, z = c.project(st)
                dd = np.linalg.norm(st[:, None] - T[None], axis=2).min(1)
                for p, d_ in zip(uv[z > 0], dd[z > 0]):
                    dot(tint, p, GREEN if d_ < 0.03 else RED, 5)
                    dot(tint, p, WHITE, 5, 1)
            frames.append(titled(cv2.resize(tint, (480, 360)), c.name + (" (moved)" if v == 1 and k >= n // 2 else ""),
                                 "orange: not floor; dots: map points (green right, red wrong)"))
        dist = np.linalg.norm(st[:, None] - T[None], axis=2).min(1) if len(st) else np.zeros(0)
        pts = [(p, GREEN if d < 0.03 else RED) for p, d in zip(st, dist)]
        plan = titled(cv2.resize(plan_view(boxes, (c1, c2), pts), (360, 360)), "Corner map (plan)",
                      f"{(dist < 0.03).sum()} at box corners, {(dist >= 0.03).sum()} wrong")
        fr = grid(frames + [plan], 3)
        fr = page(fr, f"Virtual run, t = {k / hz:4.1f} s" + ("   - cam2 moved 15 cm (pose assumed re-registered)" if k >= n // 2 else ""),
                  "Two cameras, no background picture. Each tick: floor parallax -> corners -> filters -> map. "
                  "Every accepted point stays 4 s, then fades unless seen again.")
        fr = fr[:fr.shape[0] // 2 * 2, :fr.shape[1] // 2 * 2]
        if vw is None:
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (fr.shape[1], fr.shape[0]))
        vw.write(fr)
        if k in (n // 2 - 1, n - 1):
            save(f"virtual_corner_map_t{k / hz:04.1f}.jpg", fr)
        print(f"tick {k + 1}/{n}: {len(X)} accepted, map {len(st)}", flush=True)
    vw.release()
    print("wrote", path)


ALL = dict(intrinsics=fig_intrinsics, stops=fig_stops, floor=fig_floor_mapping, parallax=fig_real_parallax,
           epipolar=fig_real_epipolar, room=fig_synthetic_room, clutter=fig_clutter, funnel=fig_funnel,
           edges=fig_edge_test, charts=fig_charts, video=video)

if __name__ == "__main__":
    for name in (sys.argv[1:] or ALL):
        ALL[name]()

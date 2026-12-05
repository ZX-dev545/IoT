"""Calibration board, robot marker, and their detection/pose.

Two separate ArUco dictionaries so the robot marker can never be mistaken for
a board marker:
  - board: dense ChArUco on A4, held close to one camera for lens calibration.
  - floor_board: coarse ChArUco on A3 (95 mm squares), laid on the floor to
    define the world frame. Must be coarse: at 2 m and f ~ 616 px, a 27 mm
    marker spans ~8 px, too few to decode its 7x7 cells.
  - robot: single marker, DICT_4X4_50 id 42 — outside the floor board's ids.

World frame (from the floor board): origin at the board's first inner corner,
x along the board's long side, y along its short side, z up.
"""
import numpy as np
import cv2

aruco = cv2.aruco


def make_board(cfg, key="board"):
    b = cfg[key]
    d = aruco.getPredefinedDictionary(getattr(aruco, b["dictionary"]))
    return aruco.CharucoBoard((b["squares_x"], b["squares_y"]),
                              b["square_mm"] / 1000, b["marker_mm"] / 1000, d)


def detect_board(board, gray):
    """Returns (object points (N,3) in board frame, image points (N,2)) or (None, None)."""
    det = aruco.CharucoDetector(board)
    corners, ids, _, _ = det.detectBoard(gray)
    if ids is None or len(ids) < 4:
        return None, None
    obj, img = board.matchImagePoints(corners, ids)
    return obj.reshape(-1, 3), img.reshape(-1, 2)


# Board frame has z pointing into the floor when the board lies face up
# (x right, y down on the print). Flip y and z to get a z-up world frame.
BOARD_TO_WORLD = np.diag([1.0, -1.0, -1.0])


def robot_detector(cfg):
    r = cfg["robot"]
    d = aruco.getPredefinedDictionary(getattr(aruco, r["dictionary"]))
    p = aruco.DetectorParameters()
    p.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    return aruco.ArucoDetector(d, p)


def detect_robot(detector, cfg, gray):
    """Corners (4,2) of the robot marker in an undistorted view, or None.
    Order: TL, TR, BR, BL of the printed marker = marker-frame (-x+y, +x+y, +x-y, -x-y)."""
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None
    for c, i in zip(corners, ids.ravel()):
        if i == cfg["robot"]["marker_id"]:
            return c.reshape(4, 2).astype(float)
    return None


def marker_centre_px(c):
    """Perspective-correct centre: intersection of the diagonals (not the corner mean)."""
    l1 = np.cross([*c[0], 1], [*c[2], 1])
    l2 = np.cross([*c[1], 1], [*c[3], 1])
    p = np.cross(l1, l2)
    return p[:2] / p[2]


def ray_plane_z(cam, uv, z):
    """Intersect pixel rays with the horizontal plane at height z."""
    d = cam.ray(np.atleast_2d(uv))
    C = cam.centre
    s = (z - C[2]) / d[:, 2]
    return C + s[:, None] * d


def robot_pose(cfg, cams, corners_per_cam):
    """Fuse marker sightings into (x, y, yaw).

    The marker's height h is known, so each view's centre ray is intersected with
    the plane z = h. That replaces PnP's depth-from-apparent-size, which is the
    weakest quantity a 20 px marker gives (5-28 cm error in simulation).
    Views are weighted by marker size in pixels.
    """
    h = cfg["robot"]["marker_height_mm"] / 1000
    pts, yaws, wts = [], [], []
    for cam, c in zip(cams, corners_per_cam):
        if c is None:
            continue
        pts.append(ray_plane_z(cam, marker_centre_px(c), h)[0, :2])
        P = ray_plane_z(cam, c, h)[:, :2]
        xaxis = (P[1] - P[0]) + (P[2] - P[3])          # TL->TR and BL->BR
        yaws.append(np.arctan2(xaxis[1], xaxis[0]))
        wts.append(np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[1]))
    if not pts:
        return None
    w = np.array(wts) / sum(wts)
    xy = (np.array(pts) * w[:, None]).sum(0)
    yaw = np.arctan2((np.sin(yaws) * w).sum(), (np.cos(yaws) * w).sum())
    return np.array([xy[0], xy[1], h]), float(yaw), len(pts)


def write_printables(cfg, out_dir, dpi=300):
    """PDFs that print at true size at 100% scale (not 'fit to page')."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    px_per_mm = dpi / 25.4

    paths = []
    for key in ("board", "floor_board"):
        b = cfg[key]
        board = make_board(cfg, key)
        w_mm, h_mm = b["squares_x"] * b["square_mm"], b["squares_y"] * b["square_mm"]
        img = board.generateImage((round(w_mm * px_per_mm), round(h_mm * px_per_mm)), marginSize=0)
        pw, ph = PAPER_MM[b["paper"]]
        if w_mm > pw - 10 or h_mm > ph - 10:
            raise SystemExit(f"{key}: {w_mm:.0f}x{h_mm:.0f} mm doesn't fit {b['paper']} with margins")
        page = np.full((round(ph * px_per_mm), round(pw * px_per_mm)), 255, np.uint8)
        y0, x0 = (page.shape[0] - img.shape[0]) // 2, (page.shape[1] - img.shape[1]) // 2
        page[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
        path = os.path.join(out_dir, f"{key}_{b['paper']}_landscape.pdf")
        _save_pdf(page, path, dpi)
        paths.append(path)

    r = cfg["robot"]
    d = aruco.getPredefinedDictionary(getattr(aruco, r["dictionary"]))
    side = round(r["marker_mm"] * px_per_mm)
    m = aruco.generateImageMarker(d, r["marker_id"], side)
    quiet = round(side / 6)                    # white border one cell wide
    m = cv2.copyMakeBorder(m, quiet, quiet, quiet, quiet, cv2.BORDER_CONSTANT, value=255)
    page = np.full((round(297 * px_per_mm), round(210 * px_per_mm)), 255, np.uint8)
    page[:m.shape[0], :m.shape[1]] = m
    path_r = os.path.join(out_dir, f"robot_marker_{r['marker_mm']:.0f}mm.pdf")
    _save_pdf(page, path_r, dpi)
    return paths + [path_r]


PAPER_MM = {"A4": (297, 210), "A3": (420, 297)}     # landscape (w, h)


def _save_pdf(gray, path, dpi):
    """PDF keeps physical size reliably; print at 100% / 'actual size'."""
    from PIL import Image
    Image.fromarray(gray).save(path, "PDF", resolution=float(dpi))

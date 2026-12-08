"""Where is the robot marker relative to the sheet, seen by each camera on its own?
Both cameras should agree (same scene). Usage: sheet_marker.py DIR (live_cam1.jpg, live_cam2.jpg)"""
import sys, cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq.__main__ import load_config
from hq.calibrate import load_cameras
from hq.markers import make_board, robot_detector, detect_robot
from hq.sheet import SheetModel

d = sys.argv[1]
cfg = load_config(HQ + "/config.json")
cams = load_cameras(cfg, need_pose=False)
board, det = make_board(cfg), robot_detector(cfg)
sm = SheetModel(board)
sx, sy = board.getChessboardSize(); W, Hh = sx*board.getSquareLength(), sy*board.getSquareLength()
h = cfg["robot"]["marker_mm"] / 2000
M = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])     # TL TR BR BL, z out of the face
for c in cams:
    g = cv2.cvtColor(c.undistort(cv2.imread(f"{d}/live_{c.name}.jpg")), cv2.COLOR_BGR2GRAY)
    f = sm.fit(g)
    obj = None if f is None else np.c_[f["obj"], np.zeros(len(f["obj"]))].astype(np.float64)
    img = None if f is None else f["px"].astype(np.float64)
    if f is not None:
        print(f"  sheet fit: {f['n_squares']} squares, corr {f['ncc']:.2f}, orientation margin {f['margin']:.3f}, corner sigma {f['sigma_px']:.2f} px")
    mk = detect_robot(det, cfg, g)
    print(f"\n{c.name}: sheet corners {0 if obj is None else len(obj)}, marker {'seen' if mk is not None else 'not seen'}"
          + ("" if mk is None else f" ({np.linalg.norm(mk[0]-mk[2])/np.sqrt(2):.0f} px)"))
    if obj is None or mk is None:
        continue
    ok, rb, tb = cv2.solvePnP(obj, img, c.K, None)
    Rb = cv2.Rodrigues(rb)[0]
    rep = cv2.projectPoints(obj, rb, tb, c.K, None)[0].reshape(-1, 2)
    print(f"  sheet: {np.linalg.norm(tb):.2f} m away, reprojection rms {np.sqrt(((rep-img)**2).sum(1).mean()):.2f} px, "
          f"camera tilt from sheet normal {np.degrees(np.arccos(abs(Rb[2,2]))):.1f} deg")
    n, rs, ts, errs = cv2.solvePnPGeneric(M, mk, c.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    for k in range(n):
        Rm = cv2.Rodrigues(rs[k])[0]
        # marker pose in the sheet frame: x_sheet = Rb^T (x_cam - tb)
        p = Rb.T @ (ts[k].ravel() - tb.ravel())
        nz = Rb.T @ Rm[:, 2]                                  # marker face normal in sheet frame
        tilt = np.degrees(np.arccos(min(1, abs(nz[2]))))
        pf = np.array([W - p[0], Hh - p[1], p[2]])        # same, if the sheet is the other way round
        print(f"    (sheet turned 180 deg: centre [{pf[0]:+.3f} {pf[1]:+.3f} {pf[2]:+.3f}])")
        print(f"  marker reading {k}: reproj {float(np.ravel(errs)[k]):.2f} px | centre in sheet frame "
              f"[{p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}] m | face {tilt:.1f} deg off level with the sheet")

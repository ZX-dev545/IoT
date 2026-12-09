"""plan_blankets_300.json -> picture: cam1 at the first and last replanning steps (blocked floor red,
fog yellow, planned path cyan, driven trail white, goal green), plus a top-down map of the first step.
Usage (from HQ/): python recordings/edge_checks_20261208/plan_blankets_show.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blanket_common import *
R = json.load(open(D + "plan_blankets_300.json"))
LO, CELL = np.array(R["lo"]), R["cell"]
cxy = lambda ij: LO + (np.array(ij)[:, ::-1] + .5) * CELL       # stored as (row, col)
def on_floor(img, cam, cells, col, alpha):
    if not cells: return img
    fill = img.copy(); h = CELL / 2
    for p in cxy(cells):
        q = np.array([[p[0]-h, p[1]-h, 0], [p[0]+h, p[1]-h, 0], [p[0]+h, p[1]+h, 0], [p[0]-h, p[1]+h, 0]])
        cv2.fillConvexPoly(fill, cam.project(q)[0].round().astype(np.int32), col)
    return cv2.addWeighted(fill, alpha, img, 1 - alpha, 0)
def path(img, cam, P, col, w):
    if len(P) < 2: return
    P = np.array(P); uv = cam.project(np.c_[P, np.zeros(len(P))])[0].round().astype(np.int32)
    cv2.polylines(img, [uv], False, col, w, cv2.LINE_AA)
def panel(step, title):
    cam = CAMS[0]; img = BGR[0].copy()
    img = on_floor(img, cam, step["blocked"], (40, 40, 230), 0.35)
    img = on_floor(img, cam, step["fog"], (40, 220, 230), 0.35)
    for l in step["lines"]:
        if l["k"] == "spike": cv2.polylines(img, [cam.project(np.array(l["p"]))[0].round().astype(np.int32)], False, (40, 40, 255), 2, cv2.LINE_AA)
    path(img, cam, step["path"], (255, 230, 0), 2); path(img, cam, R["trail"], (255, 255, 255), 3)
    for q in R["trail"]: cv2.circle(img, tuple(cam.project(np.array([[*q, 0]]))[0][0].round().astype(int)), 4, (255, 255, 255), -1)
    g = cam.project(np.array([[*R["goal"], 0]]))[0][0].round().astype(int); cv2.drawMarker(img, tuple(g), (60, 230, 60), cv2.MARKER_STAR, 18, 2)
    cv2.rectangle(img, (0, 574), (800, 600), (0, 0, 0), -1)
    cv2.putText(img, title, (6, 592), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img
S = R["steps"]
a = panel(S[0], f"step 1: red = blocked (solid/spike + robot half-width, 1 cm grid), yellow = fog (double cost), cyan = plan")
b = panel(S[-1], f"step {len(S)}: blankets re-fired from here; white = route driven so far, green star = goal")
cv2.imwrite(D + "plan_blankets_300.jpg", np.hstack([a, b]))

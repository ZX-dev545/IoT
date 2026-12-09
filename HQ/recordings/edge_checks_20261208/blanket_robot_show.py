"""blanket_robot_300.json -> pictures. Top: cam1 and cam2 with blankets fired from where the robot really
is. Bottom: cam1 for each other robot position (half size). Edges that wrap: drawn in their object's
colour; spikes: red; the robot's own edges: grey; solid strong, fog faint; robot: white box + dot.
Usage (from HQ/): python recordings/edge_checks_20261208/blanket_robot_show.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blanket_common import *
B = json.load(open(D + "blanket_robot_300.json"))
PAL = [(214, 120, 42), (42, 112, 224), (110, 158, 31), (122, 59, 194), (216, 90, 122), (30, 138, 176), (184, 163, 42), (61, 69, 214), (42, 127, 95), (60, 90, 140)]
objs = sorted({l["o"] for pos in B["positions"] for l in pos["lines"]})
COL = {o: PAL[k % len(PAL)] for k, o in enumerate(objs)}


def robot_box(pos, cam, img):
    L, W, H = B["body"]; c, s = np.cos(pos["yaw"]), np.sin(pos["yaw"]); x, y, _ = pos["robot"]
    pts = [(x + c * a - s * b, y + s * a + c * b, z) for z in (0, H) for a, b in ((L/2, W/2), (L/2, -W/2), (-L/2, -W/2), (-L/2, W/2))]
    uv = cam.project(np.array(pts))[0].round().astype(np.int32)
    for k in range(4):
        for a, b in ((k, (k + 1) % 4), (k + 4, (k + 1) % 4 + 4), (k, k + 4)):
            cv2.line(img, tuple(uv[a]), tuple(uv[b]), (255, 255, 255), 1, cv2.LINE_AA)
    e = cam.project(np.array([pos["robot"]]))[0][0].round().astype(int)
    cv2.circle(img, tuple(e), 4, (255, 255, 255), -1); cv2.circle(img, tuple(e), 4, (0, 0, 0), 1)


def draw(pos, ci):
    cam = CAMS[ci]; img = BGR[ci].copy()
    for key, alpha in (("f", 0.25), ("s", 0.55)):
        fill = img.copy()
        for o in pos["objs"]:
            if not o[key + "v"]: continue
            uv = cam.project(np.array(o[key + "v"]))[0]
            for tri in o[key + "f"]: cv2.fillConvexPoly(fill, uv[tri].round().astype(np.int32), COL[o["o"]], cv2.LINE_AA)
        img = cv2.addWeighted(fill, alpha, img, 1 - alpha, 0)
    for l in pos["lines"]:
        col = (40, 40, 255) if l["k"] == "spike" else (150, 150, 150) if l["k"] == "robot" else tuple(int(v * 0.6 + 100) for v in COL[l["o"]])
        uv = cam.project(np.array(l["p"]))[0].round().astype(np.int32)
        cv2.polylines(img, [uv], False, col, 2, cv2.LINE_AA)
    robot_box(pos, cam, img)
    return img


P = B["positions"]
top = np.hstack([draw(P[0], 0), draw(P[0], 1)])
cv2.rectangle(top, (0, 572), (1600, 600), (0, 0, 0), -1)
cv2.putText(top, "blankets fired from the robot (white dot, its real place). Strong = solid, faint = fog. Lines: object colour = wraps, red = spike (points at the robot, free end), grey = the robot itself",
            (6, 590), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
small = [cv2.resize(draw(p, 0), (400, 300)) for p in P[1:]]
while len(small) % 4: small.append(np.zeros_like(small[0]))
rows = [np.hstack(small[k:k + 4]) for k in range(0, len(small), 4)]
bottom = np.vstack(rows)
cv2.putText(bottom, "cam1, robot moved to other places it could drive to: the spikes and blankets change with it", (6, bottom.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(D + "blanket_robot_300.jpg", np.vstack([top, bottom]))

"""Redraw the match result with one meaning per colour, full frame and the box close up.
grey  = cam2's own edge pixels (right half only)
white = cam1 edges that found no match in cam2 (left: where cam1 saw them; right: where they
        would land if they were on the floor)
colour = cam1 edges matched in cam2, coloured by height (right: where they land at that height)"""
import runpy, sys, os, io, contextlib
import numpy as np, cv2
OUT = "recordings/edge_checks_20261208/"
sys.argv = ["x", os.environ["TMPJPG"]]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(OUT + "outline_match.py")
globals().update(g)
E2, _, _ = edges(G[1])   # the control step shifted the module's copy

def col(z, tw):
    if tw: return (255, 0, 255)
    return (255, 140, 40) if z <= .02 else ((60, 220, 60) if z <= .08 else ((0, 200, 255) if z <= .2 else (60, 60, 255)))

def panel(cam, box, S):
    x0, y0, x1, y1 = box
    img = cv2.resize((BGR[cam][y0:y1, x0:x1] * .45).astype(np.uint8), None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    o = np.array([x0, y0], float)
    P = lambda Q: np.round((Q - o) * S).astype(np.int32)
    if cam == 1:
        ys, xs = np.nonzero(E2[y0:y1, x0:x1])
        for x, y in zip(xs, ys):
            cv2.rectangle(img, (int(x * S), int(y * S)), (int((x + 1) * S) - 1, int((y + 1) * S) - 1), (120, 120, 120), -1)
    lw = max(1, int(round(S * 0.7)))
    for i, r in enumerate(runs):
        r = r.astype(float)
        if cam == 0:
            cv2.polylines(img, [P(r)], False, col(zbest[i], two[i]) if seen2[i] else (255, 255, 255), lw if seen2[i] else max(1, lw - 1))
        else:
            z = zbest[i] if seen2[i] else 0.0
            Q = warp(floor_homography(c1, C2cam, z), r)
            cv2.polylines(img, [P(Q)], False, col(zbest[i], two[i]) if seen2[i] else (255, 255, 255), lw if seen2[i] else max(1, lw - 1))
    return img

def band(w, lines):
    b = np.full((22 * len(lines) + 10, w, 3), 30, np.uint8)
    for k, (t, c) in enumerate(lines):
        cv2.putText(b, t, (10, 22 * k + 22), cv2.FONT_HERSHEY_SIMPLEX, .55, c, 1, cv2.LINE_AA)
    return b

def pair(b1, b2, S, name, title):
    a, b = panel(0, b1, S), panel(1, b2, S)
    h = max(a.shape[0], b.shape[0]); pad = lambda x: np.vstack([x, np.zeros((h - x.shape[0], x.shape[1], 3), np.uint8)])
    top = np.hstack([pad(a), np.full((h, 6, 3), 255, np.uint8), pad(b)])
    w = top.shape[1]
    lines = [(title, (255, 255, 255)),
             ("LEFT = cam1's picture.  RIGHT = cam2's picture.", (255, 255, 255)),
             ("grey (right only): every edge pixel cam2 found", (170, 170, 170)),
             ("white: a cam1 edge with no match in cam2 (on the right: drawn where it would land if it lay on the floor)", (255, 255, 255)),
             ("coloured: a cam1 edge matched in cam2, by height. blue floor 0-2 cm, green 3-8, yellow 8-20, red over 20, magenta two heights fit", (0, 200, 255)),
             ("on the right a coloured line hides the grey cam2 pixels under it, so grey left showing = cam2 edges nothing from cam1 matched", (170, 170, 170))]
    cv2.imwrite(OUT + name, np.vstack([top, band(w, lines)]), [cv2.IMWRITE_JPEG_QUALITY, 90])

pair((0, 0, 800, 600), (0, 0, 800, 600), 1.5, f"outline_match_300{os.environ.get('SUFFIX', '')}_v2.jpg", "Tick 300, whole frame")
pair((380, 280, 600, 420), (430, 300, 640, 440), 4, f"outline_match_300{os.environ.get('SUFFIX', '')}_box.jpg", "Tick 300, the box close up (4x)")

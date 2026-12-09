"""blanket_300.json -> both camera pictures with each object's solid (hidden from both cameras, above
the floor) filled in, its edge points on top. Usage (from HQ/): python recordings/edge_checks_20261208/blanket_show.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blanket_common import *
B = json.load(open(D + "blanket_300.json"))
rng = np.random.default_rng(3)
pics = []
for o in B["objects"]:
    o["_col"] = tuple(int(v) for v in rng.integers(80, 256, 3))
for ci, cam in enumerate(CAMS):
    img = BGR[ci].copy()
    for key, alpha in (("f", 0.25), ("s", 0.6)):           # fog faint, solid strong
        fill = img.copy()
        for o in B["objects"]:
            V = np.array(o[key + "v"]) if o[key + "v"] else None
            if V is None: continue
            uv = cam.project(V)[0]
            for tri in o[key + "f"]:
                cv2.fillConvexPoly(fill, uv[tri].round().astype(np.int32), o["_col"], cv2.LINE_AA)
        img = cv2.addWeighted(fill, alpha, img, 1 - alpha, 0)
    for sp in B["spikes"]:
        cv2.polylines(img, [cam.project(np.array(sp["p"]))[0].round().astype(np.int32)], False, (40, 40, 255), 2, cv2.LINE_AA)
    for o in B["objects"]:
        for q in cam.project(np.array(o["p"]))[0].round().astype(int):
            cv2.circle(img, tuple(q), 1, (255, 255, 255), -1)
    cv2.rectangle(img, (0, 572), (800, 600), (0, 0, 0), -1)
    cv2.putText(img, f"{cam.name}: strong colour = solid (inside a closed outline), faint = fog (only bridged); red = spikes (no face attached)", (6, 590), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    pics.append(img)
cv2.imwrite(D + "blanket_300.jpg", np.hstack(pics))

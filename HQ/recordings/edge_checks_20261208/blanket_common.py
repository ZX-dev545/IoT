"""Shared loading for the blanket scripts: 3D edges from chain_edges_300.json, both cameras, frames."""
import json, sys, cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq.geometry import Camera
D = HQ + "/recordings/edge_checks_20261208/"
J = json.load(open(D + "chain_edges_300.json"))
CAMS = [Camera(n, np.array(c["K"]), np.zeros(5), (800, 600), np.array(c["R"]), np.array(c["t"])) for n, c in zip(("cam1", "cam2"), J["camfull"])]
BGR = [np.clip(np.mean([cv2.imread(f"{HQ}/{J['run']}/{c}/raw_{i:06d}.jpg").astype(np.float32) for i in range(J['tick'], J['tick'] + 8)], 0) + .5, 0, 255).astype(np.uint8) for c in ("cam1", "cam2")]
E = J["edges"]
P3 = [np.array(e["p"]) for e in E]


def dense(P, step=0.005):
    """Points every `step` metres along a 3D polyline."""
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    return np.array(out)

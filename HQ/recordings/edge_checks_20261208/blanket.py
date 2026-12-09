"""Blankets: group the 3D edges into objects, then for each camera throw a taut blanket at each object
from that camera. The blanket rests on the object's nearest edges, bridges the gaps between them and
then streams straight away from the camera for ever. Everything behind it is hidden from that camera,
so might be solid. The object is what is hidden from both cameras and above the floor.

Closed form. A flat 3D sheet seen by a camera has 1/depth varying linearly across the picture, so a
taut blanket (made of flat pieces, no dents) is the camera-facing side of the convex hull of the edge
points in (u, v, 1/depth); together with its stream to infinity, that region maps back into 3D as the
convex hull of the edge points plus each point slid away from the camera along its own sight line.
So each camera's hidden region is one convex shape, and the object is the overlap of two convex
shapes and the floor's upper half-space.

A taut blanket also bridges the open side of an L (box 2 and the radiator line, which touch at a
corner), hiding floor that nothing evidences. So the blanket is split in two grades:
- solid: hidden behind both blankets AND inside the object's outline where that outline closes on
  itself in cam1's picture, where it was traced (gaps up to 9 px closed: the corner-join reach);
- fog: hidden behind the taut blanket but only bridged, not enclosed by any outline.

Usage (from HQ/): python recordings/edge_checks_20261208/blanket.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blanket_common import *
import manifold3d as m3d
from scipy.spatial import Delaunay, ConvexHull
from hq.hull import silhouette_cone

STEP = 0.01          # edge points every 1 cm along each 3D edge
FAR = 10.0           # metres: "infinity" (well beyond the room; the floor cuts the shapes off long before)

ch = np.array([e["chain"] for e in E])
pts = {c: np.concatenate([dense(P3[i], STEP) for i in np.nonzero(ch == c)[0]]) for c in sorted(set(ch))}
zsd = {c: np.concatenate([e["zsd"] for e in E if e["chain"] == c]) for c in pts}

# --- 1. objects: chains, merged where one chain's outline lies inside another's in cam1 ---
# (a blanket thrown at the outer outline covers the inner one anyway; e.g. a mug's rim inside its outline)
uv1 = {c: CAMS[0].project(P)[0] for c, P in pts.items()}
def inside(a, b):
    try: return Delaunay(uv1[b]).find_simplex(uv1[a]) >= 0
    except Exception: return np.zeros(len(uv1[a]), bool)      # a straight (flat) outline has no inside
par = {c: c for c in pts}
def root(c):
    while par[c] != c: c = par[c]
    return c
for a in pts:
    for b in pts:
        if a == b: continue
        za, zb = pts[a][:, 2], pts[b][:, 2]
        overlap = min(za.max(), zb.max()) >= max(za.min(), zb.min())
        if overlap and inside(a, b).mean() > 0.5: par[root(a)] = root(b)
objs = {}
for c in pts: objs.setdefault(root(c), []).append(c)
print(f"{len(pts)} chains -> {len(objs)} objects (chains whose outline is mostly inside another's in cam1 merged)")

# --- 2. per object, per camera: hidden region = hull(points, points slid to depth FAR) ---
def hidden(P, cam):
    C = cam.centre; d = P - C; n = np.linalg.norm(d, axis=1, keepdims=True)
    return m3d.Manifold.hull_points(np.vstack([P, C + d / n * FAR]))

GAP = 9      # px: outline gaps closed before filling (the corner-join reach)
def enclosed(P, cam, edges_of_obj):
    """Cone from the camera through the parts of the picture the object's outline encloses."""
    m = np.zeros((600, 800), np.uint8)
    for Q in edges_of_obj:
        uv = cam.project(dense(Q, 0.003))[0].round().astype(np.int32)
        cv2.polylines(m, [uv], False, 255, 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GAP + 1, GAP + 1))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    # outline straightened to within sigma (the median edge-position miss, ~1.2 px) to keep the shape light
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = [cv2.approxPolyDP(c, J["sigma"], True).reshape(-1, 2).astype(float) for c in cs]
    return silhouette_cone(cam, [q for q in polys if len(q) >= 3], far=FAR), m


above = m3d.Manifold.cube((40, 40, 20)).translate((-20, -20, 0))    # z >= 0
OUT = []
for o, cs in sorted(objs.items(), key=lambda kv: -sum(len(pts[c]) for c in kv[1])):
    P = np.concatenate([pts[c] for c in cs]); sd = np.concatenate([zsd[c] for c in cs])
    if len(P) < 4: continue
    H = [hidden(P, cam) ^ above for cam in CAMS]
    both = H[0] ^ H[1]
    eo = [P3[i] for i in range(len(E)) if E[i]["chain"] in cs]
    # enclosure is judged in cam1, the picture the outline was traced in: pieces that touch there can
    # end at different heights, so in cam2 their ends drift apart and the outline looks open
    solid = both ^ enclosed(P, CAMS[0], eo)[0]; fog = both - solid
    vol = both.volume()
    ms, mf = solid.simplify(0.002).to_mesh(), fog.simplify(0.002).to_mesh()   # 2 mm: well under the edges' own uncertainty
    try: conv = ConvexHull(P).volume
    except Exception: conv = 0.0
    m = both.to_mesh()
    OUT.append(dict(chains=[int(c) for c in cs], n=len(P), zmax=float(P[:, 2].max()), sd=float(np.median(sd)),
                    vol=vol, vol1=H[0].volume(), vol2=H[1].volume(), conv=conv,
                    v=np.asarray(m.vert_properties)[:, :3].round(4).tolist(), f=np.asarray(m.tri_verts).tolist(),
                    solid=solid.volume(), fogv=fog.volume(),
                    sv=np.asarray(ms.vert_properties)[:, :3].round(4).tolist(), sf=np.asarray(ms.tri_verts).tolist(),
                    fv=np.asarray(mf.vert_properties)[:, :3].round(4).tolist(), ff=np.asarray(mf.tri_verts).tolist(),
                    p=P[::2].round(4).tolist()))
    uv = CAMS[0].project(P)[0].mean(0)
    print(f"object {o:3d} (chains {[int(c) for c in cs]}) at cam1 px ({uv[0]:.0f},{uv[1]:.0f}): {len(P)} pts, top {100*P[:,2].max():.0f} cm, "
          f"median height sd {100*np.median(sd):.1f} cm | hidden from cam1 {1e3*H[0].volume():.1f} L, cam2 {1e3*H[1].volume():.1f} L, "
          f"both {1e3*vol:.2f} L = solid {1e3*solid.volume():.2f} + fog {1e3*fog.volume():.2f} (edges' own hull {1e3*conv:.2f} L)")
json.dump(dict(objects=OUT, cams=J["cams"]), open(D + "blanket_300.json", "w"), separators=(",", ":"))

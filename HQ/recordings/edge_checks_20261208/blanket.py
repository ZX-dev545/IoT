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

Spikes. A big solid thing shows its whole silhouette, i.e. a face. A lone edge (a cable, a thin rail)
has no face attached, so it pokes through the blanket instead of stretching it: only edge points on a
face at least GAP px wide in cam1 take part in the wrapping, one blanket per face; the rest are kept as
spikes (thin 3D lines).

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
DISK = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GAP + 1, GAP + 1))
R_FACE = GAP / 2     # px: an edge point within this of a face belongs to it (the disk's radius)


def faces_and_spikes(edges_of_obj):
    """In cam1 (where the outlines were traced): close gaps up to GAP px, fill what the outline encloses,
    then keep only parts at least GAP px wide (opening with the same disk). Anything thinner could have
    been made by the gap-closing alone, so it is not evidence of a face: a lone edge, or a cable's two
    sides a few px apart, is a spike. Returns the filled picture, the face labels and their count."""
    m = np.zeros((600, 800), np.uint8)
    for Q in edges_of_obj:
        cv2.polylines(m, [CAMS[0].project(dense(Q, 0.003))[0].round().astype(np.int32)], False, 255, 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, DISK)
    F = np.zeros_like(m)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(F, cs, -1, 255, -1)
    body = cv2.morphologyEx(F, cv2.MORPH_OPEN, DISK)
    n, lab = cv2.connectedComponents(body)
    return F, lab, n - 1


def cone_of(mask, cam):
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = [cv2.approxPolyDP(c, J["sigma"], True).reshape(-1, 2).astype(float) for c in cs]
    return silhouette_cone(cam, [q for q in polys if len(q) >= 3], far=FAR)


mesh = lambda M: (lambda m: (np.asarray(m.vert_properties)[:, :3].round(4).tolist(), np.asarray(m.tri_verts).tolist()))(M.simplify(0.002).to_mesh())
OUT, SPIKES = [], []
n_face_pts = n_spike_pts = 0
for o, cs in sorted(objs.items(), key=lambda kv: -sum(len(pts[c]) for c in kv[1])):
    ids = [i for i in range(len(E)) if E[i]["chain"] in cs]
    F, lab, nf = faces_and_spikes([P3[i] for i in ids])
    # distance (px) from every pixel to each face
    dist = [cv2.distanceTransform(np.where(lab == k, 0, 255).astype(np.uint8), cv2.DIST_L2, 5) for k in range(1, nf + 1)]
    per_face = {k: ([], []) for k in range(nf)}
    for i in ids:
        Q = dense(P3[i], STEP); uv = CAMS[0].project(Q)[0].round().astype(int)
        uv[:, 0] = uv[:, 0].clip(0, 799); uv[:, 1] = uv[:, 1].clip(0, 599)
        if nf:
            dd = np.array([d[uv[:, 1], uv[:, 0]] for d in dist]); k = dd.argmin(0); ok = dd.min(0) <= R_FACE
        else:
            k = np.zeros(len(Q), int); ok = np.zeros(len(Q), bool)
        for kk in range(nf):
            sel = ok & (k == kk)
            per_face[kk][0].append(Q[sel]); per_face[kk][1].append(np.full(sel.sum(), np.median(E[i]["zsd"])))
        # spikes: maximal runs of points not on any face, kept as polylines
        run = []
        for q, f in zip(Q, ok):
            if not f: run.append(q)
            elif run: SPIKES.append(dict(ch=int(E[i]["chain"]), p=np.array(run).round(4).tolist())) if len(run) >= 2 else None; run = []
        if len(run) >= 2: SPIKES.append(dict(ch=int(E[i]["chain"]), p=np.array(run).round(4).tolist()))
        n_spike_pts += int((~ok).sum()); n_face_pts += int(ok.sum())
    for kk in range(nf):
        P = np.concatenate(per_face[kk][0]); sd = np.concatenate(per_face[kk][1])
        if len(P) < 4: continue
        try: H = [hidden(P, cam) ^ above for cam in CAMS]
        except Exception: continue
        both = H[0] ^ H[1]
        # solid: inside this face's filled outline in cam1 (the face, grown back by the disk radius so
        # the opening does not shave its corners, but only where the filled outline was)
        fm = cv2.bitwise_and(F, cv2.dilate((lab == kk + 1).astype(np.uint8) * 255, DISK))
        solid = both ^ cone_of(fm, CAMS[0]); fog = both - solid
        (sv, sf), (fv, ff) = mesh(solid), mesh(fog)
        OUT.append(dict(chains=[int(c) for c in cs], face=kk, n=len(P), zmax=float(P[:, 2].max()), sd=float(np.median(sd)),
                        vol=both.volume(), vol1=H[0].volume(), vol2=H[1].volume(), solid=solid.volume(), fogv=fog.volume(),
                        sv=sv, sf=sf, fv=fv, ff=ff, p=P[::2].round(4).tolist()))
        uv = CAMS[0].project(P)[0].mean(0)
        print(f"object {o:3d} face {kk} (chains {[int(c) for c in cs]}) at cam1 px ({uv[0]:.0f},{uv[1]:.0f}): {len(P)} pts, top {100*P[:,2].max():.0f} cm, "
              f"sd {100*np.median(sd):.1f} cm | cam1 {1e3*H[0].volume():.1f} L, cam2 {1e3*H[1].volume():.1f} L, "
              f"both {1e3*both.volume():.2f} L = solid {1e3*solid.volume():.2f} + fog {1e3*fog.volume():.2f}")
print(f"edge points on a face: {n_face_pts}; on spikes (no face at least {GAP} px wide attached): {n_spike_pts} in {len(SPIKES)} pieces")
json.dump(dict(objects=OUT, spikes=SPIKES, cams=J["cams"]), open(D + "blanket_300.json", "w"), separators=(",", ":"))

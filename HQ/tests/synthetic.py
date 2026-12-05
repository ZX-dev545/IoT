"""Synthetic check of the hull and edge pipeline: two virtual cameras, two boxes.

Run from the HQ folder:  python -m tests.synthetic
"""
import numpy as np
import cv2

from hq.geometry import Camera
from hq.hull import visual_hull
from hq.edges import detect_segments, match_and_triangulate, side_colours

W, H = 800, 600
K = np.array([[616, 0, 400], [0, 616, 300], [0, 0, 1.0]])


def look_at(eye, target, up=(0, 0, 1)):
    eye, target, up = map(lambda v: np.asarray(v, float), (eye, target, up))
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ eye


def box_faces(lo, hi):
    x0, y0, z0 = lo; x1, y1, z1 = hi
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    shades = [60, 230, 150, 110, 180, 90]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    return v, faces, shades, edges


_tex = None


def floor_texture():
    """Low-frequency blotchy floor, 2.5 m square at 400 px/m, like wood or carpet."""
    global _tex
    if _tex is None:
        rng = np.random.default_rng(7)
        t = cv2.resize(rng.normal(0, 1, (25, 25)), (1000, 1000), interpolation=cv2.INTER_CUBIC)
        t += 0.3 * cv2.resize(rng.normal(0, 1, (120, 120)), (1000, 1000), interpolation=cv2.INTER_CUBIC)
        _tex = np.clip(128 + 30 * t / t.std(), 40, 220).astype(np.uint8)
    return _tex


def render(cam, boxes, textured=True):
    img = np.full((H, W), 128, np.uint8)
    if textured:
        tex = floor_texture()
        src = np.array([[0, 0], [1000, 0], [1000, 1000], [0, 1000]], np.float32)
        world = np.array([[-0.2, -0.2, 0], [2.3, -0.2, 0], [2.3, 2.3, 0], [-0.2, 2.3, 0]])
        uv, z = cam.project(world)
        if np.all(z > 0):
            Hm = cv2.getPerspectiveTransform(src, uv.astype(np.float32))
            img = cv2.warpPerspective(tex, Hm, (W, H), borderValue=128)
    mask = np.zeros((H, W), np.uint8)
    # painter's algorithm on face centroid depth
    items = []
    for lo, hi in boxes:
        v, faces, shades, _ = box_faces(lo, hi)
        for f, s in zip(faces, shades):
            _, z = cam.project(v[f].mean(0, keepdims=True))
            items.append((z[0], v[f], s))
    for _, poly, s in sorted(items, key=lambda i: -i[0]):
        uv, _ = cam.project(poly)
        pts = uv.round().astype(np.int32)
        cv2.fillConvexPoly(img, pts, s)
        cv2.fillConvexPoly(mask, pts, 255)
    return img, mask


def main():
    boxes = [((0.6, 0.5, 0.0), (0.9, 0.7, 0.25)), ((1.4, 1.3, 0.0), (1.6, 1.6, 0.4))]
    target = (1.1, 1.0, 0.1)
    cams = []
    for name, eye in (("cam1", (-0.8, -0.6, 1.5)), ("cam2", (2.9, -0.7, 1.3))):
        R, t = look_at(eye, target)
        cams.append(Camera(name, K, np.zeros(5), (W, H), R, t))
    lo, hi = (0, 0, 0.01), (2.2, 2.0, 1.0)

    renders = [render(c, boxes) for c in cams]
    hull = visual_hull(cams, [m for _, m in renders], lo, hi)
    true_vol = sum(np.prod(np.subtract(h, l)) for l, h in boxes)
    import manifold3d as m3d
    vol = sum(m3d.Manifold(m3d.Mesh(vert_properties=v.astype(np.float32),
                                    tri_verts=t.astype(np.uint32))).volume() for v, t in hull)
    print(f"hull parts: {len(hull)}  hull volume {vol*1e3:.2f} L vs true {true_vol*1e3:.2f} L"
          f"  (ratio {vol/true_vol:.2f}, must be >= 1)")

    segs = [detect_segments(img, cv2.dilate(m, np.ones((9, 9), np.uint8))) for img, m in renders]
    print(f"segments detected: {[len(s) for s in segs]}")
    cols = [side_colours(img, s) for (img, _), s in zip(renders, segs)]
    lines = match_and_triangulate(cams[0], segs[0], cams[1], segs[1], lo, hi, cols[0], cols[1])

    true_edges = []
    for l, h in boxes:
        v, _, _, e = box_faces(l, h)
        true_edges += [(v[a], v[b]) for a, b in e]

    def seg_dist(A, B, P, Q):
        # max distance of A,B from the infinite true line PQ, plus overlap check
        d = (Q - P) / np.linalg.norm(Q - P)
        off = lambda X: np.linalg.norm((X - P) - ((X - P) @ d) * d)
        return max(off(A), off(B))

    errs = [min(seg_dist(A, B, P, Q) for P, Q in true_edges) for A, B in lines]
    errs = np.array(errs)
    print(f"3D edges: {len(lines)}  median error {np.median(errs)*1000:.1f} mm, "
          f"max {errs.max()*1000:.1f} mm, >2 cm: {(errs > 0.02).sum()}")
    return hull, lines, errs


if __name__ == "__main__":
    main()

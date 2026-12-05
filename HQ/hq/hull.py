"""Exact polyhedral visual hull: intersect each camera's silhouette cone.

A silhouette polygon in normalised image coordinates (x/z, y/z) defines a cone
from the camera centre. Extruding that polygon along the optical axis with a
linearly growing scale gives the cone frustum exactly, because the cross-section
at depth z is the polygon scaled by z.
"""
import numpy as np
import cv2
import manifold3d as m3d


def silhouette_polygons(mask, min_area_px=150, eps_px=1.5):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < min_area_px:
            continue
        p = cv2.approxPolyDP(c, eps_px, True).reshape(-1, 2).astype(float)
        if len(p) >= 3:
            polys.append(p)
    return polys


def silhouette_cone(cam, polys, near=0.05, far=10.0):
    """Union of the cones through each silhouette polygon, in world coordinates."""
    if not polys:
        return m3d.Manifold()
    Kinv = np.linalg.inv(cam.K)
    contours = []
    for p in polys:
        xy = (Kinv @ np.hstack([p, np.ones((len(p), 1))]).T)[:2].T * near
        contours.append(xy)
    cs = m3d.CrossSection(contours, m3d.FillRule.NonZero)
    if cs.is_empty():
        return m3d.Manifold()
    cone = m3d.Manifold.extrude(cs, far - near, scale_top=(far / near, far / near))
    cone = cone.translate((0, 0, near))
    # camera -> world: X_w = R^T X_c + C
    T = np.hstack([cam.R.T, cam.centre[:, None]])
    return cone.transform(T)


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return m3d.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))


def visual_hull(cams, masks, region_lo, region_hi, min_volume_m3=2e-5, subtract=None, **kw):
    """Returns a list of (verts (N,3), tris (M,3)) — one per connected obstacle.
    `subtract`: optional Manifold removed from the result (e.g. the robot's box)."""
    solid = box(region_lo, region_hi)
    for cam, mask in zip(cams, masks):
        solid = solid ^ silhouette_cone(cam, silhouette_polygons(mask, **kw))
        if solid.is_empty():
            return []
    if subtract is not None:
        solid = solid - subtract
    out = []
    for part in solid.decompose():
        if part.volume() < min_volume_m3:
            continue
        mesh = part.to_mesh()
        out.append((np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts)))
    return out

"""Time-of-flight carving check: does free-space carving trim the two-view hull
without removing any real obstacle volume?

The simulated sensor reports the nearest hit (boxes or floor) over its REAL
field of view; HQ carves a narrower model cone. Run:  python -m tests.tof_sim
"""
import json

import numpy as np
import manifold3d as m3d

from hq.geometry import Camera
from hq.hull import visual_hull, box
from hq.tof import FreeSpace, sensor_ray
from tests.synthetic import look_at, render, K, W, H

import sys
LAYOUTS = {
    "two boxes": [((0.6, 0.5, 0.0), (0.9, 0.7, 0.25)), ((1.4, 1.3, 0.0), (1.6, 1.6, 0.4))],
    "ghost-prone": [((0.5, 1.2, 0.0), (0.75, 1.45, 0.35)), ((1.45, 1.25, 0.0), (1.7, 1.5, 0.35)),
                    ((1.0, 0.55, 0.0), (1.25, 0.8, 0.35))],
}
BOXES = LAYOUTS[sys.argv[2] if len(sys.argv) > 2 else "two boxes"]


def ray_box(o, d, lo, hi):
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (np.array(lo) - o) / d, (np.array(hi) - o) / d
    tmin = np.nanmax(np.minimum(t1, t2)); tmax = np.nanmin(np.maximum(t1, t2))
    return tmin if tmax >= max(tmin, 0) and tmin > 0 else np.inf


def simulate_reading(o, axis, real_half, rng, max_range=4.0):
    """Nearest hit over rays filling the real cone, plus 5 mm noise."""
    z = axis / np.linalg.norm(axis)
    x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    best = max_range
    # dense stratified rays: a real sensor integrates over its whole field of view
    for th, ph in [(real_half * np.sqrt((i + 0.5) / 30), 2 * np.pi * j / 48)
                   for i in range(30) for j in range(48)] + [(0.0, 0.0)]:
        d = np.cos(th) * z + np.sin(th) * (np.cos(ph) * x + np.sin(ph) * y)
        hits = [ray_box(o, d, lo, hi) for lo, hi in BOXES]
        if d[2] < 0:
            hits.append(-o[2] / d[2])                                   # floor
        best = min(best, min(hits))
    return best * 1000 + rng.normal(0, 5) if best < max_range else None


def main():
    import sys
    cfg = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "config.json"))
    t = cfg["tof"]
    cams = []
    for eye in ((-0.8, -0.6, 1.5), (2.9, -0.7, 1.3)):
        R, tt = look_at(eye, (1.1, 1.0, 0.1)); cams.append(Camera("c", K, np.zeros(5), (W, H), R, tt))
    lo, hi = (0, 0, 0.01), (2.2, 2.0, 1.0)
    masks = [render(c, BOXES, textured=False)[1] for c in cams]

    def solid_of(meshes):
        return [m3d.Manifold(m3d.Mesh(vert_properties=v.astype(np.float32), tri_verts=f.astype(np.uint32)))
                for v, f in meshes]

    truth = [box(l, h) for l, h in BOXES]
    true_vol = sum(b.volume() for b in truth)

    from hq.app import filter_parts

    def report(name, meshes):
        meshes = filter_parts(meshes, lo[2], None, cfg)      # same floor-contact filter as the live loop
        parts = solid_of(meshes)
        vol = sum(p.volume() for p in parts)
        kept = sum((p ^ b).volume() for p in parts for b in truth)
        print(f"{name:<26} parts {len(parts)}  volume {vol / true_vol:.2f}x true  "
              f"true volume kept {kept / true_vol * 100:.1f}%")

    report("two-view hull", visual_hull(cams, masks, lo, hi))

    rng = np.random.default_rng(3)
    fs = FreeSpace(cfg)
    real_half = np.radians(t["sensor_half_angle_deg"])
    # Robot drives a loop around the room, scanning while it turns.
    n = 0
    for k in range(160):
        a = 2 * np.pi * k / 160
        pos = (1.1 + 0.85 * np.cos(a), 1.0 + 0.8 * np.sin(a), 0.15)
        for yaw in (a + np.pi, a + np.pi * 0.75, a + np.pi * 1.25, a):    # inward +-45 deg, and outward
            robot = dict(pos=pos, yaw=yaw)
            o, d = sensor_ray(cfg, pos, yaw)
            # a real robot can't stand inside an obstacle: skip poses that would
            # put its body (0.15 m radius) or its sensor inside a box
            if any(np.all(np.array(l[:2]) - 0.15 < p[:2]) and np.all(p[:2] < np.array(h[:2]) + 0.15)
                   for l, h in BOXES for p in (np.array(pos), o)):
                continue
            r = simulate_reading(o, d, real_half, rng)
            if r is not None and fs.add(cfg, robot, r):
                n += 1
    print(f"cones carved: {n}")
    report("hull minus ToF free space", visual_hull(cams, masks, lo, hi, subtract=fs.solid()))


if __name__ == "__main__":
    main()

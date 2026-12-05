"""Impact and cost of each way of rejecting false corner matches (hq/cornerfilters.py).

Random synthetic scenes (plain boxes on the textured floor, two fixed cameras plus an
optional third). For each scene: detect corners in the not-floor regions, form every
epipolar-consistent pair inside the working volume, then measure every filter
 - alone: share of true pairs kept, share of false pairs kept, time;
 - chained cheapest first: true/false left after each step, precision, distinct box
   corners still found, 3D error, time.
Truth: a pair is true if it triangulates within 2.5 cm of a box's top corner and both
pixels are within 3 px of that corner's projections.
Also measures map tracking: which 3D points come back when nothing moves, and when
camera 2 moves 15 cm (true corners stay put in 3D, false intersections move).
Run from the HQ folder:  python -m tests.corner_filters_sim [n_scenes]
"""
import sys
import time

import cv2
import numpy as np

from hq import cornerfilters as cf
from hq.geometry import Camera
from hq.parallax import floor_homography, residual_map, parallax_mask
import tests.fake_cams as fc
from tests.synthetic import render, look_at, K, W, H

LO, HI = np.array([-0.2, -0.2, 0.0]), np.array([2.3, 2.3, 1.0])
EYE3 = (1.0, 2.9, 1.4)


def cam(name, eye, target=fc.TARGET):
    R, t = look_at(eye, target)
    return Camera(name, K, np.zeros(5), (W, H), R, t)


def random_boxes(rng):
    boxes = []
    while len(boxes) < rng.integers(2, 5):
        sx, sy = rng.uniform(0.12, 0.35, 2)
        x, y = rng.uniform(0.2, 1.9 - sx), rng.uniform(0.2, 1.9 - sy)
        hgt = rng.uniform(0.12, 0.45)
        b = ((x, y, 0.0), (x + sx, y + sy, hgt))
        if all(x + sx + 0.1 < o[0][0] or o[1][0] + 0.1 < x or y + sy + 0.1 < o[0][1] or o[1][1] + 0.1 < y
               for o in boxes):
            boxes.append(b)
    return boxes


def top_corners(boxes):
    return np.array([[x, y, hi[2]] for lo, hi in boxes for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])


def view(c, boxes, seed):
    g, _ = render(c, boxes)
    return np.clip(g + np.random.default_rng(seed).normal(0, 2, g.shape), 0, 255).astype(np.uint8)


def prepare(c1, c2, g1, g2):
    """Floor residuals + masks (true floor mapping: texture refinement gets within 0.1 px)."""
    t = time.perf_counter()
    H12, H21 = floor_homography(c1, c2), floor_homography(c2, c1)
    res1, _, _ = residual_map(g2, g1, H21)
    res2, _, _ = residual_map(g1, g2, H12)
    t_res = time.perf_counter() - t
    dil = np.ones((31, 31), np.uint8)
    m1 = cv2.dilate(parallax_mask(g2, g1, H21)[0], dil)
    m2 = cv2.dilate(parallax_mask(g1, g2, H12)[0], dil)
    return res1, res2, m1, m2, t_res


def truth(cand, c1, c2, T, d3=0.025, px=3.0):
    """Per pair: index of the true corner it is, or -1."""
    lab = np.full(len(cand["X"]), -1)
    if len(T) == 0 or len(lab) == 0:
        return lab
    u1, _ = c1.project(T)
    u2, _ = c2.project(T)
    d = np.linalg.norm(cand["X"][:, None] - T[None], axis=2)
    k = d.argmin(1)
    ok = (d.min(1) < d3) \
        & (np.linalg.norm(cand["p1"][cand["i"]] - u1[k], axis=1) < px) \
        & (np.linalg.norm(cand["p2"][cand["j"]] - u2[k], axis=1) < px)
    lab[ok] = k[ok]
    return lab


def timed(f, *a, **kw):
    t = time.perf_counter()
    r = f(*a, **kw)
    return r, 1000 * (time.perf_counter() - t)


def run_filters(cand, c1, c2, g1, g2, res1, res2, s1, s2, c3, p3):
    """Every filter over all candidates: dict name -> (keep, ms)."""
    out = {}
    out["floor"] = timed(cf.floor_filter, cand, res1, res2)
    out["patch"] = timed(cf.patch_filter, cand, g1, g2, res1, res2)
    out["edges>=1"] = timed(cf.edge_filter, cand, c1, c2, s1, s2, need=1)
    out["edges>=2"] = timed(cf.edge_filter, cand, c1, c2, s1, s2, need=2)
    ncc, ms = timed(cf.ncc_scores, cand, c1, c2, g1, g2, res2)
    out["ncc>0.6"] = (ncc > 0.6, ms)
    sd, ms = timed(cf.sift_distances, cand, g1, g2)
    out["sift<300"] = (sd < 300, ms)
    out["mutual(ncc)"] = timed(cf.mutual_best, cand, ncc, np.ones(len(ncc), bool))
    out["third cam"] = timed(cf.third_view_filter, cand, c3, p3)
    return out, ncc


CHAIN = ["floor", "edges>=1", "ncc>0.6", "mutual(ncc)"]
CHAIN3 = ["floor", "third cam", "edges>=1", "mutual(ncc)"]


def chain(cand, names, alone, ncc, lab, c1, c2, g1, g2, res1, res2, s1, s2, c3, p3, T):
    """Apply filters in order to the survivors only; time each step on survivors."""
    keep = np.ones(len(lab), bool)
    rows = []
    for nm in names:
        sub = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(lab) else v)
               for k, v in cand.items()}
        t = time.perf_counter()
        if nm == "floor":
            k = cf.floor_filter(sub, res1, res2)
        elif nm == "patch":
            k = cf.patch_filter(sub, g1, g2, res1, res2)
        elif nm.startswith("edges"):
            k = cf.edge_filter(sub, c1, c2, s1, s2, need=int(nm[-1]))
        elif nm.startswith("ncc"):
            k = cf.ncc_scores(sub, c1, c2, g1, g2, res2) > 0.6
        elif nm.startswith("sift"):
            k = cf.sift_distances(sub, g1, g2) < 300
        elif nm.startswith("mutual"):
            k = cf.mutual_best(sub, ncc[keep], np.ones(keep.sum(), bool))
        elif nm == "third cam":
            k = cf.third_view_filter(sub, c3, p3)
        ms = 1000 * (time.perf_counter() - t)
        keep[np.nonzero(keep)[0][~k]] = False
        tl = lab[keep]
        err = np.linalg.norm(cand["X"][keep][tl >= 0] - T[tl[tl >= 0]], axis=1)
        rows.append((nm, (tl >= 0).sum(), (tl < 0).sum(), len(set(tl[tl >= 0])),
                     err.mean() if len(err) else np.nan, ms))
    return rows


def persistence(c1, c2, c2b, boxes, seed, lo=LO, hi=HI):
    """Share of floor-filtered 3D points that come back (within 2 cm) when (a) only the
    noise changes, (b) camera 2 is moved. Split true / false."""
    T = top_corners(boxes)
    g1 = view(c1, boxes, seed)

    def pts(c2_, s):
        g2 = view(c2_, boxes, s)
        res1, res2, m1, m2, _ = prepare(c1, c2_, g1, g2)
        cand = cf.candidates(c1, g1, m1, c2_, g2, m2, lo, hi)
        k = cf.floor_filter(cand, res1, res2)
        lab = truth(cand, c1, c2_, T)
        return cand["X"][k], lab[k]

    XA, LA = pts(c2, seed + 1)
    out = []
    for c2_ in (c2, c2b):
        XB, _ = pts(c2_, seed + 2)
        if len(XA) == 0 or len(XB) == 0:
            out.append((np.nan, np.nan))
            continue
        back = np.linalg.norm(XA[:, None] - XB[None], axis=2).min(1) < 0.02
        out.append((back[LA >= 0].mean() if (LA >= 0).any() else np.nan,
                    back[LA < 0].mean() if (LA < 0).any() else np.nan))
    return out


def main(n_scenes=8):
    cams = fc.cameras()
    c1, c2 = cams["cam1"], cams["cam2"]
    c3 = cam("cam3", EYE3)
    c2b = cam("cam2", np.add(fc.EYES["cam2"], (-0.12, 0.09, 0.0)))     # 15 cm move
    rng = np.random.default_rng(1)
    agg = {}
    chains = {tuple(CHAIN): [], tuple(CHAIN3): []}
    tot = dict(true=0, false=0, ceiling=0, corners=0, gen=0.0, res=0.0, lsd=0.0, n=0)
    pers = []
    for s in range(n_scenes):
        boxes = random_boxes(rng)
        T = top_corners(boxes)
        g1, g2, g3 = view(c1, boxes, 10 * s), view(c2, boxes, 10 * s + 1), view(c3, boxes, 10 * s + 2)
        res1, res2, m1, m2, t_res = prepare(c1, c2, g1, g2)
        cand, t_gen = timed(cf.candidates, c1, g1, m1, c2, g2, m2, LO, HI)
        (s1, s2), t_lsd = timed(lambda: (cf.segments(g1), cf.segments(g2)))
        # view 3's corners, only where view 3 doesn't see floor (residual vs view 1)
        res3, _, _ = residual_map(g1, g3, floor_homography(c1, c3))
        p3 = cf.detect_corners(g3, np.full_like(g3, 255), 2000, 0.005, 4)
        p3 = p3[cf._sample(res3, p3) > 0.12] if len(p3) else p3
        lab = truth(cand, c1, c2, T)
        # detection ceiling: top corners with a detected corner within 2 px in both views
        u1, _ = c1.project(T)
        u2, _ = c2.project(T)
        near = lambda u, p: np.linalg.norm(u[:, None] - p[None], axis=2).min(1) < 2 if len(p) else np.zeros(len(u), bool)
        tot["ceiling"] += int((near(u1, cand["p1"]) & near(u2, cand["p2"])).sum())
        tot["corners"] += len(T)
        tot["true"] += int((lab >= 0).sum())
        tot["false"] += int((lab < 0).sum())
        tot["gen"] += t_gen
        tot["res"] += 1000 * t_res
        tot["lsd"] += t_lsd
        tot["n"] += 1
        alone, ncc = run_filters(cand, c1, c2, g1, g2, res1, res2, s1, s2, c3, p3)
        for nm, (k, ms) in alone.items():
            a = agg.setdefault(nm, [0, 0, 0.0])
            a[0] += int((k & (lab >= 0)).sum())
            a[1] += int((k & (lab < 0)).sum())
            a[2] += ms
        for names in chains:
            chains[names].append(chain(cand, names, alone, ncc, lab, c1, c2, g1, g2,
                                       res1, res2, s1, s2, c3, p3, T))
        if s < 4:
            pers.append(persistence(c1, c2, c2b, boxes, 100 + s))
        print(f"scene {s}: {len(boxes)} boxes, {len(cand['p1'])}/{len(cand['p2'])} corners, "
              f"{len(lab)} candidate pairs ({(lab >= 0).sum()} true)", flush=True)

    n = tot["n"]
    print(f"\n{n} scenes, {tot['corners']} box top corners; {tot['ceiling']} have a detected corner "
          f"within 2 px in both views (the most any matcher can find)")
    print(f"candidates (epipolar < 2 px, inside the volume): {tot['true']} true, {tot['false']} false "
          f"(1 in {tot['false'] / max(tot['true'], 1):.0f}); {tot['gen'] / n:.0f} ms/scene")
    print(f"shared precomputation per scene: floor residual maps {tot['res'] / n:.0f} ms, "
          f"LSD segments {tot['lsd'] / n:.0f} ms")
    print("\nEach filter alone, on all candidates:")
    print(f"  {'filter':12s} {'true kept':>10s} {'false kept':>11s} {'ms/scene':>9s}")
    for nm, (tk, fk, ms) in agg.items():
        print(f"  {nm:12s} {100 * tk / max(tot['true'], 1):9.0f}% {100 * fk / max(tot['false'], 1):10.1f}% {ms / n:9.1f}")
    for names, runs in chains.items():
        print("\nChained, each step on the survivors of the previous ones:")
        print(f"  {'step':12s} {'true':>5s} {'false':>6s} {'precision':>9s} {'corners':>8s} {'3D err':>7s} {'ms/scene':>9s}")
        for k, nm in enumerate(names):
            t = sum(r[k][1] for r in runs)
            f = sum(r[k][2] for r in runs)
            c = sum(r[k][3] for r in runs)
            e = np.nanmean([r[k][4] for r in runs])
            ms = sum(r[k][5] for r in runs) / n
            print(f"  {'+ ' + nm:12s} {t:5d} {f:6d} {100 * t / max(t + f, 1):8.0f}% {c:5d}/{tot['corners']:<3d}"
                  f"{1000 * e:6.1f}mm {ms:9.1f}")
    pers = np.array(pers, float)
    print("\nMap tracking (floor-filtered points that reappear within 2 cm next time):")
    print(f"  nothing moved:      true {100 * np.nanmean(pers[:, 0, 0]):.0f}%, false {100 * np.nanmean(pers[:, 0, 1]):.0f}%")
    print(f"  camera 2 moved 15 cm: true {100 * np.nanmean(pers[:, 1, 0]):.0f}%, false {100 * np.nanmean(pers[:, 1, 1]):.0f}%")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)

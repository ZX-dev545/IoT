"""Dynamic obstacles (hq/dynamic_obstacles.py) in the virtual room: does the map follow
obstacles that appear, move and disappear?

Two fixed cameras (tests/fake_cams.py), 2 Hz ticks, no background picture. Timeline:
  0 s   boxes A, B, C present
  15 s  B moves 0.7 m
  30 s  A is removed
  45 s  D is added
  60 s  end
Per box: how long until the map has a point on its top (detected), and after it moves or
goes, how long until its old place is empty (cleared). Also counts map points that aren't
on any current box (false). Optionally writes a video to ../Footage/virtual.

Result (5 Dec 2026): every box is in the map 0.5 s after it appears (2 ticks), including B
at its new place and D; old places are empty 1 s after a box moves or goes. False points:
median 4 of ~19, up to 14 by the end, mostly low (z < 0.1 m) beside and behind boxes,
where the floor residual is high in both views: the evidence that let them in is the
same that stops them being cleared. A third camera, or a minimum obstacle height, would
remove most of them.
Run from the HQ folder:  python -m tests.dynamic_obstacles_sim [--video]
"""
import os
import sys

import cv2
import numpy as np

from hq.dynamic_obstacles import DynamicObstacles
import tests.fake_cams as fc
from tests.synthetic import render

A = ((0.45, 0.35, 0.0), (0.75, 0.60, 0.25))
B = ((1.30, 1.20, 0.0), (1.50, 1.50, 0.40))
B2 = ((1.30, 0.45, 0.0), (1.50, 0.75, 0.40))       # B after it moves
C = ((0.35, 1.30, 0.0), (0.60, 1.55, 0.20))
D = ((0.90, 0.95, 0.0), (1.15, 1.15, 0.30))
EVENTS = [(0.0, "start: A, B, C"), (15.0, "B moved 0.7 m"), (30.0, "A removed"), (45.0, "D added")]
LO, HI = np.array([-0.2, -0.2, 0.0]), np.array([2.3, 2.3, 1.0])


def boxes_at(t):
    named = {"A": A, "B": B, "C": C}
    if t >= 15:
        named["B"] = B2
    if t >= 30:
        del named["A"]
    if t >= 45:
        named["D"] = D
    return named


def on_top(P, box, xy=0.03, dz=0.04):
    (x0, y0, _), (x1, y1, z1) = box
    return (P[:, 0] > x0 - xy) & (P[:, 0] < x1 + xy) & (P[:, 1] > y0 - xy) & (P[:, 1] < y1 + xy) \
        & (np.abs(P[:, 2] - z1) < dz)


def inside(P, box, m=0.05):
    (x0, y0, _), (x1, y1, z1) = box
    return (P[:, 0] > x0 - m) & (P[:, 0] < x1 + m) & (P[:, 1] > y0 - m) & (P[:, 1] < y1 + m) & (P[:, 2] < z1 + m)


def hidden(P, cams, boxes):
    """True where some camera's sight line to the point passes through a box first
    (the point is in that box's occlusion shadow, so that camera can't see floor there)."""
    out = np.zeros(len(P), bool)
    for c in cams:
        C = c.centre
        for (lo, hi) in boxes:
            lo, hi = np.array(lo) - 1e-3, np.array(hi) + 1e-3
            d = P - C
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (lo - C) / d, (hi - C) / d
            tn = np.nanmax(np.minimum(t1, t2), axis=1)
            tf = np.nanmin(np.maximum(t1, t2), axis=1)
            out |= (tn <= tf) & (tf > 0) & (tn < 0.98)      # enters the box before reaching P
    return out


def unclearable(P, cams, boxes):
    """True where neither camera can show floor through the point: for each camera, either
    the point is hidden from it, or the floor spot its sight line hits beyond the point is
    hidden from the other camera (the floor test needs both views of that spot)."""
    blocked = []
    for c, o in ((cams[0], cams[1]), (cams[1], cams[0])):
        C = c.centre
        d = P - C
        F = C + d * (-C[2] / d[:, 2])[:, None]               # where the sight line meets the floor
        blocked.append(hidden(P, (c,), boxes) | hidden(F, (o,), boxes))
    return blocked[0] & blocked[1]


def main(video=False, hz=2.0, end=60.0):
    cams = fc.cameras()
    c1, c2 = cams["cam1"], cams["cam2"]
    dyn = DynamicObstacles(LO, HI, refine=False)       # true floor mapping (refinement gets 0.1 px)
    detected, cleared = {}, {}
    gone = []                                           # (label, box, since)
    rows, vw = [], None
    n = int(end * hz)
    for k in range(n):
        t = k / hz
        named = boxes_at(t)
        for lab, box in [("A", A), ("B", B)]:
            if (lab == "A" and t >= 30 or lab == "B" and t >= 15) and lab + " old place" not in [g[0] for g in gone]:
                gone.append((lab + " old place", box, 30.0 if lab == "A" else 15.0))
        g = []
        for j, c in enumerate((c1, c2)):
            img, _ = render(c, list(named.values()))
            g.append(np.clip(img + np.random.default_rng(10 * k + j).normal(0, 2, img.shape), 0, 255).astype(np.uint8))
        X = dyn.update(c1, c2, g[0], g[1], t)
        P = dyn.points(t)
        for lab, box in named.items():
            key = lab + ("'" if lab == "B" and t >= 15 else "")
            if key not in detected and len(P) and on_top(P, box).any():
                appeared = 15.0 if key == "B'" else 45.0 if key == "D" else 0.0
                detected[key] = t - appeared
        for lab, box, since in gone:
            if lab not in cleared and (len(P) == 0 or not inside(P, box).any()):
                cleared[lab] = t - since
        on_any = np.zeros(len(P), bool)
        for box in named.values():
            on_any |= inside(P, box)
        shadow = unclearable(P, (c1, c2), list(named.values())) & ~on_any
        rows.append((t, len(X), len(P), int(on_any.sum()), int((~on_any).sum()), int(shadow.sum())))
        if k % 10 == 9:
            print(f"t={t:4.1f} s: {len(X)} accepted this tick; map {len(P)} points, "
                  f"{on_any.sum()} on current boxes, {(~on_any).sum()} elsewhere ({shadow.sum()} where no camera can see floor through them)", flush=True)
        if video:
            vw = frame(vw, dyn, (c1, c2), g, named, P, on_any, t)
    if vw is not None:
        vw.release()
    print("\nTime to detect (first map point on the box's top):")
    for key in ("A", "B", "C", "B'", "D"):
        print(f"  {key:3s} {'not detected' if key not in detected else f'{detected[key]:.1f} s'}"
              + ("   (B at its new place)" if key == "B'" else ""))
    print("Time to clear (no map points left where a box was):")
    for lab, _, _ in gone:
        print(f"  {lab}: {'never' if lab not in cleared else f'{cleared[lab]:.1f} s'}")
    r = np.array(rows)
    print(f"Map points not on a current box: median {np.median(r[:, 4]):.0f}, max {r[:, 4].max():.0f} "
          f"(of median {np.median(r[:, 2]):.0f} points); {100 * r[:, 5].sum() / max(r[:, 4].sum(), 1):.0f}% of them "
          f"where no camera can see floor through them")


def frame(vw, dyn, cams, g, named, P, on_any, t):
    from docs.iteration_figures import titled, grid, page, plan_view, dot, GREEN, RED, ORANGE, WHITE, OUT
    panels = []
    for c, gg, m in zip(cams, g, dyn.last["masks"]):
        im = cv2.cvtColor(gg, cv2.COLOR_GRAY2BGR)
        im[m > 0] = (0.65 * im[m > 0] + 0.35 * np.array(ORANGE)).astype(np.uint8)
        if len(P):
            uv, z = c.project(P)
            for p, ok, zz in zip(uv, on_any, z):
                if zz > 0:
                    dot(im, p, GREEN if ok else RED, 5)
                    dot(im, p, WHITE, 5, 1)
        panels.append(titled(cv2.resize(im, (480, 360)), c.name, "orange: searched (not floor); dots: map"))
    pts = [(p, GREEN if ok else RED) for p, ok in zip(P, on_any)]
    plan = plan_view(list(named.values()), cams, pts)
    for lab, (lo, hi) in named.items():
        to = lambda xy: tuple(np.round((np.asarray(xy)[:2] + 1.1) * 100 * [1, -1] + [0, 420]).astype(int))
        cv2.putText(plan, lab, to(((lo[0] + hi[0]) / 2 - 0.04, (lo[1] + hi[1]) / 2 - 0.04)), 0, 0.5, (40, 40, 40), 2)
    panels.append(titled(cv2.resize(plan, (360, 360)), "Obstacle map (plan)",
                         f"{int(on_any.sum())} points on boxes, {int((~on_any).sum())} elsewhere"))
    ev = [e for s, e in EVENTS if s <= t][-1]
    fr = page(grid(panels, 3), f"Dynamic obstacles, t = {t:4.1f} s   [{ev}]",
              "Two fixed cameras, no background picture. Points are added when both views agree on a corner, "
              "and removed when the cameras see floor through them.")
    fr = fr[:fr.shape[0] // 2 * 2, :fr.shape[1] // 2 * 2]
    if vw is None:
        os.makedirs(OUT, exist_ok=True)
        vw = cv2.VideoWriter(os.path.join(OUT, "dynamic_obstacles.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             6, (fr.shape[1], fr.shape[0]))
    vw.write(fr)
    for s, _ in EVENTS[1:]:
        if abs(t - (s + 4.5)) < 0.01:
            cv2.imwrite(os.path.join(OUT, f"dynamic_obstacles_t{t:04.1f}.jpg"), fr)
    return vw


if __name__ == "__main__":
    main(video="--video" in sys.argv)

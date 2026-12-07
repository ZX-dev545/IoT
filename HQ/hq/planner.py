"""Path planning on the dynamic obstacle map (dynamic_obstacles.py).

The map gives, per 5 cm floor column, whether the space above it is known free, unknown
(fog), or unseen, plus 3D obstacle points with a confidence and a position uncertainty.
The planner turns that into one number per column, the chance the robot would hit
something if its centre were there, and searches for the cheapest path (A*).

- An obstacle point blocks the columns within the robot's radius of it. Its position is
  uncertain (sigma from the camera poses), so the chance falls off with distance beyond
  that radius as a Gaussian of that sigma, scaled by the chance the point is real (the
  measured precision of accepted corners, fading as it goes unseen).
- Unknown and unseen columns: as likely to hold something as the columns the map can see
  (the fraction of those holding an obstacle point; even odds before anything is seen).
- Known free columns: 0.
- A column is blocked when map points make hitting something there more likely than not
  (> 0.5), the same majority rule the map uses for floor evidence. Unknown space is never
  blocked by itself (at the start of a run nearly everything is unknown, and the robot
  must still move): it only costs more, and the robot's time-of-flight sensor guards it.
  Otherwise moving through a column costs
  its length divided by the chance it is clear: unknown space costs more than known free
  space by exactly how likely it is to hold something, so the robot prefers paths it can
  see, and crosses fog (with its time-of-flight sensor watching) when that is cheaper.
"""
import heapq

import numpy as np


def hit_chance(sp, P, prob, psig, r_robot):
    """(nx, ny) chance the robot, centred on each column, would touch something; the same
    from the map points alone; and the chance assumed for unknown space. prob: the
    chance each point is a real obstacle (DynamicObstacles.points_prob). Sources are taken
    as independent: the chance of touching nothing is the product of each one's."""
    nx, ny, cell = sp["nx"], sp["ny"], sp["cell"]
    lo = np.asarray(sp["lo"], float)
    unknown = (np.asarray(sp["unknown_h"]).reshape(nx, ny) > 0) | np.asarray(sp["unseen"]).reshape(nx, ny)
    # Unknown space: as likely to hold something as the space we CAN see. Of the columns
    # known free or holding a map point, the fraction holding one (Laplace's rule, so it is
    # even odds before anything is seen, and shifts as the map fills in).
    n_free = int((~unknown).sum())
    occ = set()
    for px, py, _ in P:
        i, j = int((px - lo[0]) // cell), int((py - lo[1]) // cell)
        if 0 <= i < nx and 0 <= j < ny:
            occ.add((i, j))
    prior = (len(occ) + 1) / (len(occ) + n_free + 2)
    fog_clear = np.where(unknown, 1.0 - prior, 1.0)
    clear = np.ones((nx, ny))                          # chance of missing every map point
    if len(P):
        xs = lo[0] + (np.arange(nx) + 0.5) * cell
        ys = lo[1] + (np.arange(ny) + 0.5) * cell
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        for (px, py, _), c, s in zip(P, prob, psig):
            d = np.maximum(np.hypot(X - px, Y - py) - r_robot, 0.0)
            s = max(float(s), cell / 2)
            clear *= 1.0 - c * np.exp(-0.5 * (d / s) ** 2)
    return 1.0 - clear * fog_clear, 1.0 - clear, prior


def _cell(sp, xy):
    i = int(np.floor((xy[0] - sp["lo"][0]) / sp["cell"]))
    j = int(np.floor((xy[1] - sp["lo"][1]) / sp["cell"]))
    return i, j


def plan(sp, P, prob, psig, start, goal, r_robot):
    """Cheapest path from start to goal (world xy). Returns dict(path=[[x, y], ...] or None,
    status=str, p=hit chance grid)."""
    nx, ny, cell = sp["nx"], sp["ny"], sp["cell"]
    p, p_pts, prior = hit_chance(sp, P, prob, psig, r_robot)
    s, g = _cell(sp, start), _cell(sp, goal)
    inside = lambda c: 0 <= c[0] < nx and 0 <= c[1] < ny
    if not inside(g):
        return dict(path=None, status="goal is outside the mapped area", p=p, prior=prior)
    if not inside(s):
        return dict(path=None, status="robot is outside the mapped area", p=p, prior=prior)
    unknown = (np.asarray(sp["unknown_h"]).reshape(nx, ny) > 0) | np.asarray(sp["unseen"]).reshape(nx, ny)
    # Blocked only on evidence: a map point more likely real than not within reach. Unknown
    # space is never blocked by itself, only dearer; the time-of-flight guard covers it.
    blocked = p_pts > 0.5
    if blocked[s]:
        # The robot is where the map says it can't be (a point within its radius: the map
        # blurred an obstacle onto it, or it came up against one). It is there, so that is
        # wrong by at least the robot's size; let it leave through the blocked patch it
        # stands in, at a high cost, rather than freeze.
        from scipy.ndimage import label
        lab, _ = label(blocked, structure=np.ones((3, 3)))
        blocked = blocked & (lab != lab[s])
    if blocked[g]:
        return dict(path=None, status="goal is (probably) occupied", p=p, prior=prior)
    cost = 1.0 / np.maximum(1.0 - p, 1e-6)              # length / chance it is clear
    h = lambda c: np.hypot(c[0] - g[0], c[1] - g[1])   # admissible: cost >= 1 per cell
    best = {s: 0.0}
    came = {}
    heap = [(h(s), 0.0, s)]
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    while heap:
        _, gc, c = heapq.heappop(heap)
        if c == g:
            break
        if gc > best.get(c, np.inf):
            continue
        for di, dj in steps:
            n = (c[0] + di, c[1] + dj)
            if not inside(n) or (blocked[n] and n != g):
                continue
            if di and dj and (blocked[c[0] + di, c[1]] or blocked[c[0], c[1] + dj]):
                continue                                  # don't cut a blocked corner
            nc = gc + np.hypot(di, dj) * 0.5 * (cost[c] + cost[n])
            if nc < best.get(n, np.inf):
                best[n] = nc
                came[n] = c
                heapq.heappush(heap, (nc + h(n), nc, n))
    if g not in best:
        return dict(path=None, status="no way through: every route is blocked", p=p, prior=prior)
    cells = [g]
    while cells[-1] != s:
        cells.append(came[cells[-1]])
    cells.reverse()
    lo = sp["lo"]
    path = [[lo[0] + (i + 0.5) * cell, lo[1] + (j + 0.5) * cell] for i, j in cells]
    path[0], path[-1] = list(start[:2]), list(goal[:2])
    unk = float(np.mean([bool(unknown[c]) for c in cells]))
    length = float(sum(np.hypot(*np.subtract(b, a)) for a, b in zip(path, path[1:])))
    return dict(path=path, p=p, length=length, prior=prior,
                status=f"path {length:.2f} m, {100 * unk:.0f}% through unknown space "
                       f"(taken as {100 * prior:.0f}% likely occupied)")

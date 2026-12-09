"""Plan a path for the robot on the blankets, re-firing them as it goes.

Each step: fire blankets from where the robot is (blanket_robot.py), turn them into a floor grid
(1 cm cells), A* to the goal, drive STEP_M along the path, repeat.
- Height band that matters: 2 cm (the floor band used throughout) to the robot's top + 2 cm.
- solid in that band, and raised spike segments in it: blocked;
- fog in that band: passable at double cost (cost = length / chance the cell is clear, with even
  odds for space nothing has seen, the existing planner's rule);
- floor outside either camera's picture: blocked (nothing known there);
- everything grown by the robot's half-width (8.4 cm): safe while driving straight; turning in place
  needs the half-diagonal (14 cm), which closed every gap in this room, so turns are NOT checked here
  (hq/planner.py does that properly with the real shape and turn sweeps).
Usage (from HQ/): python recordings/edge_checks_20261208/plan_blankets.py [goal_u goal_v in cam1 px]
"""
import os, sys, heapq, time
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "blanket_robot.py")).read().split("# robot positions:")[0]
exec(compile(src, "blanket_robot.py", "exec"))
CELL, STEP_M = float(os.environ.get("CELL", 0.01)), 0.30
LO, HI = np.array([-1.6, -1.1]), np.array([0.6, 0.8])
NX, NY = (np.ceil((HI - LO) / CELL)).astype(int)
R_ROBOT = float(os.environ.get("R_ROBOT", BODY[1] / 2))   # half-width: safe driving straight, turns not checked
ZB = (0.02, BODY[2] + 0.02)
gx, gy = np.meshgrid(LO[0] + (np.arange(NX) + .5) * CELL, LO[1] + (np.arange(NY) + .5) * CELL)
GXY = np.c_[gx.ravel(), gy.ravel()]
def seen_mask():
    X = np.c_[GXY, np.zeros(len(GXY))]; ok = np.ones(len(GXY), bool)
    for cam in CAMS:
        uv, z = cam.project(X); ok &= (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < 800) & (uv[:, 1] >= 0) & (uv[:, 1] < 600)
    return ok.reshape(NY, NX)
SEEN = seen_mask()
# stopgap room outline: the floor plane carries on past walls and under the bed, where faces with no
# edges on them look like open floor. Keep only the convex hull of floor-height edge points (0-2 cm:
# skirting bottom, door threshold, the bed's floor line), i.e. floor the cameras matched as floor.
_fl = np.concatenate([dense(P, 0.02) for P in P3]); _fl = _fl[_fl[:, 2] <= 0.02][:, :2]
ROOM = np.zeros((NY, NX), np.uint8)
cv2.fillConvexPoly(ROOM, np.round(cv2.convexHull(((_fl - LO) / CELL).astype(np.float32)).reshape(-1, 2) * 8).astype(np.int32), 1, shift=3)
SEEN &= ROOM.astype(bool)
print(f"room outline (hull of floor-height edges): {ROOM.sum() * CELL ** 2:.2f} m2")
to_px = lambda P: np.c_[(P[:, 0] - LO[0]) / CELL, (P[:, 1] - LO[1]) / CELL]
slab = m3d.Manifold.cube((40, 40, ZB[1] - ZB[0])).translate((-20, -20, ZB[0]))


def footprint(v, f):
    if not v: return []
    M = m3d.Manifold(m3d.Mesh(vert_properties=np.array(v, np.float32), tri_verts=np.array(f, np.uint32))) ^ slab
    return [np.array(p) for p in M.project().to_polygons()] if not M.is_empty() else []


def grid_from(lines, objs):
    solid = np.zeros((NY, NX), np.uint8); fog = np.zeros_like(solid)
    for o in objs:
        for key, G in (("s", solid), ("f", fog)):
            for poly in footprint(o[key + "v"], o[key + "f"]):
                cv2.fillPoly(G, [np.round(to_px(poly) * 8).astype(np.int32)], 1, shift=3)
    for l in lines:
        P = np.array(l["p"])
        if l["k"] == "spike" and P[:, 2].max() >= ZB[0] and P[:, 2].min() <= ZB[1]:
            cv2.polylines(solid, [np.round(to_px(P) * 8).astype(np.int32)], False, 1, 1, shift=3)
    grow = lambda G: cv2.distanceTransform((1 - G).astype(np.uint8), cv2.DIST_L2, 5) * CELL < R_ROBOT
    S, F = grow(solid) | ~SEEN, grow(fog)
    cost = np.where(S, np.inf, np.where(F, 2.0, 1.0))
    return cost, solid, fog


def astar(cost, a, b):
    nb = [(dx, dy, np.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    g = {a: 0.0}; came = {}; h = lambda p: np.hypot(p[0] - b[0], p[1] - b[1]); pq = [(h(a), a)]
    while pq:
        _, p = heapq.heappop(pq)
        if p == b:
            out = [p]
            while p in came: p = came[p]; out.append(p)
            return out[::-1], g[b]
        for dx, dy, L in nb:
            q = (p[0] + dx, p[1] + dy)
            if not (0 <= q[0] < NX and 0 <= q[1] < NY) or not np.isfinite(cost[q[1], q[0]]): continue
            ng = g[p] + L * 0.5 * (cost[p[1], p[0]] + cost[q[1], q[0]])
            if ng < g.get(q, np.inf): g[q] = ng; came[q] = p; heapq.heappush(pq, (ng + h(q), q))
    return None, np.inf


def cell(xy): return (int(np.clip((xy[0] - LO[0]) / CELL, 0, NX - 1)), int(np.clip((xy[1] - LO[1]) / CELL, 0, NY - 1)))
def xy(c): return LO + (np.array(c) + .5) * CELL
def nearest_free(cost, c):
    fr = np.argwhere(np.isfinite(cost)); k = np.argmin(np.hypot(fr[:, 1] - c[0], fr[:, 0] - c[1])); return (int(fr[k, 1]), int(fr[k, 0]))


gu, gv = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (360.0, 195.0)
r = CAMS[0].ray(np.array([[gu, gv]]))[0]; C = CAMS[0].centre; GOAL = (C + (-C[2] / r[2]) * r)[:2]
pos, yaw = ROBOT.copy(), YAW
trail, steps = [pos.copy()], []
for it in range(12):
    t0 = time.time()
    lines, objs = blankets(pos, yaw)
    cost, solid, fog = grid_from(lines, objs)
    a, b = cell(pos), cell(GOAL)
    if not np.isfinite(cost[a[1], a[0]]): a = nearest_free(cost, a)
    if not np.isfinite(cost[b[1], b[0]]):
        b2 = nearest_free(cost, b); print(f"goal cell blocked; nearest free cell {100*np.linalg.norm(xy(b2)-GOAL):.0f} cm away used"); b = b2
    path, c = astar(cost, a, b)
    if path is None:
        print(f"step {it}: no path")
        steps.append(dict(robot=pos.round(4).tolist(), path=[], solid=np.argwhere(solid).tolist(), fog=np.argwhere(fog).tolist(),
                          blocked=np.argwhere(~np.isfinite(cost) & SEEN).tolist(), objs=objs, lines=lines))
        break
    P = np.array([xy(q) for q in path]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    fogm = float(np.sum(np.diff(L) * (cost[[q[1] for q in path[1:]], [q[0] for q in path[1:]]] > 1)))
    print(f"step {it}: robot ({pos[0]:+.2f}, {pos[1]:+.2f}); path {L[-1]:.2f} m ({fogm:.2f} m through fog), cost {c * CELL:.2f}; "
          f"{sum(1 for l in lines if l['k'] == 'spike')} spike segments; {time.time() - t0:.0f} s")
    steps.append(dict(robot=pos.round(4).tolist(), path=P.round(4).tolist(), solid=np.argwhere(solid).tolist(), fog=np.argwhere(fog).tolist(),
                      blocked=np.argwhere(~np.isfinite(cost) & SEEN).tolist(), objs=objs, lines=lines))
    if L[-1] <= STEP_M: trail.append(P[-1]); print("goal reached"); break
    k = int(np.searchsorted(L, STEP_M)); nxt = P[k]
    yaw = float(np.arctan2(*(nxt - pos)[::-1])); pos = nxt; trail.append(pos.copy())
json.dump(dict(steps=steps, trail=np.array(trail).round(4).tolist(), goal=GOAL.round(4).tolist(), lo=LO.tolist(), cell=CELL,
               body=BODY.tolist(), cams=J["cams"], seen=np.argwhere(SEEN).tolist()),
          open(D + "plan_blankets_300.json", "w"), separators=(",", ":"))

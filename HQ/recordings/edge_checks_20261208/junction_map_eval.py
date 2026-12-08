"""Do junctions help the live map? Real frames of the robot-off recording, camera poses held
at one tick's (cameras still), the map step run as HQ runs it, with corner candidates from:
the corner detector only (as before), plus junctions found where edges meet, plus junctions
inferred by carrying free ends on to a crossing. Scored without labels: a true match comes back
at the same pixel pair in other ticks (both views within 2 px).
Usage: junction_map_eval.py RUN FIRST LAST STEP"""
import sys, json, time
import cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import cornerfilters as cf, junctions as JN
from hq.geometry import Camera
from hq.dynamic_obstacles import DynamicObstacles

run, first, last, step = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rows = {}
for l in open(f"{run}/scene.jsonl"):
    d = json.loads(l); rows[d.get("i", len(rows))] = d
cam_of = lambda c: Camera(c["name"], np.array(c["K"]), np.zeros(5), (800, 600), np.array(c["R"]), np.array(c["t"]))
ticks = [k for k in range(first, last + 1, step) if k in rows and len(rows[k].get("cameras") or []) == 2]
ref = rows[ticks[-1]]
c1, c2 = (cam_of(c) for c in ref["cameras"])
sp = ref["space"]
lo = np.r_[sp["lo"][:2], 0.0]; hi = np.r_[np.array(sp["lo"][:2]) + sp["cell"] * np.array([sp["nx"], sp["ny"]]), 0.6]
sg = ref["livecal"]["sigma"]; mid = np.r_[(lo[:2] + hi[:2]) / 2, 0.0]
pose_px = [c.K[0, 0] * (np.radians(sg[c.name]["angle_deg"]) + sg[c.name]["pos_cm"] / 100 / max(np.linalg.norm(c.centre - mid), 0.3)) for c in (c1, c2)]
frames = {k: [cv2.cvtColor(cv2.imread(f"{run}/{n}/raw_{k:06d}.jpg"), cv2.COLOR_BGR2GRAY) for n in ("cam1", "cam2")] for k in ticks}
print(f"{len(ticks)} ticks {ticks[0]}..{ticks[-1]}, poses from tick {ticks[-1]}, pose blur {pose_px[0]:.0f}/{pose_px[1]:.0f} px")
VARIANTS = [("corners only (before)", None, 2, 2.0), ("+ found & inferred, x2, replace 2 px", True, 2, 2.0),
            ("+ found & inferred, x2, replace 5 px", True, 2, 5.0), ("+ found & inferred, x1, replace 5 px", True, 1, 5.0),
            ("+ found only, x1, replace 5 px", False, 1, 5.0)]
if len(sys.argv) > 5:
    VARIANTS = [VARIANTS[int(i)] for i in sys.argv[5].split(",")]
for name, mode, up, rpx in VARIANTS:
    M, counts, tj, tt = [], [], 0.0, 0.0
    for k in ticks:
        g1, g2 = frames[k]
        t0 = time.perf_counter()
        J = None if mode is None else (JN.points_and_arms(g1, mode, up), JN.points_and_arms(g2, mode, up))
        t1 = time.perf_counter(); tj += t1 - t0
        dyn = DynamicObstacles(lo, hi)
        dyn.update(c1, c2, g1, g2, float(k), version=0, lo=lo, hi=hi, pose_px=pose_px, junctions=J, replace_px=rpx)
        tt += time.perf_counter() - t1
        m = dyn.last["matched"]
        M.append(np.hstack([np.asarray(m[0]).reshape(-1, 2), np.asarray(m[1]).reshape(-1, 2)]))
        counts.append(dyn.filter_counts)
    rep = np.array([sum(1 for b, Mb in enumerate(M) if b != a and len(Mb) and np.min(np.maximum(np.linalg.norm(Mb[:, :2] - x[:2], axis=1), np.linalg.norm(Mb[:, 2:] - x[2:], axis=1))) < 2.0) / (len(M) - 1)
                    for a, Ma in enumerate(M) for x in Ma])
    cnt = np.array(counts, float).mean(0).round(0).astype(int).tolist()
    print(f"\n{name}: junctions {1000 * tj / len(ticks):.0f} ms + map step {1000 * tt / len(ticks):.0f} ms per tick")
    print(f"  survivors per tick: candidates, floor, edges, ncc, mutual = {cnt}")
    if len(rep):
        print(f"  accepted {len(rep) / len(M):.1f}/tick; back in >=30% of other ticks {100 * np.mean(rep >= .3):.0f}% -> repeatable {np.sum(rep >= .3) / len(M):.1f}/tick; never back {100 * np.mean(rep == 0):.0f}%")

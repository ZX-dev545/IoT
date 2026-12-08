"""Do edge ends meet something, and are the junctions real? Scored on REAL frames of the
robot-off recording (nothing moves), without labels: a junction at a real corner is found at
the same pixel tick after tick; one made by noise or a guess lands somewhere new.
Compares the junction finder as it was (HEAD), with the T fix, and with free ends carried on
to the nearest crossing (extend). Usage: junction_ends.py RUN FIRST LAST STEP"""
import sys, time
import cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ); sys.path.insert(0, HQ + "/recordings/edge_checks_20261208")
from hq import junctions as JN
import junctions_old as JO

run, first, last, step = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
ticks = list(range(first, last + 1, step))
TOL = 2.0
for cam in ("cam1", "cam2"):
    res = {k: [] for k in ("old", "T fix", "T fix + extend")}
    ends = {k: [] for k in res}
    t0 = time.perf_counter(); text = 0
    for k in ticks:
        g = cv2.cvtColor(cv2.imread(f"{run}/{cam}/raw_{k:06d}.jpg"), cv2.COLOR_BGR2GRAY)
        segs, cut = JN.segments(g)
        Jo = JO.find(segs, cut, g)
        Jn = JN.find(segs, cut, g)
        t1 = time.perf_counter(); Je = JN.extend(segs, cut, Jn, g); text += time.perf_counter() - t1
        nfree0 = (~cut).sum()
        for name, J in (("old", Jo), ("T fix", Jn), ("T fix + extend", Je)):
            res[name].append(J)
            ends[name].append((len(JN.free_ends(segs, cut, J)), nfree0, sum(1 for j in J if any(e < 0 for _, e in j["lines"]))))
    print(f"\n{cam}: {len(ticks)} ticks, extend {1000 * text / len(ticks):.1f} ms/tick")
    for name, Js in res.items():
        P = [np.array([j["p"] for j in J]).reshape(-1, 2) for J in Js]
        gaps = [np.array([j.get("gap", 0.0) for j in J]) for J in Js]
        rep, gp = [], []
        for a, Pa in enumerate(P):
            for x, gg in zip(Pa, gaps[a]):
                hits = sum(1 for b, Pb in enumerate(P) if b != a and len(Pb) and np.min(np.linalg.norm(Pb - x, axis=1)) < TOL)
                rep.append(hits / (len(P) - 1)); gp.append(gg)
        rep, gp = np.array(rep), np.array(gp)
        fe = np.array(ends[name], float)
        print(f"  {name:16s} junctions/tick {len(rep) / len(P):5.1f} (T {fe[:, 2].mean():4.1f}); ends meeting nothing "
              f"{100 * fe[:, 0].sum() / fe[:, 1].sum():3.0f}%; back in >=30% of ticks: {100 * np.mean(rep >= 0.3):3.0f}% "
              f"-> repeatable/tick {np.sum(rep >= 0.3) / len(P):5.1f}")
        if name.endswith("extend"):
            for lo_, hi_ in ((0, 1e-9), (1e-9, 10), (10, 25), (25, 61)):
                m = (gp >= lo_) & (gp < hi_) if hi_ > 1e-9 else gp == 0
                if m.any():
                    print(f"      gap {lo_:>4.0f}-{hi_:<3.0f}px: {m.sum() / len(P):5.1f}/tick, back in >=30%: {100 * np.mean(rep[m] >= 0.3):3.0f}%")

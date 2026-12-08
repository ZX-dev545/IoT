"""Prototype: join broken pieces of one edge across longer gaps, where the picture shows the
edge carrying on across the gap (junctions._continues). Greedy, longest edge first."""
import sys, time, cv2, numpy as np
HQ = r"C:/Users/hamis/OneDrive - Imperial College London/Documents/Coursework/IoT/HQ"
sys.path.insert(0, HQ)
from hq import cornerfilters as cf, junctions as JN
from hq.__main__ import load_config
from hq.calibrate import load_cameras

def join_long(s, g, ang_deg=2.5, off_px=1.5, off_frac=0.02, gap_max=60.0, rounds=4):
    gf = g.astype(np.float32)
    s = JN._join(s)                                      # the existing close join first
    for _ in range(rounds):
        n = len(s)
        if n < 2:
            break
        L = np.linalg.norm(s[:, 1] - s[:, 0], axis=1)
        order = np.argsort(-L)
        used = np.zeros(n, bool)
        out, changed = [], False
        for i in order:
            if used[i]:
                continue
            a, b = s[i]
            for _k in range(50):                         # grow this edge until nothing more joins
                d = b - a; Li = np.linalg.norm(d); u = d / Li; nrm = np.array([-u[1], u[0]])
                best = None
                for j in np.nonzero(~used)[0]:
                    if j == i:
                        continue
                    c, e = s[j]
                    uj = (e - c) / max(np.linalg.norm(e - c), 1e-9)
                    if abs(u @ uj) < np.cos(np.radians(ang_deg)):
                        continue
                    t = np.array([(c - a) @ u, (e - a) @ u])
                    if t.min() < Li and t.max() > 0:      # overlaps along the line: not a continuation
                        gap = 0.0
                    else:
                        gap = t.min() - Li if t.min() >= Li else -t.max()
                    if gap > gap_max:
                        continue
                    off = max(abs((c - a) @ nrm), abs((e - a) @ nrm))
                    if off > off_px + off_frac * (gap + Li):
                        continue
                    if gap > 8.0:                        # a real gap: the picture must show the edge going on
                        if t.min() >= Li:
                            p, X = b, (c if (c - a) @ u < (e - a) @ u else e)
                        else:
                            p, X = a, (e if (e - a) @ u > (c - a) @ u else c)
                        if not JN._continues(gf, np.array([a, b]), p, X):
                            continue
                    if best is None or gap < best[0]:
                        best = (gap, j)
                if best is None:
                    break
                j = best[1]; used[j] = True; changed = True
                pts = np.array([a, b, s[j, 0], s[j, 1]])
                tt = (pts - a) @ u
                a, b = pts[np.argmin(tt)], pts[np.argmax(tt)]
            used[i] = True
            out.append([a, b])
        s = np.array(out).reshape(-1, 2, 2)
        if not changed:
            break
    return s

if __name__ == "__main__":
    out = sys.argv[1]
    cfg = load_config(HQ + "/config.json")
    cams = load_cameras(cfg, need_pose=False)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    BINS = [12, 25, 50, 100, 200, 10000]
    COL = [(80, 80, 80), (0, 160, 255), (0, 255, 255), (0, 255, 0), (255, 0, 255)]
    rows = []
    for c in cams:
        g = cv2.cvtColor(c.undistort(cv2.imread(f"{out}/live_{c.name}.jpg")), cv2.COLOR_BGR2GRAY)
        row = []
        for name, f in (("raw LSD", lambda: cf.segments(g)),
                        ("CLAHE + long join", lambda: join_long(cf.segments(clahe.apply(g)), clahe.apply(g)))):
            t = time.perf_counter(); s = f(); ms = (time.perf_counter() - t) * 1000
            L = np.linalg.norm(s[:, 1] - s[:, 0], axis=1)
            h = [int(((L >= a) & (L < b_)).sum()) for a, b_ in zip(BINS[:-1], BINS[1:])]
            v = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) // 2
            for (p, q), l in zip(s.astype(int), L):
                k = min(np.searchsorted(BINS, l, side="right") - 1, 4)
                cv2.line(v, tuple(p), tuple(q), COL[k], 1 + (l >= 100), cv2.LINE_AA)
            cv2.putText(v, f"{c.name}: {name} ({ms:.0f} ms)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(v, f"<25:{h[0]} 25-50:{h[1]} 50-100:{h[2]} 100-200:{h[3]} 200+:{h[4]}  total {int(L.sum())} px",
                        (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            print(f"{c.name:5s} {name:18s} {ms:6.0f} ms  bins {h}  >=38px: {int((L >= 38).sum())}")
            row.append(v)
        rows.append(np.hstack(row))
    cv2.imwrite(f"{out}/edge_join_live.jpg", np.vstack(rows))

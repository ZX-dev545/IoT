"""Where each tick's time goes: the loop's stages (app.py's lap) and, inside each, the
methods that ran (span). The dashboard shows it as a contents page: every stage a
bundle of methods, each with its time this tick, its median and 90th percentile over the
last ticks, and two sensitivities:

- var_share: how much of the tick-to-tick swing in the whole tick's time this method
  explains, cov(method, tick) / var(tick). The shares add up to 1 over the stages (and
  over a stage's methods plus its "other"), so the method with the biggest share is the
  one to make steadier, even where another has the bigger median.
- per_n: where a span says how much work it did (n: corners, points, cells, nodes), the
  least-squares slope of its time against n over the last ticks (ms per item) and the
  correlation: how its time grows with the scene, not just what it was.

Only the loop's own thread records (start() turns it on there); the same methods called
from another thread (the scene fit) cost nothing extra and add nothing.
"""
import contextlib
import functools
import threading
import time
from collections import deque

import numpy as np

_tl = threading.local()


@contextlib.contextmanager
def span(name, n=None):
    """Time a block as one method of the current stage. Yields a dict: set its "n" to say
    how much work the block did, if that is only known at the end."""
    rec = getattr(_tl, "rec", None)
    info = {"n": n}
    if rec is None:
        yield info
        return
    stack = _tl.stack
    path = (stack[-1] + (name,)) if stack else (name,)
    stack.append(path)
    t = time.perf_counter()
    try:
        yield info
    finally:
        ms = 1000 * (time.perf_counter() - t)
        stack.pop()
        e = rec.setdefault(path, [0.0, 0, None])
        e[0] += ms
        e[1] += 1
        if info["n"] is not None:
            e[2] = (e[2] or 0) + float(info["n"])


def timed(name=None, n=None):
    """Decorator: the function as a span. n(args, kwargs, result) -> work done, optional."""
    def deco(f):
        label = name or f.__name__

        @functools.wraps(f)
        def w(*a, **k):
            if getattr(_tl, "rec", None) is None:
                return f(*a, **k)
            with span(label) as s:
                r = f(*a, **k)
                if n is not None:
                    try:
                        s["n"] = n(a, k, r)
                    except Exception:
                        pass
                return r
        return w
    return deco


class Timings:
    """The last `keep` ticks of stage and method times, and their summary for the dashboard."""

    def __init__(self, keep=60):
        self.ticks = deque(maxlen=keep)
        self.cur = None

    def start(self):
        """A new tick on this thread: spans record from here."""
        self.cur = {"stages": []}
        _tl.rec, _tl.stack = {}, []

    def lap(self, stage, ms):
        """A stage ended, taking ms: the spans since the last lap are its methods."""
        rec = getattr(_tl, "rec", None) or {}
        self.cur["stages"].append((stage, float(ms), rec))
        _tl.rec, _tl.stack = {}, []

    def finish(self, tick_ms=None):
        """The tick ended: spans stop recording until the next start()."""
        if self.cur is None:
            return
        self.cur["total"] = float(tick_ms if tick_ms is not None else sum(s[1] for s in self.cur["stages"]))
        self.ticks.append(self.cur)
        self.cur = None
        _tl.rec = None

    def summary(self):
        """A tree: [{name, last, med, p90, share, var_share, calls, per_n, children}], stages
        in loop order, each with its methods (nested spans nest) and an "other" row for the
        stage time no span covers."""
        if not self.ticks:
            return None
        T = list(self.ticks)
        tot = np.array([t["total"] for t in T])
        var_t = float(np.var(tot)) if len(T) > 2 else 0.0

        def stats(vals, ns=None, calls=None):
            v = np.array(vals, float)
            out = dict(last=round(float(v[-1]), 1), med=round(float(np.median(v)), 1),
                       p90=round(float(np.percentile(v, 90)), 1),
                       share=round(float(np.median(v) / max(np.median(tot), 1e-9)), 3),
                       var_share=round(float(np.cov(v, tot, bias=True)[0, 1] / var_t), 3) if var_t > 0 else None)
            if calls is not None:
                out["calls"] = calls
            if ns is not None:
                m = np.array([x is not None for x in ns])
                if m.sum() >= 5:
                    x = np.array([x for x in ns if x is not None], float)
                    y = v[m]
                    if np.ptp(x) > 0:
                        b, a = np.polyfit(x, y, 1)
                        r = float(np.corrcoef(x, y)[0, 1]) if np.std(y) > 0 else 0.0
                        out["per_n"] = dict(ms_per=float(f"{b:.3g}"), base_ms=round(float(a), 1), r=round(r, 2),
                                            n_last=ns[-1], n_med=float(np.median(x)))
            return out

        order = []
        for t in T:                                  # stage order as the loop runs them
            for name, _, _ in t["stages"]:
                if name not in order:
                    order.append(name)
        tree = []
        for name in order:
            per = []                                 # per tick: (stage ms, {path: [ms, calls, n]})
            for t in T:
                hit = [(ms, rec) for nm, ms, rec in t["stages"] if nm == name]
                per.append((sum(h[0] for h in hit), {k: v for _, rec in hit for k, v in rec.items()}))
            node = dict(name=name, **stats([p[0] for p in per]), children=[])
            paths = []
            for _, rec in per:
                for k in rec:
                    if k not in paths:
                        paths.append(k)

            def build(prefix, parent_vals):
                kids = []
                for k in paths:
                    if len(k) != len(prefix) + 1 or k[:len(prefix)] != prefix:
                        continue
                    vals = [rec.get(k, [0.0])[0] for _, rec in per]
                    ns = [rec[k][2] if k in rec else None for _, rec in per]
                    last = per[-1][1].get(k)
                    c = dict(name=k[-1], **stats(vals, ns, calls=last[1] if last else 0))
                    c["children"] = build(k, vals)
                    kids.append(c)
                if kids:
                    other = [pv - sum(per[i][1].get(k, [0.0])[0] for k in paths
                                      if len(k) == len(prefix) + 1 and k[:len(prefix)] == prefix)
                             for i, pv in enumerate(parent_vals)]
                    if max(other) > 0.5:
                        kids.append(dict(name="other (not broken down)", **stats(np.maximum(other, 0.0)), children=[]))
                kids.sort(key=lambda c: (c["name"].startswith("other"), -c["med"]))
                return kids
            node["children"] = build((), [p[0] for p in per])
            tree.append(node)
        return dict(stages=tree, ticks=len(T), tick=stats(tot), unaccounted=None)

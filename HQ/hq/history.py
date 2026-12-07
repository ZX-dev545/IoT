"""What each technique added to the map, over the whole run, for the dashboard.

Two kinds of record:
- rows: one per tick, for the techniques that run all the time (robot marker, corner
  matching, floor seen through, robot body, time-of-flight, planner). The dashboard draws
  them as line graphs.
- events: one per use, for the techniques that run now and then (a camera placing itself,
  the A4 sheet found, a consensus search, a placement refit). The dashboard lists them.

Served incrementally at /history.json?after=T (server.py), so a browser that has the run so
far fetches only the new part, and a slow link carries each row once.
"""
import threading
import time
from collections import deque

import numpy as np


class History:
    def __init__(self, rows=3600, events=300):
        self.start = round(time.time(), 3)         # tells a browser that HQ restarted
        self.rows = deque(maxlen=rows)
        self.events = deque(maxlen=events)
        self.lock = threading.Lock()
        self._lc = None                            # last camera-placement status seen
        self._centres = {}                         # camera -> centre at the last placement
        self._version = None
        self._announced = set()                    # cameras whose placement was recorded

    # ------------------------------------------------------------------ writing
    def row(self, **r):
        r["t"] = round(time.time(), 2)
        with self.lock:
            self.rows.append(r)

    def event(self, tech, what, fields):
        """fields: a dict of what this use found (the dashboard tabulates each kind)."""
        with self.lock:
            self.events.append(dict(t=round(time.time(), 2), tech=tech, what=what, f=fields))

    def watch_placement(self, status, version, cams):
        """Turn changes in LiveCal.status() into events: a camera placed, the sheet found,
        a consensus search's result, a refit (how far it moved each camera)."""
        old, self._lc = self._lc or {}, status
        sig = status.get("sigma") or {}
        for name in status.get("registered") or []:
            s = sig.get(name) or {}
            if name not in self._announced and s.get("pos_cm") is not None:   # once it has its uncertainty
                self._announced.add(name)
                self.event("placed", "camera placed", dict(cam=name, pos_cm=s.get("pos_cm"),
                                                            angle_deg=s.get("angle_deg"),
                                                            keyframes=status.get("keyframes", 0)))
        sc, sco = status.get("scene") or {}, old.get("scene") or {}
        if sc.get("sheet_placed") and not sco.get("sheet_placed"):
            seen = [n for n in (sc.get("sheet") or []) if n]
            self.event("sheet", "A4 sheet located", dict(squares=max(seen) if seen else None,
                                                         corner_pairs=sc.get("corner_pairs", 0)))
        cons_old = sco.get("consensus") or {}
        for pair, c in (sc.get("consensus") or {}).items():
            if c and c != cons_old.get(pair):
                self.event("consensus", "consensus search", dict(pair=pair, **c))
        if version != self._version:
            self._version = version
            moved = {}
            for c in cams:
                if c.name not in (status.get("registered") or []):
                    continue
                ctr = np.asarray(c.centre, float)
                if c.name in self._centres:
                    moved[c.name] = round(100 * float(np.linalg.norm(ctr - self._centres[c.name])), 2)
                self._centres[c.name] = ctr
            if any(v > 0.01 for v in moved.values()):
                self.event("refit", "placement refit", dict(
                    keyframes=status.get("keyframes", 0), rms_px=status.get("rms_px"),
                    cams={k: dict(moved_cm=v, pos_cm=(sig.get(k) or {}).get("pos_cm"),
                                  angle_deg=(sig.get(k) or {}).get("angle_deg")) for k, v in moved.items()}))

    # ------------------------------------------------------------------ reading
    def after(self, t):
        with self.lock:
            return dict(start=self.start, rows=[r for r in self.rows if r["t"] > t],
                        events=[e for e in self.events if e["t"] > t])

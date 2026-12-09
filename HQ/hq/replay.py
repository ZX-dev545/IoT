"""Replay a recorded run (`hq run --record`) through the current HQ code, in the viewer.

`python -m hq replay [recordings/<run>] [--speed 4] [--start 600]`

The recorded camera pictures (already undistorted) and the run's time-of-flight log
(logs/tof_<same time>.csv) stand in for the cameras and the robot's sensor; everything
else is the live loop (hq/app.py): registration, map, free space, planning display. No
commands are sent to the robot.

Time: recorded time is mapped onto the wall clock, `speed` times faster, so every age and
time window in the loop (obstacle memory, freshness, ToF pairing) is in replayed time
divided by `speed`. At speed 1 the replay is exactly as the run happened; faster, the
loop (2 Hz) skips pictures in between, and things fade `speed` times sooner in run time.
"""
import bisect
import csv
import glob
import itertools
import json
import os
import threading
import time

import cv2


class Clock:
    """Recorded time on the wall clock, with pause, play and seek (the dashboard's replay bar).

    Paused: recorded time stands still and the live loop skips its ticks (one tick is still run
    after a seek, so the new place shows). HQ's own memory (obstacles fading, ToF cells) runs on
    the wall clock, so after a long pause it has aged as if the run had gone quiet that long.
    Seek: jumps recorded time, forwards or back. What HQ has built so far (camera placement, map)
    carries over; the map refills from the pictures at the new place within a few ticks."""

    def __init__(self, t_first, speed=1.0, start_s=0.0, t_last=None):
        self.t_first, self.t_last = t_first, t_last
        self.t0, self.speed = t_first + start_s, speed
        self.wall0 = time.time()
        self.paused, self.t_pause, self.pending = False, None, 0
        self.lock = threading.Lock()

    def to_wall(self, t_rec):
        return self.wall0 + (t_rec - self.t0) / self.speed

    def rec_now(self):
        if self.paused:
            return self.t_pause
        return self.t0 + (time.time() - self.wall0) * self.speed

    def pause(self):
        with self.lock:
            if not self.paused:
                self.t_pause = self.rec_now()
                self.paused = True

    def play(self):
        with self.lock:
            if self.paused:
                self.t0, self.wall0 = self.t_pause, time.time()
                self.paused = False

    def seek(self, t_run):
        """Jump to t_run seconds into the run."""
        with self.lock:
            end = (self.t_last if self.t_last is not None else self.t_first + 1e9) - self.t_first
            target = self.t_first + min(max(float(t_run), 0.0), end)
            self.t0, self.wall0 = target, time.time()
            if self.paused:
                self.t_pause = target
                self.pending += 1            # run one tick so the new place shows

    def take_tick(self):
        """While paused: whether the loop should still run one tick (after a seek)."""
        with self.lock:
            if self.pending:
                self.pending -= 1
                return True
            return False

    def state(self):
        return dict(t=round(self.rec_now() - self.t_first, 2), paused=self.paused, speed=self.speed,
                    dur=None if self.t_last is None else round(self.t_last - self.t_first, 2))


class ReplayStream:
    """Stands in for camstream.CamStream: latest() is the newest recorded picture that the
    live loop had by now (in replayed time), stamped with its recorded frame time on the
    wall clock.

    A picture is handed out when the live loop got it (its tick's time), not at its frame
    time: on a slow link pictures reached the loop 2-6 s late (05:18, 7 Dec 2026). Handed out
    at their frame time they looked fresh, so registration took a 'moving' keyframe from
    two pictures 2 s apart while the robot moved 7 cm (cam1 13 px off), which the live run
    had refused as stale."""

    def __init__(self, run, name, k, ticks, clock):
        self.name, self.run, self.k, self.clock = name, run, k, clock
        self.ticks = [(tk["frame_t"][k], tk["i"]) for tk in ticks if tk.get("frame_t")]
        self.times = [t for t, _ in self.ticks]
        # when the live loop had each picture: its tick's time (never before the frame time)
        self.avail = [max(tk.get("t", ft), ft) for tk, ft in
                      ((tk, tk["frame_t"][k]) for tk in ticks if tk.get("frame_t"))]
        self.avail = list(itertools.accumulate(self.avail, max))   # sorted for bisect
        self._cache = (None, None)
        self.fps = 0.0

    def latest(self):
        j = bisect.bisect_right(self.avail, self.clock.rec_now()) - 1
        if j < 0:
            return None, 0.0
        t, i = self.ticks[j]
        if self._cache[0] != i:
            img = cv2.imread(os.path.join(self.run, self.name, f"raw_{i:06d}.jpg"))
            if img is None:                   # the recorder dropped this picture: keep the last
                return self._cache[1], self.clock.to_wall(t)
            self._cache = (i, img)
        new = [u for u in self.times[max(0, j - 40):j + 1]]
        new = sorted(set(new))                 # repeated stamps: the camera had nothing new
        if len(new) > 1:
            self.fps = round((len(new) - 1) / (new[-1] - new[0]), 1)     # in run time
        return self._cache[1], self.clock.to_wall(t)

    def wait_frame(self, timeout=None):
        return self.latest()

    def done(self):
        return self.clock.rec_now() > self.avail[-1] + 1.0


class ReplayToF:
    """Stands in for tof.ToFReceiver, from the run's CSV log."""

    def __init__(self, path, clock):
        self.clock, self.port, self.log_path = clock, "replay", path
        self.rows = []
        if path and os.path.exists(path):
            for r in csv.DictReader(open(path)):
                self.rows.append((float(r["t_recv"]), dict(d=int(r["d_mm"]), st=int(r["status"]))))
        self.times = [t for t, _ in self.rows]

    @property
    def count(self):
        return bisect.bisect_right(self.times, self.clock.rec_now())

    def latest(self):
        j = self.count - 1
        return (self.clock.to_wall(self.rows[j][0]), self.rows[j][1]) if j >= 0 else (0.0, None)

    def near(self, t, window=0.1):
        tr = self.clock.t0 + (t - self.clock.wall0) * self.clock.speed     # wall -> recorded
        w = window * self.clock.speed
        a, b = bisect.bisect_left(self.times, tr - w), bisect.bisect_right(self.times, tr + w)
        return [r for _, r in self.rows[a:b] if r.get("st") == 0]


def open_replay(cfg, run, cams, speed=1.0, start_s=0.0):
    ticks = [json.loads(l) for l in open(os.path.join(run, "scene.jsonl"))]
    ticks = [tk for tk in ticks if tk.get("frame_t")]
    recorded = [c["name"] for c in json.load(open(os.path.join(run, "cameras.json")))]
    clock = Clock(min(min(tk["frame_t"]) for tk in ticks), speed, start_s,
                  t_last=max(max(tk.get("t", 0), *tk["frame_t"]) for tk in ticks))
    streams = [ReplayStream(run, c.name, recorded.index(c.name), ticks, clock) for c in cams]
    for c in cams:
        c.undistort = lambda img: img          # recorded pictures are already undistorted
    stamp = os.path.basename(os.path.normpath(run))
    log_dir = os.path.join(cfg["root"], cfg.get("tof", {}).get("log_dir", "logs"))
    tof_path = os.path.join(log_dir, f"tof_{stamp}.csv")
    if not os.path.exists(tof_path):
        # the ToF log is opened just before the recording, so its stamp can be a second or
        # two earlier (8 Dec 2026: tof_..._125030.csv for recordings/..._125031)
        from datetime import datetime
        try:
            t_run = datetime.strptime(stamp, "%Y%m%d_%H%M%S")
            near = []
            for p in glob.glob(os.path.join(log_dir, "tof_*.csv")):
                try:
                    dt = abs((datetime.strptime(os.path.basename(p)[4:-4], "%Y%m%d_%H%M%S") - t_run).total_seconds())
                except ValueError:
                    continue
                if dt <= 5:
                    near.append((dt, p))
            if near:
                tof_path = min(near)[1]
        except ValueError:
            pass
    tof = ReplayToF(tof_path, clock)
    dur = ticks[-1]["t"] - ticks[0]["t"]
    print(f"replaying {run}: {len(ticks)} ticks, {dur / 60:.1f} min of run time at {speed:g}x "
          f"from {start_s / 60:.1f} min ({(dur - start_s) / speed / 60:.1f} min to watch); "
          f"time-of-flight: {len(tof.rows)} readings" + ("" if tof.rows else f" (no {tof_path})"))
    return streams, tof


def latest_recording(root):
    runs = sorted(glob.glob(os.path.join(root, "recordings", "*", "scene.jsonl")))
    if not runs:
        raise SystemExit("No recordings yet: `python -m hq run --record` makes one.")
    return os.path.dirname(runs[-1])
